"""The reel: photos (the documentary's Ken Burns scene) and clip segments
(cropped to 9:16 around the subject, or framed over a blurred copy), the
plan's transitions, narration with subtitles, the clips' own sound, music
(cuts snapped to its beats) and the Look's follow card. Frames are made on
the GPU and streamed to ffmpeg; a clip is read frame by frame from ffmpeg.
"""
import math
import os
import random
import subprocess
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

import folder_paths

from . import analyze, media
from .doc import D

OUT_RATE = 48000
FADE = 0.4  # a soft transition's length (s)
SNAP = 0.25  # cuts move at most this much onto a beat (s)
SIZE = (1080, 1920)


def _smooth_track(values, sigma):
    v = np.asarray(values, np.float32)
    if len(v) < 3 or sigma <= 0:
        return v
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(v, r, mode="edge"), k, mode="valid")


class ClipScene:
    """A clip segment, decoded as it plays. frame(k): local frame k (0 = the
    segment's first; negative and past-the-end frames for transitions come
    from the clip around the segment, or hold the first/last frame)."""

    def __init__(self, path, info, segment, frames, fps, pad_before, pad_after, track, mode, device, grade):
        self.path, self.info, self.fps, self.device, self.grade = path, info, fps, device, grade
        self.mode = mode
        s, e = segment
        self.t0 = max(0.0, s - pad_before / fps)
        self.offset = round((s - self.t0) * fps)
        self.seconds = (frames + pad_after) / fps + (s - self.t0) + 0.2
        w, h = info["width"], info["height"]
        if mode == "framed":
            self.dw = SIZE[0]
            self.dh = media.even(SIZE[0] * h / w)
        else:
            self.dh = media.even(min(h, SIZE[1]))
            self.dw = media.even(w * self.dh / h)
        # The subject's centre per output frame, smoothed over ~1.5 s so the crop glides.
        sig_fps = analyze.SIGNAL_FPS
        cx = _smooth_track(track.get("cx") or [0.5], sigma=1.5 * sig_fps / 2)
        cy = _smooth_track(track.get("cy") or [0.5], sigma=1.5 * sig_fps / 2)
        n = math.ceil(self.seconds * fps) + 2
        times = self.t0 + np.arange(n) / fps
        idx = np.clip(times * sig_fps, 0, len(cx) - 1)
        self.cx = np.interp(idx, np.arange(len(cx)), cx)
        self.cy = np.interp(idx, np.arange(len(cy)), cy)
        self.reader, self.index, self.last = None, -1, None

    def _next(self):
        if self.reader is None:
            self.reader = media.frames(self.path, self.t0, self.seconds, self.fps, self.dw, self.dh,
                                       hdr=self.info.get("hdr"))
        try:
            arr = next(self.reader)
        except StopIteration:
            return False
        self.last = torch.from_numpy(arr.copy()).to(self.device).permute(2, 0, 1)[None].float() / 255
        self.index += 1
        return True

    def frame(self, k):
        i = max(k + self.offset, 0)
        while self.index < i and self._next():
            pass
        if self.last is None:
            if not self._next():
                return torch.zeros(1, 3, SIZE[1], SIZE[0], device=self.device)
        j = min(max(self.index, 0), len(self.cx) - 1)
        out = self._compose(self.last, float(self.cx[j]), float(self.cy[j]))
        if self.grade not in (None, "none"):
            out = D().look_mod.grade(out.permute(0, 2, 3, 1), self.grade).permute(0, 3, 1, 2)
        return out

    def _compose(self, img, cx, cy):
        W, H = SIZE
        _, _, h, w = img.shape
        if self.mode == "framed":
            # Full frame width over a blurred, darker copy so wide shots never crop the subject.
            bg = D()._blur(_cover(img, W, H, 0.5, 0.5)) * 0.5
            scale = min(W / w, H / h)
            fw, fh = min(W, max(2, round(w * scale))), min(H, max(2, round(h * scale)))
            fg = img if (fw == w and fh == h) else F.interpolate(
                img, size=(fh, fw), mode="bicubic", antialias=(w > fw or h > fh), align_corners=False
            )
            y = min(max(round(H * 0.44 - fh / 2), 0), H - fh)
            x = (W - fw) // 2
            bg[:, :, y:y + fh, x:x + fw] = fg
            return bg.clamp(0, 1)
        return _cover(img, W, H, cx, cy).clamp(0, 1)

    def release(self):
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        self.last = None


def _cover(img, W, H, cx, cy):
    """img [1,3,h,w] cropped to W:H around (cx, cy) (0..1) and scaled to W x H."""
    _, _, h, w = img.shape
    if w / h > W / H:
        cw = round(h * W / H)
        x0 = int(min(max(cx * w - cw / 2, 0), w - cw))
        img = img[:, :, :, x0:x0 + cw]
    else:
        ch = round(w * H / W)
        y0 = int(min(max(cy * h - ch / 2, 0), h - ch))
        img = img[:, :, y0:y0 + ch, :]
    if img.shape[2] == H and img.shape[3] == W:
        return img
    return F.interpolate(img, size=(H, W), mode="bicubic", antialias=img.shape[2] > H, align_corners=False)


class PhotoScene:
    """The documentary's Ken Burns scene, with the photo loaded when it first shows."""

    def __init__(self, path, index, move, rng, device, style):
        self.path, self.index, self.move, self.rng, self.device, self.style = path, index, move, rng, device, style
        self.scene = None

    def frame(self, u, t):
        if self.scene is None:
            img = media.load_photo(self.path, 2400)
            image = torch.from_numpy(np.asarray(img, np.float32) / 255)[None]
            image = D().look_mod.grade(image, self.style["grade"])
            zoom, move = (1.06, "zoom in") if self.move == "none" else (1.15, self.move)
            self.scene = D()._PhotoScene(image, self.index, move, zoom, self.rng, SIZE[0], SIZE[1], self.device,
                                         tall=True, style=self.style)
        return self.scene.frame(u, t)

    def release(self):
        if self.scene is not None:
            self.scene.release()
            self.scene = None


def crop_mode(f, item, setting):
    """cover (portrait clips, or a landscape one whose subject clearly fits in a 9:16 window)
    or framed (full width over a blurred copy so wide subjects aren't cut off)."""
    if f["orientation"] == "portrait":
        return "cover"
    if setting == "fit":
        return "framed"
    if setting == "crop":
        return "cover"
    a = f.get("analysis") or {}
    sig_fps = a.get("fps") or analyze.SIGNAL_FPS
    s, e = item["segment"]
    cx = (a.get("track") or {}).get("cx") or []
    lo, hi = int(s * sig_fps), max(int(e * sig_fps), int(s * sig_fps) + 1)
    part = cx[lo:hi]
    spread = float(np.percentile(part, 90) - np.percentile(part, 10)) if len(part) > 2 else 0.0
    cand = candidate_for(f, item)
    cap = (cand or {}).get("caption") or {}
    window = (SIZE[0] / SIZE[1]) / (f["width"] / f["height"])  # the crop's share of the width
    wide = str(cap.get("shot", "")).startswith("wide")
    if wide or spread > window * 0.7:
        return "framed"
    # Don't crop if the detected subject is wider than (or nearly fills) the 9:16 window,
    # if the vision box and motion tracker disagree badly (single-frame box would cut off
    # moving subjects), or if the segment stretched past the analysed candidate span.
    if cand:
        box = cand.get("subject_box")
        if box:
            box_w = box[2] - box[0]
            if box_w > window * 0.85:
                return "framed"
            if part:
                anchor = (box[0] + box[2]) / 2
                if abs(anchor - float(np.median(part))) > window * 0.5:
                    return "framed"
        span = cand.get("span")
        if span and (s < span[0] - 1.0 or e > span[1] + 1.0):
            return "framed"
    return "cover"


def candidate_for(f, item):
    """The analysed part that overlaps this item's segment most (the plan may have
    trimmed or stretched it), or None."""
    if item.get("kind") != "clip":
        return None
    s, e = item["segment"]
    best, most = None, 0.0
    for c in (f.get("analysis") or {}).get("candidates", []):
        overlap = min(e, c["span"][1]) - max(s, c["span"][0])
        if overlap > most:
            best, most = c, overlap
    return best


def subject_box(f, item):
    """The vision model's box around the subject for this item's part of the clip, or None."""
    c = candidate_for(f, item)
    return c.get("subject_box") if c else None


def caption_high(f, item, mode):
    """Subtitles at the top for this item: a cropped clip whose subject sits in the
    bottom part of the frame, where they would cover it."""
    box = subject_box(f, item) if mode == "cover" else None
    return bool(box and box[3] > 0.68 and box[1] > 0.35)


def anchored_track(f, item, mode):
    """The measured subject track, moved onto where the vision model saw the subject
    when they disagree (the measure follows what is sharp or moving: a thistle in
    front of a small bird on a wire)."""
    a = f.get("analysis") or {}
    track = dict(a.get("track") or {})
    cx = list(track.get("cx") or [])
    s, e = item["segment"]
    box = subject_box(f, item)
    anchor = (box[0] + box[2]) / 2 if box else None
    if anchor is None or not cx:
        return track
    fps = a.get("fps") or analyze.SIGNAL_FPS
    lo, hi = int(s * fps), max(int(e * fps), int(s * fps) + 1)
    part = cx[lo:hi]
    if not part:
        return track
    window = (SIZE[0] / SIZE[1]) / (f["width"] / f["height"]) if mode == "cover" else min(f["height"] / f["width"], 1)
    shift = anchor - float(np.median(part))
    if abs(shift) > window * 0.5:
        # The measure followed something else: hold the crop on the subject.
        print(f"[storyreel] {f['name']}: crop held on the subject the vision model saw ({shift:+.2f} off)")
        track["cx"] = [anchor] * len(cx)  # all of it: the frames around the part show in transitions
    elif abs(shift) > window * 0.15:
        print(f"[storyreel] {f['name']}: crop moved {shift:+.2f} onto the subject the vision model saw")
        track["cx"] = [min(max(x + shift, 0.0), 1.0) for x in cx]
    return track


def beats(music, rate):
    try:
        import librosa

        mono = music.mean(0) if music.ndim == 2 else music
        y = librosa.resample(mono.astype(np.float32), orig_sr=rate, target_sr=22050)
        _, frames = librosa.beat.beat_track(y=y, sr=22050, units="frames")
        return librosa.frames_to_time(frames, sr=22050).tolist()
    except Exception as e:  # no beats: no snapping
        print(f"[storyreel] beat tracking failed ({e}): cuts not snapped")
        return []


def snap_to_beats(items, files, beat_times, fps, problems):
    """Move each cut to the nearest beat within SNAP s, when the items on either
    side stay long enough and a clip has the frames for it."""
    if not beat_times:
        return 0
    b = np.array(beat_times)
    t, moved = 0.0, 0
    for i, it in enumerate(items[:-1]):
        t += it["seconds"]
        k = int(np.argmin(np.abs(b - t)))
        delta = float(b[k] - t)
        if abs(delta) > SNAP or abs(delta) < 1 / fps:
            continue
        new = it["seconds"] + delta
        if new < 1.0:
            continue
        if it["kind"] == "clip":
            s, e = it["segment"]
            dur = files[it["file"]].get("duration", 0)
            if e + delta > dur - 0.05:
                continue
            it["segment"] = [s, round(e + delta, 3)]
        it["seconds"] = round(new, 3)
        t += delta
        moved += 1
    return moved


def _line_gap(prev_item, curr_item, default_gap):
    """Pause after `prev_item`'s speech: tight on mid-sentence continuations,
    wider on ellipsis turns or before the reel's peak / ending so wildlife moments breathe."""
    if prev_item is None:
        return default_gap
    prev = (prev_item.get("line") or "").rstrip()
    curr = (curr_item.get("line") or "").lstrip()
    if prev.endswith(("...", "…", "—", "–")):
        return 0.14 if curr[:1].islower() else 0.52
    if curr_item.get("role") == "ending":
        return max(default_gap, 0.65)
    if curr_item.get("role") == "peak":
        return max(default_gap, 0.55)
    return default_gap


def place_lines(items, clips, rate, lead=0.30, gap=0.32):
    """Start of each narration clip (seconds, None for no line): its item's
    start + lead, paced from the previous line's ending so continuations flow
    and turns breathe."""
    starts, t, free, prev_item = [], 0.0, 0.0, None
    for it, clip in zip(items, clips):
        if clip is None:
            starts.append(None)
        else:
            step = _line_gap(prev_item, it, gap)
            cont = (prev_item is not None
                    and (prev_item.get("line") or "").rstrip().endswith(("...", "…", "—", "–"))
                    and (it.get("line") or "").lstrip()[:1].islower())
            item_lead = 0.14 if cont else lead
            s = max(t + item_lead, free + step) if prev_item is not None else t + item_lead
            starts.append(s)
            free = s + len(clip) / rate
            prev_item = it
        t += it["seconds"]
    return starts, free


def fit_to_lines(items, clips, files, rate, problems, strict_sync=False, same_subject_fn=None):
    """An item shorter than its line (plus any eligible silent shots right after it)
    grows: a photo up to 10 s, a clip within the clip. With strict_sync, silent shots
    only contribute room when they show the same subject, so speech doesn't spill onto
    a different animal."""
    for k, (it, clip) in enumerate(zip(items, clips)):
        if clip is None:
            continue
        room = it["seconds"]
        j = k + 1
        while j < len(items) and clips[j] is None:
            if strict_sync and same_subject_fn and not same_subject_fn(it, items[j]):
                break
            room += items[j]["seconds"]
            j += 1
        need = len(clip) / rate + 0.35
        if room >= need:
            continue
        short = need - room
        before = it["seconds"]
        if it["kind"] == "photo":
            it["seconds"] = round(min(before + short, 10.0), 3)
        else:
            s, e = it["segment"]
            dur = files[it["file"]].get("duration", 0)
            e2 = min(dur, e + short)
            if e2 > e:
                it["segment"] = [s, round(e2, 3)]
                it["seconds"] = round(e2 - s, 3)
        if room + (it["seconds"] - before) < need - 0.05:
            problems.append(f"{it['file']}: its line runs {need - room - (it['seconds'] - before):.1f} s into the next shot")


def mix(length, voice, voice_rate, speech_spans, clip_sound, loud_spans, music, music_rate, music_volume,
        clip_volume, duck, narrated):
    """[2, n] at OUT_RATE: narration, the clips' sound and the music; the clips and the
    music dip under the narrator, the music also under loud clip sound."""
    n = length
    out = np.zeros((2, n), np.float32)

    def mask(spans, width):
        m = np.zeros(n, np.float32)
        for a, b in spans:
            m[max(int(a * OUT_RATE), 0):min(int(b * OUT_RATE), n)] = 1
        w = int(width * OUT_RATE)
        if w > 1 and m.any():
            m = np.convolve(m, np.ones(w, np.float32) / w, mode="same")
        return np.clip(m * 1.5, 0, 1)

    speech = mask(speech_spans, 0.4)
    if voice is not None:
        v = D()._resample(voice, voice_rate, OUT_RATE)[:n]
        out[:, :len(v)] += v[None, :]
    under = 1 - (1 - duck) * speech
    out += clip_sound[:, :n] * (clip_volume * under)[None, :]
    if music is not None and music_volume > 0:
        m = music if music.ndim == 2 else music[None]
        if m.shape[0] == 1:
            m = np.repeat(m, 2, axis=0)
        m = D()._fit_music(D()._resample(m[:2].astype(np.float32), music_rate, OUT_RATE), n, OUT_RATE)
        rms = float(np.sqrt(np.mean(m ** 2))) or 1.0
        m = m / rms * 0.12
        gain = music_volume * (1.0 if narrated else 1.6) * under * (1 - 0.45 * mask(loud_spans, 0.3))
        fi, fo = min(int(0.5 * OUT_RATE), n), min(int(2.0 * OUT_RATE), n)
        gain[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
        gain[n - fo:] *= np.linspace(1, 0, fo, dtype=np.float32)
        out += m * gain[None, :]
    peak = float(np.abs(out).max())
    if peak > 0.98:
        out *= 0.98 / peak
    return out


def encode(frames_iter, width, height, fps, sound, rate):
    D_ = D()
    out_dir = folder_paths.get_temp_directory()
    os.makedirs(out_dir, exist_ok=True)
    fd, video_path = tempfile.mkstemp(prefix="storyreel_", suffix=".mp4", dir=out_dir)
    os.close(fd)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        wav = os.path.join(tmp, "sound.wav")
        D_._write_wav(wav, sound, rate)
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
               "-i", wav, "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", video_path]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for rgb in frames_iter:
                proc.stdin.write(rgb)
        except BrokenPipeError:
            pass
        finally:
            proc.stdin.close()
            err = proc.stderr.read().decode(errors="replace")
            if proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed: {err[-1000:]}")
    return video_path


def rng_for(seed):
    return random.Random(seed)
