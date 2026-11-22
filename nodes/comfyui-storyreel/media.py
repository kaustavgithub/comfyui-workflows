"""Files in, facts out: what each photo or clip is, and its pixels and sound.

No ComfyUI imports, so it can be tested on its own (test_storyreel.py).
Everything goes through ffmpeg/ffprobe and PIL: phone HEVC (also 10-bit HDR,
tone-mapped to SDR), variable frame rates (the fps filter makes them constant)
and HEIC photos (ffmpeg 7.1 decodes them; PIL can't without pillow-heif).
"""
import hashlib
import io
import json
import os
import re
import subprocess
from datetime import datetime, timezone

import numpy as np
from PIL import Image, ImageOps

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".3gp", ".mts"}
FFMPEG = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]


def kind_of(name):
    ext = os.path.splitext(name)[1].lower()
    return "photo" if ext in PHOTO_EXT else "clip" if ext in VIDEO_EXT else None


def file_key(path, sample=2 * 1024 * 1024):
    """A content hash (size + first and last 2 MB): the same file under another
    name or folder hits the same cache entry, and a 500 MB clip hashes in ms."""
    size = os.path.getsize(path)
    h = hashlib.sha1(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(sample))
        if size > 2 * sample:
            f.seek(-sample, os.SEEK_END)
            h.update(f.read(sample))
    return h.hexdigest()[:20]


def _date(text):
    """An ISO date from EXIF ('2024:05:01 10:00:00') or a video tag ('2024-05-01T10:00:00.000000Z')."""
    if not text:
        return None
    text = str(text).strip().replace("\x00", "")
    m = re.match(r"(\d{4})[:-](\d{2})[:-](\d{2})[ T](\d{2}):(\d{2}):(\d{2})", text)
    if not m or m.group(1) in ("0000", "1970"):
        return None
    return "{}-{}-{}T{}:{}:{}".format(*m.groups())


def _iso6709(text):
    """'+59.3293+018.0686+012.000/' (QuickTime location) -> (lat, lon)."""
    m = re.match(r"([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)", str(text or ""))
    return (round(float(m.group(1)), 4), round(float(m.group(2)), 4)) if m else None


def _gps_exif(gps):
    def deg(v, ref):
        d, m, s = (float(x) for x in v)
        out = d + m / 60 + s / 3600
        return -out if ref in ("S", "W") else out

    try:
        return round(deg(gps[2], gps[1]), 4), round(deg(gps[4], gps[3]), 4)
    except (KeyError, TypeError, ValueError, ZeroDivisionError, IndexError):
        return None


def _open_heic(path, max_side=None):
    vf = [f"scale='min({max_side},iw)':'min({max_side},ih)':force_original_aspect_ratio=decrease"] if max_side else []
    cmd = FFMPEG + ["-i", path, "-frames:v", "1"] + (["-vf", ",".join(vf)] if vf else []) + [
        "-f", "image2pipe", "-vcodec", "png", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode or not proc.stdout:
        raise RuntimeError(f"could not read {os.path.basename(path)}: {proc.stderr.decode(errors='replace')[-300:]}")
    return Image.open(io.BytesIO(proc.stdout))


def load_photo(path, max_side=None):
    """The photo upright (EXIF orientation applied), RGB, at most max_side."""
    if os.path.splitext(path)[1].lower() in (".heic", ".heif"):
        img = _open_heic(path, max_side)
    else:
        img = Image.open(path)
        img.draft("RGB", (max_side, max_side)) if max_side else None
        img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    return img


def photo_info(path):
    info = {"kind": "photo", "date": None, "gps": None}
    if os.path.splitext(path)[1].lower() in (".heic", ".heif"):
        img = _open_heic(path, 64)  # just the shape; ffmpeg has no EXIF dates for HEIC
        probe = _ffprobe(path)
        tags = (probe.get("format") or {}).get("tags") or {}
        info["date"] = _date(tags.get("creation_time"))
        w, h = _heic_size(probe) or img.size
    else:
        with Image.open(path) as img:
            exif = img.getexif()
            w, h = img.size
            if exif.get(0x0112) in (5, 6, 7, 8):  # rotated 90 degrees
                w, h = h, w
            sub = exif.get_ifd(0x8769)
            info["date"] = _date(sub.get(0x9003) or sub.get(0x9004) or exif.get(0x0132))
            info["gps"] = _gps_exif(exif.get_ifd(0x8825))
    info.update(width=w, height=h)
    return info


def _heic_size(probe):
    best = None
    for s in probe.get("streams", []):
        if s.get("codec_type") == "video" and s.get("width"):
            if best is None or s["width"] * s["height"] > best[0] * best[1]:
                best = (s["width"], s["height"])
    return best


def _ffprobe(path):
    proc = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
                          capture_output=True)
    if proc.returncode:
        raise RuntimeError(f"ffprobe could not read {os.path.basename(path)}: {proc.stderr.decode(errors='replace')[-300:]}")
    return json.loads(proc.stdout or b"{}")


def _rate(text):
    try:
        a, b = str(text).split("/")
        return float(a) / float(b) if float(b) else 0.0
    except (ValueError, ZeroDivisionError):
        return 0.0


def clip_info(path):
    probe = _ffprobe(path)
    video = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"
                  and not (s.get("disposition") or {}).get("attached_pic")), None)
    if video is None:
        raise RuntimeError(f"{os.path.basename(path)} has no video stream")
    audio = any(s.get("codec_type") == "audio" for s in probe.get("streams", []))
    fmt = probe.get("format") or {}
    tags = {**(fmt.get("tags") or {}), **(video.get("tags") or {})}
    tags = {k.lower(): v for k, v in tags.items()}
    rotation = 0
    for side in video.get("side_data_list") or []:
        if "rotation" in side:
            rotation = int(round(float(side["rotation"])))
    rotation = rotation or int(tags.get("rotate", 0) or 0)
    w, h = int(video["width"]), int(video["height"])
    if abs(rotation) % 180 == 90:
        w, h = h, w
    duration = float(video.get("duration") or fmt.get("duration") or 0)
    fps = _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate")) or 30.0
    transfer = video.get("color_transfer", "")
    date = _date(tags.get("com.apple.quicktime.creationdate") or tags.get("creation_time"))
    gps = _iso6709(tags.get("com.apple.quicktime.location.iso6709") or tags.get("location"))
    return {"kind": "clip", "width": w, "height": h, "duration": round(duration, 3), "fps": round(fps, 3),
            "audio": audio, "date": date, "gps": gps, "codec": video.get("codec_name", ""),
            "hdr": transfer in ("smpte2084", "arib-std-b67")}


def info(path):
    kind = kind_of(path)
    out = photo_info(path) if kind == "photo" else clip_info(path)
    if not out.get("date"):
        # No EXIF or creation tag (a messenger copy, a screen recording): the file's own time.
        out["date"] = datetime.fromtimestamp(os.path.getmtime(path), timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        out["date_from"] = "file time"
    out["orientation"] = "portrait" if out["height"] > out["width"] * 1.1 else (
        "landscape" if out["width"] > out["height"] * 1.1 else "square")
    return out


# 10-bit HDR phone clips (HLG/PQ) look grey and washed out without this.
TONEMAP = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,"
           "zscale=t=bt709:m=bt709:r=tv")


def frames(path, start, seconds, fps, width, height, hdr=False, gray=False):
    """Frames of a clip from `start` for `seconds` at a constant `fps`, scaled to
    width x height (upright: ffmpeg applies the rotation), one numpy array at a
    time: [h, w, 3] uint8 (or [h, w] for gray). Never the whole clip in memory."""
    vf = ([TONEMAP] if hdr else []) + [f"fps={fps}", f"scale={width}:{height}:flags=bicubic"]
    pix, ch = ("gray", 1) if gray else ("rgb24", 3)
    cmd = FFMPEG + ["-threads", "4"] + (["-ss", f"{start:.3f}"] if start > 0 else []) + ["-i", path] + (
        ["-t", f"{seconds:.3f}"] if seconds else []) + ["-an", "-vf", ",".join(vf), "-pix_fmt", pix,
                                                         "-f", "rawvideo", "pipe:1"]
    size = width * height * ch
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=size * 2)
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            arr = np.frombuffer(buf, np.uint8)
            yield arr.reshape(height, width) if gray else arr.reshape(height, width, 3)
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def frame_at(path, t, max_side=1024, hdr=False):
    """One frame (PIL, RGB) at t seconds, at most max_side."""
    vf = ([TONEMAP] if hdr else []) + [
        f"scale='min({max_side},iw)':'min({max_side},ih)':force_original_aspect_ratio=decrease"]
    proc = subprocess.run(FFMPEG + ["-ss", f"{max(t, 0):.3f}", "-i", path, "-frames:v", "1", "-vf", ",".join(vf),
                                    "-f", "image2pipe", "-vcodec", "png", "pipe:1"], capture_output=True)
    if proc.returncode or not proc.stdout:
        raise RuntimeError(f"no frame at {t:.2f} s in {os.path.basename(path)}: "
                           f"{proc.stderr.decode(errors='replace')[-300:]}")
    return Image.open(io.BytesIO(proc.stdout)).convert("RGB")


def audio(path, start=0.0, seconds=0.0, rate=48000, channels=2):
    """The clip's sound as float32 [channels, n] (zeros if it has none)."""
    cmd = FFMPEG + (["-ss", f"{start:.3f}"] if start > 0 else []) + ["-i", path] + (
        ["-t", f"{seconds:.3f}"] if seconds else []) + ["-vn", "-ac", str(channels), "-ar", str(rate),
                                                         "-f", "f32le", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True)
    data = np.frombuffer(proc.stdout, np.float32) if proc.returncode == 0 else np.zeros(0, np.float32)
    data = data[:len(data) // channels * channels].reshape(-1, channels).T.copy()
    want = round(seconds * rate) if seconds else data.shape[1]
    if data.shape[1] < want:
        data = np.pad(data, ((0, 0), (0, want - data.shape[1])))
    return data[:, :want]


def even(x):
    return max(2, int(round(x / 2)) * 2)
