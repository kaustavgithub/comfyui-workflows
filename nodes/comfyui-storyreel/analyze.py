"""What is good in each clip and photo: measured signals, then a vision caption.

Video signals come from one pass over a small proxy (SIGNAL_FPS frames a
second, SIGNAL_WIDTH wide, streamed from ffmpeg):
  sharp   Laplacian variance (blur: low against the clip's own best)
  motion  mean frame difference (something happens)
  shake   high-frequency camera jitter: the frame-to-frame shift
          (phase correlation) minus its 1 s moving average, as a share of
          the frame width; a handheld walk or a bumped phone is high
  bright  mean luminance (too dark / blown out)
  cut     colour-histogram change (a scene cut inside the clip)
  cx, cy  where the subject is: the largest face (when OpenCV has its Haar
          cascade), else the part in focus, weighted by spectral-residual
          saliency and motion (for the 9:16 crop)
  sound   RMS level in dB (dead air: no sound and no motion)
Each shot (between cuts) gets its best 2-6 s windows: no shaky, blurred or
dark frames, as much sharpness, motion and sound as possible.
"""
import json
import os
import time

import cv2
import numpy as np

from . import media

VERSION = 2  # bump when the signals or candidates change: the cache is redone
SIGNAL_FPS = 15  # shake is 2-8 Hz: 8 fps aliased it away
SIGNAL_WIDTH = 320
SHAKE_BAD = 0.012  # jitter (share of width per frame) above which a frame counts as shaky
MIN_WINDOW, MAX_WINDOW = 2.0, 6.0
CANDIDATES_PER_CLIP = 3

_face = None


def _faces(gray):
    global _face
    if _face is None:
        # OpenCV 5 (the image's) moved the Haar cascades out of the main module: then
        # saliency and motion alone find the subject.
        make = getattr(cv2, "CascadeClassifier", None)
        path = os.path.join(getattr(getattr(cv2, "data", None), "haarcascades", ""), "haarcascade_frontalface_default.xml")
        _face = make(path) if make and os.path.exists(path) else False
        if _face is not False and _face.empty():
            _face = False
    if _face is False:
        return []
    return _face.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(18, 18))


def _saliency(gray):
    """Spectral residual saliency (Hou & Zhang 2007) on a 64-px copy: [h, w] float in 0..1."""
    small = cv2.resize(gray, (64, max(int(64 * gray.shape[0] / gray.shape[1]), 8)), interpolation=cv2.INTER_AREA)
    f = np.fft.fft2(small.astype(np.float32))
    log_amp = np.log(np.abs(f) + 1e-6)
    residual = log_amp - cv2.blur(log_amp, (3, 3))
    sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * np.angle(f)))) ** 2
    sal = cv2.GaussianBlur(sal.astype(np.float32), (0, 0), 2.5)
    return sal / (sal.max() + 1e-9)


def _centre(gray, prev, faces):
    """(cx, cy, confidence) in 0..1: the largest face; else where the picture is
    in focus (the subject against a soft background: the strongest cue in
    phone and wildlife footage), weighted by saliency and motion."""
    h, w = gray.shape
    if len(faces):
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        return (x + fw / 2) / w, (y + fh / 2) / h, 1.0
    sal = _saliency(gray)
    size = (sal.shape[1], sal.shape[0])
    focus = cv2.GaussianBlur(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (0, 0), max(w / 40, 2))
    focus = cv2.resize(focus, size, interpolation=cv2.INTER_AREA)
    focus = focus / (focus.max() + 1e-9)
    weight = focus ** 2 * (0.4 + sal)
    if prev is not None:
        diff = cv2.resize(cv2.absdiff(gray, prev), size, interpolation=cv2.INTER_AREA)
        diff = cv2.GaussianBlur(diff.astype(np.float32), (0, 0), 2.0)
        if diff.max() > 8:
            weight = weight * (1 + diff / diff.max())
    weight = weight ** 2  # the peak, not the whole frame
    total = weight.sum() + 1e-9
    ys, xs = np.mgrid[0:weight.shape[0], 0:weight.shape[1]]
    cx, cy = (xs * weight).sum() / total / weight.shape[1], (ys * weight).sum() / total / weight.shape[0]
    peak = float(weight.max() / (weight.mean() + 1e-9))
    return float(cx), float(cy), min(peak / 40, 1.0)


def _moving(x, n):
    if len(x) < 2 or n < 2:
        return np.asarray(x, np.float32)
    k = np.ones(n, np.float32) / n
    pad = np.pad(np.asarray(x, np.float32), (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(pad, k, mode="valid")


def _camera_shift(prev, gray, prev_f, f32, hann):
    """The camera's move between two frames in pixels: tracked corners and a
    RANSAC fit, so a subject moving on its own (a runner, a car, a wave)
    doesn't count; phase correlation when there are too few corners."""
    pts = cv2.goodFeaturesToTrack(prev, maxCorners=200, qualityLevel=0.01, minDistance=8, blockSize=7)
    if pts is not None and len(pts) >= 12:
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, winSize=(21, 21), maxLevel=3)
        ok = status.reshape(-1) == 1
        if ok.sum() >= 10:
            m, inliers = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if m is not None and inliers is not None and inliers.sum() >= 8:
                return float(m[0, 2]), float(m[1, 2])
    (dx, dy), _ = cv2.phaseCorrelate(prev_f, f32, hann)
    return float(dx), float(dy)


def video_signals(path, info):
    w = SIGNAL_WIDTH
    h = media.even(w * info["height"] / info["width"])
    hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
    out = {k: [] for k in ("sharp", "motion", "dx", "dy", "bright", "cut", "cx", "cy", "conf")}
    prev, prev_f, prev_hist = None, None, None
    for i, rgb in enumerate(media.frames(path, 0, 0, SIGNAL_FPS, w, h, hdr=info.get("hdr"))):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        f32 = gray.astype(np.float32)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        out["sharp"].append(float(cv2.Laplacian(gray, cv2.CV_32F).var()))
        out["bright"].append(float(gray.mean() / 255))
        if prev is None:
            out["motion"].append(0.0)
            out["dx"].append(0.0)
            out["dy"].append(0.0)
            out["cut"].append(0.0)
        else:
            out["motion"].append(float(cv2.absdiff(gray, prev).mean() / 255))
            dx, dy = _camera_shift(prev, gray, prev_f, f32, hann)
            out["dx"].append(dx / w)
            out["dy"].append(dy / w)
            out["cut"].append(float(1 - cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)))
        faces = _faces(gray) if i % 2 == 0 else []
        cx, cy, conf = _centre(gray, prev, faces)
        out["cx"].append(round(cx, 4))
        out["cy"].append(round(cy, 4))
        out["conf"].append(round(conf, 3))
        prev, prev_f, prev_hist = gray, f32, hist
    n = len(out["sharp"])
    if n == 0:
        raise RuntimeError(f"no frames decoded from {os.path.basename(path)}")
    # Shake: the shift's high-frequency part (a smooth pan is fine, a jitter isn't).
    dx, dy = np.array(out["dx"]), np.array(out["dy"])
    # A cut gives one huge bogus shift: not shake.
    jump = np.array(out["cut"]) > 0.5
    dx[jump], dy[jump] = 0, 0
    jx, jy = dx - _moving(dx, SIGNAL_FPS), dy - _moving(dy, SIGNAL_FPS)
    shake = np.sqrt(_moving(jx ** 2 + jy ** 2, SIGNAL_FPS // 2))
    out["shake"] = [round(float(s), 5) for s in shake]
    out["pan"] = [round(float(v), 5) for v in np.hypot(_moving(dx, SIGNAL_FPS), _moving(dy, SIGNAL_FPS))]
    del out["dx"], out["dy"]
    out["sound"] = _sound(path, n) if info.get("audio") else [-90.0] * n
    for k in ("sharp", "motion", "bright", "cut"):
        out[k] = [round(v, 5) for v in out[k]]
    return out


def _sound(path, n):
    rate = 8000
    wav = media.audio(path, rate=rate, channels=1)[0]
    step = rate // SIGNAL_FPS
    out = []
    for i in range(n):
        part = wav[i * step:(i + 1) * step]
        rms = float(np.sqrt(np.mean(part ** 2))) if len(part) else 0.0
        out.append(round(20 * np.log10(rms + 1e-5), 1))
    return out


def _shots(sig):
    """Frame ranges [a, b) between scene cuts, at least 1 s long."""
    cut = np.array(sig["cut"])
    motion = np.array(sig["motion"])
    n = len(cut)
    edges = [0]
    for i in range(1, n):
        if cut[i] > 0.45 and motion[i] > 0.06 and i - edges[-1] >= SIGNAL_FPS:
            edges.append(i)
    edges.append(n)
    return [(a, b) for a, b in zip(edges, edges[1:]) if b > a]


def frame_quality(sig):
    """Per proxy frame: (quality, bad) where bad = shaky, blurred, too dark or blown out."""
    sharp = np.array(sig["sharp"])
    ref = max(np.percentile(sharp, 90), 1e-6)
    s_sharp = np.clip(sharp / ref, 0, 1)
    shake = np.array(sig["shake"]) / SHAKE_BAD
    bright = np.array(sig["bright"])
    s_expo = np.clip(1 - np.abs(bright - 0.48) * 1.6, 0, 1)
    s_motion = np.clip(np.array(sig["motion"]) / 0.025, 0, 1)
    s_sound = np.clip((np.array(sig["sound"]) + 50) / 30, 0, 1)
    life = np.maximum(s_motion, 0.8 * s_sound)  # dead air: no motion, no sound
    q = 0.35 * s_sharp + 0.2 * s_expo + 0.3 * life + 0.15 * (1 - np.clip(shake, 0, 1)) \
        - 0.5 * np.clip(shake - 0.6, 0, 2)
    bad = (shake > 1.0) | (s_sharp < 0.3) | (bright < 0.06) | (bright > 0.95)
    return q, bad


def candidates(sig, duration):
    """The best 2-6 s windows: per shot the best, a second one in shots of 9 s or
    more, then the CANDIDATES_PER_CLIP best overall. A clip shorter than 2 s is
    one window, whole."""
    fps = SIGNAL_FPS
    q, bad = frame_quality(sig)
    n = len(q)
    if duration < MIN_WINDOW + 0.2 or n < MIN_WINDOW * fps:
        return [{"span": [0.0, round(duration, 2)], "score": round(float(q.mean()), 3),
                 "weak": bool(bad.mean() > 0.3)}]
    found = []
    for a, b in _shots(sig):
        picks = []
        for _ in range(2 if (b - a) >= 9 * fps else 1):
            best = None
            for length in range(int(MIN_WINDOW * fps), int(MAX_WINDOW * fps) + 1, fps // 2):
                for s in range(a, b - length + 1, 2):
                    e = s + length
                    if any(not (e <= ps or s >= pe) for ps, pe, _ in picks):
                        continue
                    share_bad = bad[s:e].mean()
                    if share_bad > 0.1:
                        continue
                    # Longer is better up to 4 s (a story beat), not beyond.
                    score = q[s:e].mean() + 0.03 * min(length / fps, 4.0) - share_bad
                    if best is None or score > best[2]:
                        best = (s, e, float(score))
            if best is None:
                break
            picks.append(best)
        found += picks
    if not found:
        # Everything is shaky or soft: the least bad 2 s, marked weak.
        length = int(MIN_WINDOW * fps)
        s = max(range(0, n - length + 1), key=lambda i: q[i:i + length].mean() - bad[i:i + length].mean())
        found = [(s, s + length, float(q[s:s + length].mean()) - 1.0)]
        weak = True
    else:
        weak = False
    found.sort(key=lambda x: -x[2])
    out = []
    for s, e, score in found[:CANDIDATES_PER_CLIP]:
        span = [round(s / fps, 2), round(min(e / fps, duration), 2)]
        out.append({"span": span, "score": round(score, 3), "weak": weak,
                    "shake": round(float(np.mean(sig["shake"][s:e]) / SHAKE_BAD), 2),
                    "motion": round(float(np.mean(sig["motion"][s:e])), 4),
                    "sound": round(float(np.max(sig["sound"][s:e])), 1)})
    out.sort(key=lambda c: c["span"][0])
    return out


def good_mask(sig):
    """Per proxy frame: usable (not shaky, blurred or dark), for stretching a segment."""
    return [not b for b in frame_quality(sig)[1]]


def photo_signals(img):
    """Sharpness (Laplacian variance at 1024 px), exposure and the subject centre of a PIL photo."""
    rgb = np.asarray(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (SIGNAL_WIDTH, media.even(SIGNAL_WIDTH * gray.shape[0] / gray.shape[1])),
                       interpolation=cv2.INTER_AREA)
    cx, cy, conf = _centre(small, None, _faces(small))
    bright = float(gray.mean() / 255)
    clipped = float(((gray < 5) | (gray > 250)).mean())
    return {"sharp": round(float(cv2.Laplacian(gray, cv2.CV_32F).var()), 1), "bright": round(bright, 3),
            "clipped": round(clipped, 3), "cx": round(cx, 3), "cy": round(cy, 3), "conf": round(conf, 3)}


class Cache:
    """One JSON per file (by content hash) and its keyframes, on the volume."""

    def __init__(self, folder):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)

    def path(self, key, suffix=".json"):
        return os.path.join(self.folder, key + suffix)

    def get(self, key):
        try:
            with open(self.path(key)) as f:
                entry = json.load(f)
            return entry if entry.get("version") == VERSION else None
        except (OSError, ValueError):
            return None

    def put(self, key, entry):
        entry = {**entry, "version": VERSION, "saved": time.strftime("%Y-%m-%dT%H:%M:%S")}
        tmp = self.path(key, ".json.tmp")
        with open(tmp, "w") as f:
            json.dump(entry, f)
        os.replace(tmp, self.path(key))
