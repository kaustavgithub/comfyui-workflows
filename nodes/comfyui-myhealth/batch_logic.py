"""MyHealth GPU batch: one LLM unload/reload for everything that's queued.

  1. note which LLMs the gate has loaded (`/gate/status`),
  2. let MyHealth run every queued AI job (plans, tips, ...) through the gate and wait,
  3. while that LLM is still loaded, let it write the video prompt for each missing clip,
  4. render every missing exercise clip (render_clip, from the node) on ComfyUI's own GPU
     without unloading LLMs from GPU 0 (RTX 3090),
  5. give the GPUs back: load the LLMs that were loaded before, unless someone loaded
     another model meanwhile (then their choice stands, like the documentary runs).

Standard library only (no torch / ComfyUI imports), so it can be tested on its own.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

NET_ERRORS = (urllib.error.URLError, OSError, ValueError)


class Http:
    def __init__(self, base: str, token: str, log=print):
        self.base, self.token, self.log = base.rstrip("/"), token, log

    def call(self, method: str, path: str, body=None, timeout: float = 30, files=None, form=None):
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        data = None
        if files is not None:
            data, ctype = _multipart(form or {}, files)
            headers["Content-Type"] = ctype
        elif form is not None:
            data = urllib.parse.urlencode(form).encode()
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        elif body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
        return json.loads(raw) if raw else {}


def _multipart(form: dict, files: dict) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in form.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    for k, (filename, data, ctype) in files.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"; filename="{filename}"\r\n'
                     f'Content-Type: {ctype}\r\n\r\n'.encode() + data + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"



class Gate:
    """The LLM gate, with ComfyUI's admin token (DOC_LLM_TOKEN)."""

    def __init__(self, http: Http):
        self.http = http

    def running(self) -> list[str]:
        return list(self.http.call("GET", "/gate/status").get("running", []))

    def unload(self, gpu: int) -> list[str]:
        return list(self.http.call("POST", f"/gate/unload?gpu={gpu}", {}, timeout=120).get("unloaded", []))

    def load(self, model: str) -> None:
        """A 1-token request: llama-swap starts the model (the gate frees ComfyUI's VRAM first)."""
        self.http.call("POST", "/v1/chat/completions", {"model": model, "max_tokens": 1,
                                                        "messages": [{"role": "user", "content": "hi"}]}, timeout=600)


def run_batch(app: Http, gate: Gate, render_clip, free_comfy, progress=lambda done, total, text: None,
              free_gpu=None, gpu: int | None = None, max_clips: int = 30, llm_timeout: float = 4 * 3600,
              poll: float = 5.0, log=print) -> dict:
    """The whole batch. render_clip(item) -> dict(clip=bytes, step1..3=bytes, seed=int, seconds=int).
    free_comfy() unloads ComfyUI's own models at the end. Returns a summary."""
    summary = {"before": [], "jobs": 0, "jobs_done": 0, "jobs_failed": 0, "clips_done": 0, "clips_failed": 0,
               "restored": [], "note": ""}
    try:
        summary["before"] = before = gate.running()
        log(f"[myhealth] LLMs loaded before the batch: {', '.join(before) or 'none'}")
    except NET_ERRORS as e:
        before = None
        log(f"[myhealth] could not read the loaded LLMs ({e}); nothing will be reloaded after the batch")
    used: set[str] = set()
    try:
        status = app.call("GET", "/internal/batch")
        # ---- 1. AI jobs (plans first): MyHealth calls the LLM gate itself
        if status.get("llm_queued"):
            started = app.call("POST", "/internal/batch/llm/start", {})
            summary["jobs"] = total = started.get("started", 0)
            deadline = time.monotonic() + llm_timeout
            while time.monotonic() < deadline:
                p = app.call("GET", "/internal/batch/llm")
                cur = p.get("current") or {}
                progress(p.get("done", 0) + p.get("failed", 0), max(total, 1),
                         f"AI jobs {p.get('done', 0)}/{total}" + (f": {cur.get('stage', '')}" if cur else ""))
                if not p.get("open") and not p.get("left"):
                    summary["jobs_done"], summary["jobs_failed"] = p.get("done", 0), p.get("failed", 0)
                    break
                time.sleep(poll)
            else:
                summary["note"] = "AI jobs did not finish in time"
            used.add("qwen3.8:27b")
        # ---- 2. clip prompts: the LLM is still loaded, so it writes the video prompts now
        clips = app.call("GET", "/internal/batch").get("clips", [])[:max_clips]
        if clips:
            progress(0, 1, f"Writing {len(clips)} clip prompt(s)")
            try:
                r = app.call("POST", "/internal/batch/clip-prompts", {}, timeout=1800)
                log(f"[myhealth] clip prompts: {r.get('written', 0)} written by the LLM, "
                    f"{r.get('kept_template', 0)} kept the template")
                used.add("qwen3.8:27b")
            except NET_ERRORS as e:
                log(f"[myhealth] clip prompts failed ({e}); using the template prompts")
            clips = app.call("GET", "/internal/batch").get("clips", [])[:max_clips]
        # ---- 3. clips: clear ComfyUI's own GPU if requested (never unload GPU 0 LLMs by default)
        if clips and (free_gpu is not None or gpu is not None):
            try:
                (free_gpu or (lambda: gate.unload(gpu)))()
            except NET_ERRORS as e:
                log(f"[myhealth] could not free GPU {gpu} ({e}); trying anyway")
        if clips:
            for i, item in enumerate(clips):
                progress(i, len(clips), f"Clip {i + 1}/{len(clips)}: {item['name']}")
                try:
                    out = render_clip(item)
                    files = {"clip": ("clip.webm", out["clip"], "video/webm")}
                    files.update({f"step{n}": (f"step{n}.jpg", out[f"step{n}"], "image/jpeg") for n in (1, 2, 3)})
                    app.call("POST", f"/internal/batch/clips/{urllib.parse.quote(item['exercise_id'])}",
                             files=files, form={"seed": out.get("seed", 0), "render_seconds": out.get("seconds", 0),
                                                "prompt": item.get("prompt", "")}, timeout=120)
                    summary["clips_done"] += 1
                except Exception as e:  # one bad clip must not stop the batch
                    summary["clips_failed"] += 1
                    log(f"[myhealth] clip {item['exercise_id']} failed: {e}")
                    try:
                        app.call("POST", f"/internal/batch/clips/{urllib.parse.quote(item['exercise_id'])}/failed",
                                 form={"error": str(e)[:400]})
                    except NET_ERRORS:
                        pass
            progress(len(clips), len(clips), "Clips done")
    finally:
        try:
            free_comfy()
        except Exception as e:  # noqa: BLE001
            log(f"[myhealth] freeing ComfyUI's memory failed: {e}")
        if before is not None:
            summary["restored"] = restore(gate, before, used, log)
    return summary


def restore(gate: Gate, before: list[str], used: set[str], log=print) -> list[str]:
    """Load the LLMs that were loaded before the batch, unless someone else loaded a model meanwhile."""
    try:
        now = gate.running()
    except NET_ERRORS as e:
        log(f"[myhealth] could not read the loaded LLMs ({e}); not reloading {before}")
        return []
    other = [m for m in now if m not in used and m not in before]
    if other:
        log(f"[myhealth] {', '.join(other)} was loaded during the batch: leaving it, not reloading {before}")
        return []
    done = []
    for m in before:
        if m in now:
            continue
        log(f"[myhealth] batch done: loading {m} again (it was loaded before)")
        try:
            gate.load(m)
            done.append(m)
        except NET_ERRORS as e:
            log(f"[myhealth] reloading {m} failed: {e}")
    return done
