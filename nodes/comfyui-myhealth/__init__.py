"""MyHealth Batch: everything MyHealth has queued, in one GPU session.

Started every 5 minutes by Airflow (DAG `myhealth_batch`) when MyHealth has work, as the saved
workflow "MyHealth - batch job". The node:
  1. notes which LLMs are loaded (LLM gate /gate/status),
  2. has MyHealth build every queued plan (MyHealth calls the gate for qwen3.8),
  3. has the loaded LLM write a video prompt for each missing exercise clip,
  4. frees GPU 1 (RTX 3060, small LLMs only — never GPU 0 / RTX 3090) once and renders
     each missing exercise clip with Wan 2.2 TI2V 5B
     (text-to-video, plus start / middle / end stills), uploading each to MyHealth for review,
  5. frees ComfyUI's memory and loads the LLMs from step 1 again.

Env: MYHEALTH_BATCH_TOKEN (MyHealth's internal API), DOC_LLM_URL / DOC_LLM_TOKEN (the gate, admin).
"""
from __future__ import annotations

import io
import os
import random
import time
from fractions import Fraction

import torch

import comfy.model_management
import comfy.utils
import nodes

from . import batch_logic

GATE_URL = os.environ.get("DOC_LLM_URL", "http://llm.llm.svc.cluster.local:8080").rstrip("/")
GATE_TOKEN = os.environ.get("DOC_LLM_TOKEN", "")
APP_TOKEN = os.environ.get("MYHEALTH_BATCH_TOKEN", "")

UNET = "wan2.2_ti2v_5B_fp16.safetensors"
TEXT_ENCODER = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
VAE = "wan2.2_vae.safetensors"
NEGATIVE = ("blurry, low quality, distorted body, extra limbs, extra fingers, deformed hands, bad anatomy, "
            "fused limbs, text, watermark, logo, subtitles, camera shake, cut, jump cut, multiple people, "
            "cropped body, static, frozen, close-up, zoomed in, out of frame, cut off head, cut off feet, "
            "cut off hands, partial body, body leaving the frame, camera movement, panning, zooming, "
            "missing equipment, floating weights, objects merging with the body, wrong exercise")


GATE_GPU = int(os.environ.get("COMFY_GATE_GPU", "1"))


def _wait_vram_settles(timeout: float = 90) -> None:
    if not torch.cuda.is_available():
        return
    device = comfy.model_management.get_torch_device()
    deadline, last = time.monotonic() + timeout, -1
    while time.monotonic() < deadline:
        free = torch.cuda.mem_get_info(device)[0]
        if free - last < 64 * 1024 ** 2:
            return
        last = free
        time.sleep(1.0)


def _free_comfy() -> None:
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()


def _webm(images: torch.Tensor, fps: float, crf: float = 32.0) -> bytes:
    import av

    buf = io.BytesIO()
    container = av.open(buf, mode="w", format="webm")
    stream = container.add_stream("libvpx-vp9", rate=Fraction(round(fps * 1000), 1000))
    stream.width, stream.height = images.shape[-2], images.shape[-3]
    stream.pix_fmt, stream.bit_rate, stream.options = "yuv420p", 0, {"crf": str(crf)}
    for frame in images:
        rgb = torch.clamp(frame[..., :3] * 255, 0, 255).to(device="cpu", dtype=torch.uint8).numpy()
        for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
            container.mux(packet)
    container.mux(stream.encode())
    container.close()
    return buf.getvalue()


def _jpeg(frame: torch.Tensor) -> bytes:
    from PIL import Image

    arr = torch.clamp(frame[..., :3] * 255, 0, 255).to(device="cpu", dtype=torch.uint8).numpy()
    out = io.BytesIO()
    Image.fromarray(arr).save(out, "JPEG", quality=85, optimize=True)
    return out.getvalue()


class ClipRenderer:
    """Loads Wan once for the whole batch, renders one clip per call."""

    def __init__(self, width: int, height: int, frames: int, steps: int, fps: float):
        self.width, self.height, self.frames, self.steps, self.fps = width, height, frames, steps, fps
        self.models = None

    def _load(self):
        from comfy_extras.nodes_model_advanced import ModelSamplingSD3

        model = nodes.UNETLoader().load_unet(UNET, "default")[0]
        clip = nodes.CLIPLoader().load_clip(TEXT_ENCODER, "wan")[0]
        vae = nodes.VAELoader().load_vae(VAE)[0]
        model = ModelSamplingSD3().patch(model, 8.0)[0]
        negative = nodes.CLIPTextEncode().encode(clip, NEGATIVE)[0]
        self.models = (model, clip, vae, negative)

    def __call__(self, item: dict) -> dict:
        from comfy_extras.nodes_wan import Wan22ImageToVideoLatent

        if self.models is None:
            self._load()
        model, clip, vae, negative = self.models
        started = time.monotonic()
        seed = random.randint(1, 2 ** 31 - 1)
        positive = nodes.CLIPTextEncode().encode(clip, item["prompt"])[0]
        latent = Wan22ImageToVideoLatent.execute(vae, self.width, self.height, self.frames, 1)[0]
        samples = nodes.common_ksampler(model, seed, self.steps, 5.0, "uni_pc", "simple", positive, negative, latent)[0]
        images = nodes.VAEDecode().decode(vae, samples)[0]
        if images.dim() == 5:  # [batch, frames, H, W, C] -> [frames, H, W, C]
            images = images.reshape(-1, *images.shape[-3:])
        last = images.shape[0] - 1
        out = {"clip": _webm(images, self.fps), "seed": seed,
               "step1": _jpeg(images[0]), "step2": _jpeg(images[last // 2]), "step3": _jpeg(images[last])}
        out["seconds"] = int(time.monotonic() - started)
        del samples, images, positive
        return out


class MyHealthBatch:
    """Build every queued MyHealth plan and render the missing exercise clips, with one LLM unload/reload."""

    @classmethod
    def INPUT_TYPES(cls):  # noqa: N802
        return {"required": {
            "myhealth_url": ("STRING", {"default": "http://myhealth-internal.myhealth.svc.cluster.local:8081",
                                        "tooltip": "MyHealth's internal API (not the public site)"}),
            "width": ("INT", {"default": 960, "min": 320, "max": 1280, "step": 32}),
            "height": ("INT", {"default": 544, "min": 320, "max": 1280, "step": 32}),
            "frames": ("INT", {"default": 73, "min": 17, "max": 121, "step": 4, "tooltip": "4n+1; 73 = 3 s at 24 fps"}),
            "steps": ("INT", {"default": 20, "min": 4, "max": 50}),
            "fps": ("FLOAT", {"default": 24.0, "min": 8.0, "max": 30.0}),
            "max_clips": ("INT", {"default": 30, "min": 0, "max": 200,
                                  "tooltip": "Clips per batch at most (about 4 min each); the rest wait for the next batch"}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("summary",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "myhealth"

    @classmethod
    def IS_CHANGED(cls, **_kw):  # noqa: N802
        return float("nan")  # always run: the queue is different every time

    def run(self, myhealth_url, width, height, frames, steps, fps, max_clips):
        if not APP_TOKEN:
            raise ValueError("MYHEALTH_BATCH_TOKEN is not set in ComfyUI's environment")
        app = batch_logic.Http(myhealth_url, APP_TOKEN)
        gate = batch_logic.Gate(batch_logic.Http(GATE_URL, GATE_TOKEN))
        bar = comfy.utils.ProgressBar(100)

        def progress(done, total, text):
            bar.update_absolute(int(100 * done / max(total, 1)), 100)
            print(f"[myhealth] {text}")

        def free_gpu():
            # Explicitly target GPU 1 (RTX 3060, small LLMs): inside the pinned pod,
            # CUDA device.index is 0, which on the gate is the RTX 3090 (big LLMs).
            unloaded = gate.unload(GATE_GPU)
            if unloaded:
                print(f"[myhealth] unloaded from GPU {GATE_GPU}: {', '.join(unloaded)}")
            _wait_vram_settles()

        renderer = ClipRenderer(width, height, frames, steps, fps)
        summary = batch_logic.run_batch(app, gate, renderer, _free_comfy, progress=progress, free_gpu=free_gpu,
                                        gpu=GATE_GPU, max_clips=max_clips)
        text = (f"AI jobs: {summary['jobs_done']}/{summary['jobs']} done, {summary['jobs_failed']} failed. "
                f"Clips: {summary['clips_done']} rendered, {summary['clips_failed']} failed. "
                f"LLMs before: {', '.join(summary['before']) or 'none'}; reloaded: {', '.join(summary['restored']) or 'none'}."
                + (f" Note: {summary['note']}" if summary["note"] else ""))
        print(f"[myhealth] {text}")
        return {"ui": {"text": [text]}, "result": (text,)}


NODE_CLASS_MAPPINGS = {"MyHealthBatch": MyHealthBatch}
NODE_DISPLAY_NAME_MAPPINGS = {"MyHealthBatch": "MyHealth Batch (plans + exercise clips)"}
