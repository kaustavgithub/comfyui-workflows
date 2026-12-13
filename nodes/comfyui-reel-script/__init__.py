"""Reel script nodes: ordered photos -> vision notes -> spoken voiceover.

The homelab's LLM gate (apps/llm) exposes an OpenAI-compatible API in front
of llama-swap, which starts each model on its own GPUs. These nodes use the
same DOC_LLM_URL / DOC_LLM_TOKEN that comfyui-documentary uses, so ComfyUI's
admin token can load the writer model over the vision model.

  Reel Vision Notes      one image + a prompt -> a text observation
  Reel Script Writer     notes + a prompt (with {pass_1_notes}) -> a script
  Save Reel Script       writes the script to
                         output/bird_reel_scripts/<prefix>_<timestamp>.txt
"""
import base64
import io
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

import folder_paths

from . import llm_restore

LLM_URL = os.environ.get("DOC_LLM_URL", "http://llm.llm.svc.cluster.local:8080").rstrip("/")
LLM_TOKEN = os.environ.get("DOC_LLM_TOKEN", "")
LLM_RESTORE = llm_restore.Restorer(LLM_URL, LLM_TOKEN, log=lambda m: print(m.replace("[documentary]", "[reel-script]")))


def _image_b64(image, max_side=1024):
    arr = (image[0].detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    pil = Image.fromarray(arr)
    pil.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def _llm_request(body, timeout=900):
    LLM_RESTORE.remember(body.get("model"))
    headers = {"Content-Type": "application/json"}
    if LLM_TOKEN:
        headers["Authorization"] = f"Bearer {LLM_TOKEN}"
    req = urllib.request.Request(f"{LLM_URL}/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        error = e.read().decode(errors="replace")[:500]
        raise RuntimeError(f"LLM ({LLM_URL}, {body.get('model')}) said {e.code}: {error}")


class ReelVisionNotes:
    """One photo -> restrained visual notes for the writer pass."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "shot_label": ("STRING", {"default": "Shot 1"}),
                "model": ("STRING", {"default": "qwen2.5vl:7b",
                                     "tooltip": "Vision model served by the LLM gate"}),
                "temperature": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 2.0, "step": 0.05}),
                "max_tokens": ("INT", {"default": 1024, "min": 1, "max": 8192}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
                "think": ("BOOLEAN", {"default": False,
                                      "tooltip": "Enable the model's thinking/reasoning tokens when it supports them"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("notes",)
    FUNCTION = "run"
    CATEGORY = "reel script"

    def run(self, image, prompt, shot_label, model, temperature, max_tokens, seed, think):
        label = shot_label.strip() or "Shot"
        content = [{"type": "text", "text": prompt.strip()},
                   {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_image_b64(image)}"}}]
        body = {
            "model": model,
            "messages": [
                {"role": "system",
                 "content": f"You are analysing one photo from an ordered sequence of six bird photos. "
                            f"This is {label}. Report only what you can see."},
                {"role": "user", "content": content},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "chat_template_kwargs": {"enable_thinking": bool(think)},
        }
        reply = _llm_request(body)["choices"][0]["message"].get("content") or ""
        return (f"[{label}]\n{reply.strip()}",)


class ReelScriptWriter:
    """Combined visual notes -> a 35-second spoken-word voiceover script."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "notes": ("STRING", {"forceInput": True}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "model": ("STRING", {"default": "qwen3.8-fast",
                                     "tooltip": "Writer model served by the LLM gate. "
                                                "qwen3.8-fast is qwen3.8:27b with thinking disabled"}),
                "temperature": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 2.0, "step": 0.05}),
                "repeat_penalty": ("FLOAT", {"default": 1.15, "min": 0.0, "max": 2.0, "step": 0.01}),
                "top_p": ("FLOAT", {"default": 0.92, "min": 0.0, "max": 1.0, "step": 0.01}),
                "max_tokens": ("INT", {"default": 2048, "min": 1, "max": 16384}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
                "think": ("BOOLEAN", {"default": False,
                                      "tooltip": "Enable the model's thinking/reasoning tokens when it supports them"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("script",)
    FUNCTION = "run"
    CATEGORY = "reel script"

    def run(self, notes, prompt, model, temperature, repeat_penalty, top_p, max_tokens, seed, think):
        text = prompt.strip().replace("{pass_1_notes}", notes.strip())
        if "{pass_1_notes}" not in prompt:
            text = f"{prompt.strip()}\n\nPhoto notes:\n{notes.strip()}"
        body = {
            "model": model,
            "messages": [
                {"role": "system",
                 "content": "You are a spoken-word wildlife voiceover writer. Follow the user's rules exactly."},
                {"role": "user", "content": text},
            ],
            "temperature": temperature,
            "repeat_penalty": repeat_penalty,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "seed": seed,
            "chat_template_kwargs": {"enable_thinking": bool(think)},
        }
        return (_llm_request(body)["choices"][0]["message"].get("content") or "",)


class ReelSaveScript:
    """Write the finished script to output/<folder>/<prefix>_<timestamp>.txt."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True}),
                "folder": ("STRING", {"default": "bird_reel_scripts"}),
                "filename_prefix": ("STRING", {"default": "bird_reel_script"}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("saved_path",)
    FUNCTION = "run"
    CATEGORY = "reel script"
    OUTPUT_NODE = True

    def run(self, text, folder, filename_prefix):
        out_dir = os.path.join(folder_paths.get_output_directory(), folder.strip())
        os.makedirs(out_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        name = f"{filename_prefix.strip() or 'bird_reel_script'}_{stamp}.txt"
        path = os.path.join(out_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return {"ui": {"text": (path,)}, "result": (path,)}


class ReelScriptToStoryboard:
    """Parse a [Shot N] script into the documentary storyboard the TTS and
    Ken Burns nodes take, so a generated voiceover can become a reel."""

    @classmethod
    def INPUT_TYPES(cls):
        images = {f"image_{i}": ("IMAGE",) for i in range(1, 7)}
        return {
            "required": {
                **images,
                "script": ("STRING", {"multiline": True, "default": ""}),
                "title": ("STRING", {"default": "Bird reel"}),
                "mood": ("STRING", {"default": "behind the lens",
                                    "tooltip": "The documentary mood name: picks the TTS voice and music colour"}),
                "max_seconds": ("FLOAT", {"default": 45.0, "min": 0.0, "max": 90.0, "step": 5.0,
                                          "tooltip": "Longest reel; narration is sped up if it would overrun (0: 90 s)"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
            },
        }

    RETURN_TYPES = ("DOC_STORYBOARD", "STRING")
    RETURN_NAMES = ("storyboard", "narration")
    FUNCTION = "run"
    CATEGORY = "reel script"

    @staticmethod
    def _split(script, n):
        import re

        text = script.replace("\r\n", "\n").replace("**", "").replace("#", "")
        parts = re.split(r"\[\s*shot\s*(\d+)\s*\]\s*", text, flags=re.I)
        found = {}
        if len(parts) >= 3:
            for i in range(1, len(parts) - 1, 2):
                found[int(parts[i])] = parts[i + 1]
        if not found:
            parts = re.split(r"(?:^|\n)\s*shot\s*(\d+)\s*[:\-\u2013\u2014]\s*", text, flags=re.I)
            for i in range(1, len(parts) - 1, 2):
                found[int(parts[i])] = parts[i + 1]
        if found:
            missing = [i for i in range(1, n + 1) if i not in found]
            if missing:
                raise ValueError(f"script is missing {', '.join(f'[Shot {i}]' for i in missing)}")
            lines = [found[i] for i in range(1, n + 1)]
        else:
            paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
            if len(paras) != n:
                raise ValueError(f"script has no [Shot 1]...[Shot {n}] labels and {len(paras)} paragraphs "
                                 f"for {n} photos")
            lines = paras
        lines = [re.sub(r"\s+", " ", re.sub(r"^[\s\"\u201c]+|[\s\"\u201d]+$", "", p)).strip() for p in lines]
        if any(not p for p in lines):
            raise ValueError("script has an empty shot; every shot needs a line")
        return lines

    def run(self, script, title, mood, max_seconds, seed, **images):
        LLM_RESTORE.remember()  # reload the LLMs the TTS/video steps unload, after the job
        n = 6
        imgs = [images.get(f"image_{i}") for i in range(1, n + 1)]
        if any(im is None for im in imgs):
            raise ValueError(f"connect all {n} photos")
        lines = self._split(script, n)
        storyboard = {
            "images": imgs,
            "texts": lines,
            "title": title.strip(),
            "hook": "",
            "outro": "",
            "mood": mood.strip() or "behind the lens",
            "custom_style": "",
            "brief": "",
            "subjects": [""] * n,
            "language": "English",
            "target": "Instagram reel",
            "max_seconds": float(max_seconds),
            "details": [""] * n,
            "motions": [],
            "cover": None,
            "seed": int(seed),
        }
        return storyboard, "\n\n".join(f"[Shot {i}] {t}" for i, t in enumerate(lines, 1))


def _hook_job_end():
    """Restore the LLMs that were loaded before a run once the queue is idle."""
    try:
        import execution
    except ImportError:
        return
    queue_cls = getattr(execution, "PromptQueue", None)
    done = getattr(queue_cls, "task_done", None)
    if done is None or getattr(done, "_reel_script", False):
        return

    def task_done(self, *args, **kwargs):
        result = done(self, *args, **kwargs)
        try:
            LLM_RESTORE.after_job(self)
        except Exception as e:
            print(f"[reel-script] LLM reload after the run failed: {e}")
        return result

    task_done._reel_script = True
    queue_cls.task_done = task_done


_hook_job_end()


NODE_CLASS_MAPPINGS = {
    "ReelVisionNotes": ReelVisionNotes,
    "ReelScriptWriter": ReelScriptWriter,
    "ReelSaveScript": ReelSaveScript,
    "ReelScriptToStoryboard": ReelScriptToStoryboard,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ReelVisionNotes": "Reel Vision Notes (LLM)",
    "ReelScriptWriter": "Reel Spoken Script Writer (LLM)",
    "ReelSaveScript": "Save Reel Script (timestamped)",
    "ReelScriptToStoryboard": "Reel Script to Storyboard (TTS/video)",
}

# ReelSpeciesID: BioCLIP species identification (same as Documentary workflow)
try:
    from comfyui_documentary import species as species_id
    _HAS_SPECIES = True
except Exception:
    _HAS_SPECIES = False
    import traceback
    traceback.print_exc()

import torch
from PIL import Image
import numpy as np

class ReelSpeciesID:
    """Identify bird/mammal species in photos using BioCLIP 2 (same as Documentary).
    Connect up to 6 images. Optional: per-image names/notes from a PrimitiveStringMultiline
    (one per line, in photo order). Outputs a list of identified common names and facts
    that can be fed to the vision/writer prompts."""
    @classmethod
    def INPUT_TYPES(cls):
        optional = {}
        for i in range(1, 7):
            optional[f"image_{i}"] = ("IMAGE", {"tooltip": f"Photo {i}"})
            optional[f"name_{i}"] = ("STRING", {"default": "", "tooltip": f"Known name for photo {i} (overrides BioCLIP)"})
            optional[f"note_{i}"] = ("STRING", {"default": "", "tooltip": f"Note for photo {i} (may contain species name)"})
        return {
            "required": {
                "min_confidence": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                             "tooltip": "Minimum BioCLIP probability to accept the species"}),
                "device": (["cuda", "cpu"], {"default": "cuda", "tooltip": "Device for BioCLIP"}),
            },
            "optional": optional,
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("species_list", "facts_list", "details_list")
    FUNCTION = "run"
    CATEGORY = "reel-script"

    def run(self, min_confidence, device, **kwargs):
        if not _HAS_SPECIES:
            return ("", "", "BioCLIP not available (comfyui_documentary.species import failed)")

        images = []
        names = []
        notes = []
        for i in range(1, 7):
            img = kwargs.get(f"image_{i}")
            if img is not None:
                # ComfyUI IMAGE is [B,H,W,C] tensor; take first batch
                if isinstance(img, torch.Tensor):
                    img = img[0].cpu().numpy()  # H,W,C
                elif isinstance(img, np.ndarray):
                    if img.ndim == 4:
                        img = img[0]
                else:
                    img = np.array(img)
                images.append(img)
                names.append(kwargs.get(f"name_{i}", "").strip())
                notes.append(kwargs.get(f"note_{i}", "").strip())

        if not images:
            return ("", "", "No images connected")

        # Run BioCLIP
        try:
            results = species_id.identify(images, device)
        except Exception as e:
            return ("", "", f"BioCLIP error: {e}")

        species_lines = []
        facts_lines = []
        details_lines = []
        for idx, (picks, name, note) in enumerate(zip(results, names, notes)):
            # picks: [(common, scientific, prob), (runner_up...)]
            best_common, best_sci, best_prob = picks[0]
            runner_common, runner_sci, runner_prob = picks[1] if len(picks) > 1 else (None, None, 0)

            # Photographer's name wins
            if name:
                common = name
                source = "your name"
                prob = 1.0
            # Note may contain a species name
            elif note:
                hit = species_id.named_in(note)
                if hit:
                    common, src = hit
                    source = "your note"
                    prob = 1.0
                else:
                    common = None
                    source = ""
                    prob = 0
            # BioCLIP if confident
            elif best_common and best_prob >= min_confidence:
                common = best_common
                source = f"BioCLIP {best_prob:.2f}"
                prob = best_prob
            else:
                common = None
                source = f"unsure (BioCLIP {best_prob:.2f})" if best_common else "not an animal"
                prob = best_prob

            species_lines.append(common or "unidentified")
            if common:
                fact = species_id.facts(common)
                facts_lines.append(fact if fact else f"(no facts for {common})")
            else:
                facts_lines.append("")
            details_lines.append(f"Photo {idx+1}: {common or 'unidentified'} ({source})"
                                 + (f"; runner-up: {runner_common} ({runner_prob:.2f})" if runner_common else ""))

        return ("\n".join(species_lines), "\n---\n".join(facts_lines), "\n".join(details_lines))
