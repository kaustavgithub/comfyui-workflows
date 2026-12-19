"""Story reel nodes: your video clips and photos -> an ordered story -> a 9:16 reel.

  Story Reel Media     the photos and clips in input/story_reel/<folder>: the node's
                       button uploads them there (in 32 MB pieces, so 4K clips fit
                       ComfyUI's 100 MB upload limit); type, date, place, shape,
                       and for clips length, fps, sound
  Story Reel Analyze   per clip the scene cuts, shake, blur, motion and sound,
                       the best 2-6 s parts (no shaky or blurred frames, no dead
                       air) and where the subject is; per photo sharpness and
                       exposure; then the vision model describes each photo and
                       each part. Cached on the volume by file content, so a
                       new plan or render never analyses again
  Story Reel Plan      the writer model orders the material into a story (hook,
                       setup, build, peak, ending), picks each clip's part and
                       length, the camera moves, transitions and narration
                       lines; checked (files, segments, length within 10 %),
                       date order if the model fails; plan_override to reorder
                       by hand. Its storyboard feeds Narrate, Music, Thumbnail
                       and Social Post from comfyui-documentary
  Story Reel Render    the 1080x1920 reel: Ken Burns photos, clips cropped to
                       9:16 around the subject (or framed over a blurred copy),
                       cuts on the music's beats, narration with subtitles, the
                       clips' own sound ducked under it, the Look's follow card

Built on comfyui-documentary (doc.py): its LLM client, _free_gpu(), Look,
Ken Burns scene, transitions, captions, follow card, Narrate and Music.
"""
import base64
import copy
import io
import json
import math
import os
import re

import numpy as np
import torch

import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import InputImpl

from . import analyze, render
from . import media as media_io
from . import plan as planner
from .doc import D

MEDIA = "STORY_MEDIA"
STORYBOARD = "DOC_STORYBOARD"
LOOK = "DOC_LOOK"
UPLOAD_DIR = "story_reel"
MIN_FILES, MAX_FILES = 2, 30
AUTO_MOOD = "auto (from the material)"
OUTRO_SECONDS = 4.5  # the follow card with its closing line, about (measured 4-6 s)
NO_FOLDER = "(upload files first)"


def _base():
    return os.path.join(folder_paths.get_input_directory(), UPLOAD_DIR)


def _folders():
    base = _base()
    try:
        names = [d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)) and not d.startswith(".")]
    except OSError:
        names = []
    names.sort(key=lambda d: -os.path.getmtime(os.path.join(base, d)))
    return names


def _listing(folder):
    path = os.path.join(_base(), folder)
    try:
        names = sorted(n for n in os.listdir(path) if not n.startswith(".") and media_io.kind_of(n))
    except OSError:
        return path, []
    return path, names


class StoryReelMedia:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "folder": (_folders() or [NO_FOLDER], {
                "tooltip": f"A folder in input/{UPLOAD_DIR}/. The button below uploads photos and clips into a new "
                           "or this folder; press R (refresh) to see folders added another way"}),
        }}

    RETURN_TYPES = (MEDIA, "STRING")
    RETURN_NAMES = ("media", "summary")
    FUNCTION = "run"
    CATEGORY = "story reel"

    @classmethod
    def VALIDATE_INPUTS(cls, folder):
        path, names = _listing(folder)
        if not os.path.isdir(path):
            return f"No folder input/{UPLOAD_DIR}/{folder}: upload files with the node's button"
        if len(names) < MIN_FILES:
            return f"input/{UPLOAD_DIR}/{folder} has {len(names)} photos/clips; at least {MIN_FILES} are needed"
        return True

    @classmethod
    def IS_CHANGED(cls, folder):
        path, names = _listing(folder)
        return ";".join(f"{n}:{os.path.getsize(os.path.join(path, n))}:{os.path.getmtime(os.path.join(path, n))}"
                        for n in names)

    def run(self, folder):
        path, names = _listing(folder)
        if len(names) > MAX_FILES:
            print(f"[storyreel] {len(names)} files: using the first {MAX_FILES} by name")
            names = names[:MAX_FILES]
        files, skipped = [], []
        for name in names:
            full = os.path.join(path, name)
            try:
                f = media_io.info(full)
            except Exception as e:
                skipped.append(f"{name}: {e}")
                continue
            files.append({**f, "name": name, "path": full, "key": media_io.file_key(full)})
        if len(files) < MIN_FILES:
            raise ValueError(f"Only {len(files)} readable photos/clips in {folder} (need {MIN_FILES}). "
                             + "; ".join(skipped))
        lines = [f"{len(files)} files in input/{UPLOAD_DIR}/{folder}"] + [
            f"- {f['name']}: {f['kind']}, {f['orientation']} {f['width']}x{f['height']}, {f['date'][:16]}"
            + (f" ({f['date_from']})" if f.get("date_from") else "")
            + (f", {f['duration']:.1f} s, {f['fps']:g} fps, {'sound' if f['audio'] else 'no sound'}"
               + (", HDR" if f.get("hdr") else "") if f["kind"] == "clip" else "")
            + (f", GPS {f['gps'][0]}, {f['gps'][1]}" if f.get("gps") else "") for f in files]
        lines += [f"- skipped {s}" for s in skipped]
        return ({"folder": folder, "files": files}, "\n".join(lines))


CAPTION_FIELDS = ("subject", "action", "setting", "shot", "mood")
CAPTION_SCHEMA = {"type": "object", "properties": {
    "subject": {"type": "string"}, "action": {"type": "string"}, "setting": {"type": "string"},
    "shot": {"type": "string", "enum": ["wide", "medium", "close-up", "detail"]},
    "mood": {"type": "string"}, "appeal": {"type": "integer", "minimum": 1, "maximum": 10}},
    "required": ["subject", "action", "setting", "shot", "mood", "appeal"]}
# Captions are cached per model and this version (bump it when the caption prompt or schema changes).
CAPTION_VERSION = 4
GROUND_SIDE = 640


def _b64(img, side):
    img = img.copy()
    img.thumbnail((side, side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


def _caption_prompt(kind, seconds=0.0, frames=1):
    what = ("one photo" if kind == "photo" else
            f"{frames} frames, in order, from a {seconds:.1f}-second part of a video clip")
    return (f"You see {what} from a wildlife and nature photographer's camera roll, to be used in a short story reel. "
            "Describe it plainly and vividly as an observant field naturalist. subject: who or what is in it "
            "(bird/animal type, plumage/markings, or person's appearance—never guess an uncertain species); "
            "action: posture, eye contact, movement, or behavior"
            + (" during the clip (what shifts between frames)" if kind == "clip" else "")
            + "; setting: habitat, light, and atmosphere; shot: wide, medium, close-up or detail; "
            "mood: the emotional feeling in a few words; appeal: 1 to 10, how striking it is as a picture "
            "(light, the moment, composition, sharpness). "
            'Answer only with JSON: {"subject": "...", "action": "...", "setting": "...", "shot": "...", '
            '"mood": "...", "appeal": 5}')


def _ground(model, img, subject, seed):
    """Where the subject is, as (x1, y1, x2, y2) in 0..1, from the vision model's own
    grounding (qwen2.5vl answers a bbox_2d in pixels of the image it got; a 0-100
    guess in a caption was off by a fifth of the frame). None when it can't say."""
    img = img.copy()
    img.thumbnail((GROUND_SIDE, GROUND_SIDE))
    body = {"model": model, "temperature": 0, "seed": seed, "max_tokens": 120,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_b64(img, GROUND_SIDE)}"}},
                {"type": "text", "text": f"Locate the main subject ({subject or 'the main subject'}) in the image. "
                                         'Answer only with JSON: {"bbox_2d": [x1, y1, x2, y2]}'}]}]}
    try:
        reply = D()._llm_request("/v1/chat/completions", body)["choices"][0]["message"].get("content") or ""
    except Exception as e:
        print(f"[storyreel] grounding failed: {e}")
        return None
    m = re.search(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]", reply)
    if not m:
        return None
    x1, y1, x2, y2 = (float(v) for v in m.groups())
    w, h = img.size
    box = [min(max(x1 / w, 0), 1), min(max(y1 / h, 0), 1), min(max(x2 / w, 0), 1), min(max(y2 / h, 0), 1)]
    return [round(v, 3) for v in box] if box[2] > box[0] and box[3] > box[1] else None


class StoryReelAnalyze:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "media": (MEDIA,),
            "vision_model": ("STRING", {"default": "qwen2.5vl:7b",
                                        "tooltip": "Describes each photo and each good part of a clip (llama-swap)"}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
        }}

    RETURN_TYPES = (MEDIA, "STRING")
    RETURN_NAMES = ("media", "report")
    FUNCTION = "run"
    CATEGORY = "story reel"

    def run(self, media, vision_model, seed):
        media_in = media
        cache = analyze.Cache(os.path.join(folder_paths.get_user_directory(), "story_reel_cache"))
        files = copy.deepcopy(media_in["files"])
        hits, vision_calls = 0, 0
        pbar = comfy.utils.ProgressBar(len(files) * 2)
        # 1. Measured signals (CPU, ffmpeg + OpenCV), cached.
        entries = {}
        for f in files:
            comfy.model_management.throw_exception_if_processing_interrupted()
            entry = cache.get(f["key"])
            if entry is None:
                entry = self._signals(f, cache)
                cache.put(f["key"], entry)
            else:
                hits += 1
            entries[f["key"]] = entry
            if pbar:
                pbar.update(1)
        # 2. Captions with the vision model, cached per model.
        cap_key = f"{vision_model}#v{CAPTION_VERSION}"
        todo = [f for f in files if cap_key not in (entries[f["key"]].get("captions") or {})]
        if todo:
            # Keep ComfyUI's own GPU (RTX 3060) clear before analysis; LLMs run on RTX 3090.
            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()
        for f in todo:
            comfy.model_management.throw_exception_if_processing_interrupted()
            entry = entries[f["key"]]
            entry.setdefault("captions", {})[cap_key], n = self._captions(f, entry, vision_model, seed)
            vision_calls += n
            cache.put(f["key"], entry)
            if pbar:
                pbar.update(1)
        if todo:
            D()._free_gpu()
        # 3. Quality: the vision model's appeal with the measured scores.
        photo_sharp = [entries[f["key"]]["photo"]["sharp"] for f in files if f["kind"] == "photo"]
        ref = float(np.median(photo_sharp)) if photo_sharp else 1.0
        for f in files:
            entry = entries[f["key"]]
            caps = entry["captions"][cap_key]
            if f["kind"] == "photo":
                p = entry["photo"]
                sharp = min(p["sharp"] / max(ref, 1e-6), 1.5) / 1.5
                expo = max(0.0, 1 - abs(p["bright"] - 0.45) * 1.6 - p["clipped"] * 2)
                cap = caps[0] if caps else {}
                f["analysis"] = {"caption": {k: cap.get(k, "") for k in CAPTION_FIELDS}, "photo": p,
                                 "quality": round(0.6 * float(cap.get("appeal", 5)) + 4 * (0.7 * sharp + 0.3 * expo), 1)}
            else:
                cands = []
                for c, cap in zip(entry["candidates"], caps):
                    measured = min(max(c["score"], 0), 0.9) / 0.9
                    cands.append({**c, "caption": {k: cap.get(k, "") for k in CAPTION_FIELDS},
                                  "subject_box": cap.get("box"),
                                  "quality": round(0.6 * float(cap.get("appeal", 5)) + 4 * measured
                                                   - (2 if c.get("weak") else 0), 1)})
                f["analysis"] = {"candidates": cands, "good": entry["good"], "fps": analyze.SIGNAL_FPS,
                                 "track": entry["track"], "keyframes": entry.get("keyframes", [])}
        report = [f"{len(files)} files: {hits} from the cache, {len(files) - hits} analysed; "
                  f"{vision_calls} vision calls ({vision_model})"]
        for f in files:
            a = f["analysis"]
            if f["kind"] == "photo":
                c = a["caption"]
                report.append(f"- {f['name']} (photo, quality {a['quality']}): {c['subject']}; {c['action']}; "
                              f"{c['shot']}")
            else:
                report.append(f"- {f['name']} (clip {f['duration']:.1f} s):")
                for c in a["candidates"]:
                    cap = c["caption"]
                    report.append(f"    {c['span'][0]:.1f}-{c['span'][1]:.1f} s quality {c['quality']}"
                                  f" (shake {c.get('shake', 0):.2f}{', weak' if c.get('weak') else ''}"
                                  f"{', sound' if c.get('sound', -90) > -35 else ''}): {cap['subject']}; "
                                  f"{cap['action']}")
        return ({**media_in, "files": files}, "\n".join(report))

    @staticmethod
    def _signals(f, cache):
        print(f"[storyreel] analysing {f['name']}")
        if f["kind"] == "photo":
            return {"photo": analyze.photo_signals(media_io.load_photo(f["path"], 1024))}
        sig = analyze.video_signals(f["path"], f)
        cands = analyze.candidates(sig, f["duration"])
        keyframes = []
        for k, c in enumerate(cands):
            s, e = c["span"]
            path = cache.path(f["key"], f"_{k}.jpg")
            media_io.frame_at(f["path"], (s + e) / 2, 1280, f.get("hdr")).save(path, quality=90)
            keyframes.append(path)
        return {"candidates": cands, "good": analyze.good_mask(sig), "keyframes": keyframes,
                "track": {"cx": sig["cx"], "cy": sig["cy"]},
                "summary": {k: sig[k] for k in ("shake", "motion", "sound", "sharp")}}

    @staticmethod
    def _captions(f, entry, model, seed):
        if f["kind"] == "photo":
            img = media_io.load_photo(f["path"], 1024)
            cap = D()._llm_json(model, _caption_prompt("photo"), CAPTION_SCHEMA, 0.2, seed, images=[_b64(img, 1024)],
                                tries=2, max_tokens=400)
            return [cap], 1
        caps = []
        for c in entry["candidates"]:
            s, e = c["span"]
            times = [s + 0.25, (s + e) / 2, e - 0.25] if e - s > 1.5 else [(s + e) / 2]
            frames = [media_io.frame_at(f["path"], t, GROUND_SIDE, f.get("hdr")) for t in times]
            cap = D()._llm_json(model, _caption_prompt("clip", e - s, len(frames)), CAPTION_SCHEMA, 0.2, seed,
                                images=[_b64(x, 512) for x in frames], tries=2, max_tokens=400)
            cap["box"] = _ground(model, frames[len(frames) // 2], cap.get("subject", ""), seed)
            caps.append(cap)
        return caps, 2 * len(caps)


def _moods():
    d = D()
    return [m for m in d.MOODS if m not in d.SHOT_LISTS and m != "custom" and d.MOODS[m]]


def _notes(text, files):
    """'file: note' lines go to that file (by name, with or without its extension); the rest stays general."""
    general = []
    names = {f["name"].lower(): f for f in files}
    stems = {os.path.splitext(f["name"])[0].lower(): f for f in files}
    for line in text.splitlines():
        m = re.match(r"\s*([^:]{1,120}):\s*(.+)$", line)
        key = m.group(1).strip().lower() if m else ""
        f = names.get(key) or stems.get(key)
        if f is not None:
            f["note"] = (f.get("note", "") + " " + m.group(2).strip()).strip()
        elif line.strip():
            general.append(line.strip())
    return " ".join(general)


def _still(f, item, side=1536):
    """The item's picture as an IMAGE [1,H,W,3]: the photo, or the clip's frame in the middle of its part."""
    if f["kind"] == "photo":
        img = media_io.load_photo(f["path"], side)
    else:
        s, e = item["segment"]
        img = None
        for c, path in zip(f["analysis"].get("candidates", []), f["analysis"].get("keyframes", [])):
            if abs(c["span"][0] - s) < 0.3 and abs(c["span"][1] - e) < 0.3 and os.path.exists(path):
                img = media_io.load_photo(path, side)
        if img is None:
            img = media_io.frame_at(f["path"], (s + e) / 2, side, f.get("hdr"))
    return torch.from_numpy(np.asarray(img, np.float32) / 255)[None]


class StoryReelPlan:
    @classmethod
    def INPUT_TYPES(cls):
        try:
            moods = _moods()
        except RuntimeError:
            moods = []
        return {"required": {
            "media": (MEDIA, {"tooltip": "From Story Reel Analyze"}),
            "writer_model": ("STRING", {"default": "qwen3.8:27b",
                                        "tooltip": "Orders the story and writes the lines. qwen3.8:27b (27B thinking on RTX 3090) "
                                                   "plans & writes the best human stories; mistral-nemo:12b is faster on GPU 1"}),
            "mood": ([AUTO_MOOD] + moods, {"default": AUTO_MOOD,
                                           "tooltip": "The tone of the lines, the voice, the music and the look"}),
            "target_seconds": ("FLOAT", {"default": 75.0, "min": 15.0, "max": 120.0, "step": 5.0,
                                         "tooltip": "The reel's length, follow card included (kept within 10 %)"}),
            "narration": ("BOOLEAN", {"default": True, "label_on": "write lines", "label_off": "no lines",
                                      "tooltip": "Lines for the narrator. Off: also set Render's narration off"}),
            "language": ("STRING", {"default": "English"}),
            "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.5, "step": 0.05}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
            "brief": ("STRING", {"multiline": True, "default": "",
                                 "placeholder": "Optional: what this is about (a trip, a birthday, who is in it); "
                                                "treated as true"}),
            "notes": ("STRING", {"multiline": True, "default": "",
                                 "placeholder": "Optional, one per line: 'IMG_0412.mov: Mia's first jump into the "
                                                "lake'. Other lines are general notes; all treated as true"}),
            "open_with": ("STRING", {"default": "", "placeholder": "Optional: the file to open with"}),
            "must_include": ("STRING", {"default": "", "placeholder": "Optional: files that must be in it, "
                                                                     "comma-separated"}),
            "plan_override": ("STRING", {"multiline": True, "default": "",
                                         "placeholder": "Optional: a plan (the 'plan' output's JSON, edited: "
                                                        "reorder, drop or change items). Skips the writer"}),
        }, "optional": {
            "narration_style": (planner.NARRATION_STYLES, {
                "default": planner.NARRATION_STYLES[0],
                "tooltip": "wildlife & nature: observational storytelling with natural pauses & per-beat vocal emphasis; "
                           "quiet day: the classic reflective day-story",
            }),
        }}

    RETURN_TYPES = (STORYBOARD, "STRING", "STRING")
    RETURN_NAMES = ("storyboard", "plan", "report")
    FUNCTION = "run"
    CATEGORY = "story reel"

    def run(self, media, writer_model, mood, target_seconds, narration, language, temperature, seed, brief, notes,
            open_with, must_include, plan_override, narration_style=planner.NARRATION_STYLES[0]):
        d = D()
        files = copy.deepcopy(media["files"])
        if not all("analysis" in f for f in files):
            raise ValueError("Connect the media from Story Reel Analyze, not straight from Story Reel Media")
        general = _notes(notes, files)
        by_name = {f["name"]: f for f in files}
        must = [m.strip() for m in must_include.split(",") if m.strip()]
        must = [next((n for n in by_name if n.lower() == m.lower() or os.path.splitext(n)[0].lower() == m.lower()), m)
                for m in must]
        opener = next((n for n in by_name if open_with.strip() and (
            n.lower() == open_with.strip().lower() or os.path.splitext(n)[0].lower() == open_with.strip().lower())), "")
        transitions = ["cut"] + list(d.TRANSITIONS)
        moods = _moods()
        auto = mood == AUTO_MOOD
        style = None if auto else d.MOODS.get(mood, "")
        problems, source = [], "writer"
        raw = None
        if plan_override.strip():
            try:
                raw = json.loads(plan_override)
            except json.JSONDecodeError as e:
                raise ValueError(f"plan_override is not valid JSON: {e}")
            source = "plan_override"
        else:
            # Structural clip/segment/duration knapsack scheduling causes -think models to
            # loop on arithmetic, while Pass 2 (_write_story) uses writer_model directly
            # to author all spoken narration, title, and hook.
            writer = writer_model.strip()
            plan_model = f"{writer[:-6]}-fast" if writer.lower().endswith("-think") else writer
            text = planner.prompt(files, target_seconds, style, brief, opener, must, general, language, narration,
                                  moods if auto else None)
            print(f"[storyreel] plan prompt ({plan_model}; narration writer {writer}): {len(text)} characters for {len(files)} files")
            try:
                raw = d._llm_json(plan_model, text, planner.schema(files, transitions, moods if auto else None),
                                  temperature, seed, tries=2, max_tokens=6000)
            except RuntimeError as e:
                print(f"[storyreel] the writer failed ({str(e)[:300]}): date order")
                raw = None
        plan = None
        if raw is not None:
            try:
                plan, problems = planner.validate(raw, files, target_seconds, OUTRO_SECONDS, transitions, opener,
                                                  must, narration)
            except (ValueError, KeyError, TypeError) as e:
                if source == "plan_override":
                    raise ValueError(f"plan_override: {e}")
                print(f"[storyreel] the writer's plan is unusable ({e}): date order")
        if plan is None:
            source = "date order (the writer failed)"
            plan = planner.fallback(files, target_seconds, OUTRO_SECONDS, transitions, media.get("folder", ""))
        if auto:
            mood = plan.get("mood") if plan.get("mood") in moods else d.DEFAULT_MOOD
        plan["mood"] = mood
        story_style = d.MOODS.get(mood, "")
        expressive = narration_style != planner.NARRATION_STYLES[1]
        if source == "writer" and narration and not plan.get("fallback"):
            self._write_story(plan, files, writer_model.strip(), brief, general, language, story_style,
                              temperature, seed, problems, narration_style=narration_style)
        if source == "writer" and narration:
            self._shorten(plan, writer_model.strip(), language, temperature, seed, problems,
                          by_name=by_name, strict_sync=expressive, brief=brief)
        if narration:
            planner.trim_lines(
                plan,
                slack=1.25 if expressive else 1.5,
                by_name=by_name,
                strict_sync=expressive,
                wps=planner.EXPRESSIVE_WPS if expressive else planner.WORDS_PER_SECOND,
            )
        if not plan.get("outro"):
            plan["outro"] = d.DEFAULT_OUTRO
        if language.strip().lower() == "english" and "follow" not in plan["outro"].lower():
            outro = plan["outro"].strip()
            plan["outro"] = (f"{outro}{'' if outro[-1:] in '.!?…' else '.'} Follow for more." if outro
                             else "Follow for more.")
        if not plan.get("title"):
            plan["title"] = media.get("folder", "")
        used = {i["file"] for i in plan["items"]}
        images = [_still(by_name[i["file"]], i) for i in plan["items"]]
        line_items = [k for k, i in enumerate(plan["items"]) if i["line"]]
        texts = [plan["items"][k]["line"] for k in line_items]
        length = planner.total(plan) + OUTRO_SECONDS
        # Music's length comes from a storyboard's narration (Documentary Music): a silent
        # stand-in as long as the reel, replaced by Narrate's real one.
        rate = d.KOKORO_RATE
        stand_in = np.zeros(int(max(length + 1.0 - 7.2, 1.0) * rate), np.float32)
        subjects = [str((by_name[i["file"]]["analysis"].get("caption") or {}).get("subject", "")) for i in
                    plan["items"] if i["kind"] == "photo"]
        storyboard = {
            "images": images, "texts": texts, "title": plan["title"], "hook": plan.get("hook") or plan["title"],
            "outro": plan["outro"], "mood": mood, "custom_style": "", "brief": brief.strip(),
            "subjects": [s for s in subjects if s], "language": language, "target": d.REEL,
            "max_seconds": float(target_seconds) * 1.1, "no_speedup": expressive,
            "beat_tones": planner.beat_tones_for_plan(plan) if expressive else None,
            "details": [""] * len(images),
            "motions": [i["camera_move"] for i in plan["items"]], "cover": 1, "prompts": d.DEFAULT_PROMPTS,
            "seed": seed, "audio": [stand_in], "sample_rate": rate, "outro_audio": None,
            "story_reel": {"plan": plan, "files": {n: by_name[n] for n in used}, "line_items": line_items,
                           "target": float(target_seconds), "strict_sync": expressive},
        }
        shown = {k: plan[k] for k in ("title", "hook", "mood", "outro")}
        shown["items"] = [{k: i[k] for k in ("file", "segment", "seconds", "role", "camera_move", "transition", "line")}
                          for i in plan["items"]]
        shown["dropped"] = plan.get("dropped", [])
        report = [f"Plan from the {source}: {len(plan['items'])} items, {planner.total(plan):.1f} s + follow card "
                  f"(target {target_seconds:.0f} s), mood {mood}", f"Title: {plan['title']} | hook: {plan.get('hook', '')}"]
        t = 0.0
        for k, i in enumerate(plan["items"], 1):
            seg = f" {i['segment'][0]:.1f}-{i['segment'][1]:.1f}" if i["segment"] else ""
            report.append(f"{k:2d}. {t:5.1f} s  {i['role']:<7} {i['file']}{seg} ({i['seconds']:.1f} s, "
                          f"{i['camera_move'] if i['kind'] == 'photo' else 'clip'}, then {i['transition']})"
                          + (f"\n      “{i['line']}”" if i["line"] else ""))
            t += i["seconds"]
        for x in plan.get("dropped", []):
            report.append(f"dropped {x.get('file')}: {x.get('why')}")
        report += [f"fixed: {p}" for p in problems]
        return (storyboard, json.dumps(shown, ensure_ascii=False, indent=1), "\n".join(report))


    @staticmethod
    def _write_story(plan, files, writer, brief, notes, language, style, temperature, seed, problems,
                     narration_style=planner.NARRATION_STYLES[0]):
        """Dedicated storytelling pass once clips/timings are fixed: writes a
        cohesive, expressive story across spaced spoken slots."""
        wildlife = narration_style != planner.NARRATION_STYLES[1]
        spoken = planner.spoken_slots(plan["items"], files=files, wildlife=wildlife)
        prompt = planner.story_prompt(plan, files, brief, notes, language, style, narration_style=narration_style)
        try:
            reply = D()._llm_json(writer, prompt, planner.story_schema(len(spoken)), temperature, seed + 33,
                                  tries=2, max_tokens=5000)
        except RuntimeError as e:
            print(f"[storyreel] story pass failed ({e}): keeping plan lines")
            return
        lines = reply.get("lines") or []
        if len(lines) != len(spoken):
            return
        for it in plan["items"]:
            it["line"] = ""
        for k, line in zip(spoken, lines):
            plan["items"][k]["line"] = str(line or "").replace("*", "").strip()
        if str(reply.get("title") or "").strip():
            plan["title"] = str(reply["title"]).strip().strip('"')
        if str(reply.get("hook") or "").strip():
            plan["hook"] = str(reply["hook"]).strip().strip('"')

    @staticmethod
    def _shorten(plan, writer, language, temperature, seed, problems, by_name=None, strict_sync=False, brief=""):
        """One request to shorten every line too long to speak over its item (cutting
        them off mid-sentence reads badly)."""
        wps = planner.EXPRESSIVE_WPS if strict_sync else planner.WORDS_PER_SECOND
        todo = planner.long_lines(plan, slack=1.15 if strict_sync else 1.3, by_name=by_name,
                                  strict_sync=strict_sync, wps=wps)
        if not todo:
            return
        ask = [{"line": plan["items"][k]["line"],
                "max_words": max(3, int(max(planner._window_seconds(plan["items"], k, by_name, strict_sync)
                                            - (0.65 if strict_sync else 0.0), 1.2) * wps))}
               for k in todo]
        brief_clean = (brief or "").strip()
        prompt = (f"These narration lines for a short reel, in {language}, are too long for their shots. Rewrite each "
                  "one slightly shorter without changing its natural tone. "
                  + (f"Preserve the key story facts, places, and payoff from the creator's brief ({brief_clean}) while trimming filler words. "
                     if brief_clean else "Drop extra details rather than compressing grammar: ")
                  + "Write ONE complete, natural spoken sentence with every 'I', 'the', 'a', 'my', and verb intact, keeping any "
                  "pause ('...' or '—') and the human first-person voice: "
                  f"{json.dumps(ask, ensure_ascii=False)}. "
                  "Think briefly once cleanly without counting words in your thoughts, "
                  'then answer only with JSON: {"lines": ["...", ...]} (the same number, in order).')
        schema = {"type": "object", "properties": {"lines": {"type": "array", "items": {"type": "string"},
                                                             "minItems": len(todo), "maxItems": len(todo)}},
                  "required": ["lines"]}
        try:
            reply = D()._llm_json(writer, prompt, schema, temperature, seed + 77, tries=2, max_tokens=4000)
        except RuntimeError as e:
            print(f"[storyreel] shortening the lines failed ({e}): trimmed instead")
            return
        for k, new in zip(todo, reply.get("lines") or []):
            new = str(new).replace("*", "").strip()
            if new and len(new.split()) < len(plan["items"][k]["line"].split()):
                plan["items"][k]["line"] = new
        problems.append(f"shortened {len(todo)} line(s) to fit their shots")


class StoryReelRender:
    @classmethod
    def INPUT_TYPES(cls):
        try:
            transitions = list(D().TRANSITIONS)
        except RuntimeError:
            transitions = []
        return {
            "required": {
                "storyboard": (STORYBOARD, {"tooltip": "From Story Reel Plan"}),
                "narration": ("BOOLEAN", {"default": True, "label_on": "on", "label_off": "off",
                                          "tooltip": "Off: music and the clips' own sound only (Narrate doesn't run)"}),
                "music": (["generated", "my track", "none"], {
                    "default": "generated", "tooltip": "generated: Documentary Music (only runs when chosen); my "
                                                       "track: the Load Audio on my_track; none: the clips' sound only"}),
                "fps": ("INT", {"default": 30, "min": 24, "max": 60}),
                "transitions": (["from plan", "cuts only", "mix"] + transitions, {"default": "from plan"}),
                "landscape_clips": (["auto", "crop", "fit"], {
                    "default": "auto", "tooltip": "A landscape clip in the 9:16 frame: crop around the subject, "
                                                  "or fit it (a square over a blurred copy); auto: crop when the "
                                                  "subject stays inside the crop"}),
                "beat_snap": ("BOOLEAN", {"default": True, "tooltip": f"Cuts on the music's beats (within {render.SNAP} s)"}),
                "music_volume": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 2.0, "step": 0.05}),
                "clip_volume": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 2.0, "step": 0.05,
                                          "tooltip": "The clips' own sound"}),
                "duck": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05,
                                   "tooltip": "Music and clip sound while the narrator speaks, as a share"}),
                "subtitles": ("BOOLEAN", {"default": True}),
                "subtitle_size": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.05}),
                "title_card": ("BOOLEAN", {"default": True, "tooltip": "The plan's hook text over the first shot"}),
                "follow_text": ("STRING", {"default": "Follow for more stories like this"}),
                "handle": ("STRING", {"default": "", "placeholder": "Optional: your @handle, on the follow card"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
            },
            "optional": {
                "narrated": (STORYBOARD, {"lazy": True, "tooltip": "From Narrate Storyboard (fed by the Plan)"}),
                "generated_music": ("AUDIO", {"lazy": True, "tooltip": "From Documentary Music's 'music'"}),
                "my_track": ("AUDIO", {"lazy": True, "tooltip": "From Load Audio: your own music"}),
                "look": (LOOK, {"tooltip": "From Documentary Look: fonts, accent, subtitles, grade, finish, follow card"}),
            },
        }

    RETURN_TYPES = ("VIDEO", "STRING")
    RETURN_NAMES = ("video", "timeline")
    FUNCTION = "run"
    CATEGORY = "story reel"

    def check_lazy_status(self, narration=True, music="generated", narrated=None, generated_music=None, my_track=None,
                          **kwargs):
        need = []
        if narration and narrated is None:
            need.append("narrated")
        if music == "generated" and generated_music is None:
            need.append("generated_music")
        if music == "my track" and my_track is None:
            need.append("my_track")
        return need

    def run(self, storyboard, narration, music, fps, transitions, landscape_clips, beat_snap, music_volume, clip_volume,
            duck, subtitles, subtitle_size, title_card, follow_text, handle, seed, narrated=None, generated_music=None,
            my_track=None, look=None):
        d = D()
        sr = storyboard.get("story_reel")
        if not sr:
            raise ValueError("Connect the storyboard from Story Reel Plan")
        plan = copy.deepcopy(sr["plan"])
        items, files = plan["items"], sr["files"]
        problems = []
        d._free_gpu()
        device = comfy.model_management.get_torch_device()
        style = d._style(look, storyboard) if look else d.CLASSIC_STYLE
        if style.get("finish") == "film grain" and (look or {}).get("finish") != "film grain":
            # New grain on every frame looks like sensor noise on video: only when chosen in Look.
            style = {**style, "finish": "vignette"}
            print("[storyreel] look: film grain only when chosen; vignette instead")
        W, H = render.SIZE
        rng = render.rng_for(seed)

        # Narration: Narrate's clips back on their items.
        rate = d.KOKORO_RATE
        line_clips, line_timings = [None] * len(items), [None] * len(items)
        closing, closing_timings, closing_text = None, [], ""
        if narration and narrated is not None and narrated.get("story_reel") and narrated.get("audio"):
            rate = narrated["sample_rate"]
            for k, idx in enumerate(sr["line_items"]):
                if k < len(narrated["audio"]):
                    line_clips[idx] = narrated["audio"][k]
                    line_timings[idx] = (narrated.get("timings") or [None] * len(narrated["audio"]))[k]
            closing = narrated.get("outro_audio")
            closing_timings, closing_text = narrated.get("outro_timings") or [], narrated.get("outro_text", "")
            strict_sync = bool(sr.get("strict_sync"))
            render.fit_to_lines(
                items, line_clips, files, rate, problems,
                strict_sync=strict_sync,
                same_subject_fn=(lambda a, b: planner.same_subject(a, b, files)) if strict_sync else None,
            )
        elif narration and narrated is None:
            problems.append("narration on, but no Narrate connected: none")

        # Music: generated, your track or none, and its beats.
        track = {"generated": generated_music, "my track": my_track}.get(music)
        music_wave, music_rate = None, render.OUT_RATE
        if track is not None and music_volume > 0:
            music_wave = track["waveform"][0].float().cpu().numpy()
            music_rate = int(track["sample_rate"])
        outro_s = max(3.0, len(closing) / rate + 1.1) if closing is not None else 3.0
        if music_wave is not None and beat_snap:
            est = sum(i["seconds"] for i in items) + outro_s + 1.0
            fitted = d._fit_music(music_wave[:2], int(est * music_rate), music_rate)
            moved = render.snap_to_beats(items, files, render.beats(fitted, music_rate), fps, problems)
            print(f"[storyreel] {moved} cuts moved onto the beat")

        # Lines in time, and the last shot long enough for the last line.
        starts, speech_end = render.place_lines(items, line_clips, rate)
        items_end = sum(i["seconds"] for i in items)
        if speech_end + 0.3 > items_end:
            extra = speech_end + 0.3 - items_end
            last = items[-1]
            last["seconds"] = round(last["seconds"] + extra, 3)
            if last["kind"] == "clip":
                s, e = last["segment"]
                last["segment"] = [s, round(min(e + extra, files[last["file"]].get("duration", e)), 3)]
            items_end += extra

        # Frames: each item from its cumulative start, so rounding never drifts.
        cum = np.cumsum([0.0] + [i["seconds"] for i in items])
        bounds = [round(t * fps) for t in cum]
        outro_frames = math.ceil(outro_s * fps)
        bounds.append(bounds[-1] + outro_frames)
        frames = [b - a for a, b in zip(bounds, bounds[1:])]
        half = round(render.FADE * fps / 2)
        kinds = []
        mix_last = None
        for b in range(1, len(frames)):
            if b == len(frames) - 1:
                kind = "dissolve"
            elif transitions == "from plan":
                kind = items[b - 1]["transition"]
            elif transitions == "cuts only":
                kind = "cut"
            elif transitions == "mix":
                kind = rng.choice([k for k in d.MIX if k != mix_last])
                mix_last = kind
            else:
                kind = transitions
            h = 0 if kind == "cut" else min(half, frames[b - 1] // 3, frames[b] // 3)
            kinds.append((kind, h))
        h_in = [0] + [h for _, h in kinds]
        h_out = [h for _, h in kinds] + [0]

        scenes = []
        for k, it in enumerate(items):
            f = files[it["file"]]
            if it["kind"] == "photo":
                scenes.append(render.PhotoScene(f["path"], k, it["camera_move"], rng, device, style))
            else:
                mode = render.crop_mode(f, it, landscape_clips)
                it["mode"] = mode
                track = render.anchored_track(f, it, mode)
                it["caption_high"] = render.caption_high(f, it, mode)
                scenes.append(render.ClipScene(f["path"], f, it["segment"], frames[k], fps, h_in[k], h_out[k],
                                               track, mode, device, style["grade"]))
        last = items[-1]
        still = _still(files[last["file"]], last, 1600)
        still = d.look_mod.grade(still, style["grade"])
        card = d._MinimalOutro if style["follow_card"] == "minimal" else d._OutroScene
        outro = card(still, plan.get("title", ""), follow_text.strip(), handle.strip(), W, H, outro_frames / fps,
                     device, style)
        scenes.append(outro)

        # Sound.
        n = round(bounds[-1] / fps * render.OUT_RATE)
        voice = np.zeros(round(bounds[-1] / fps * rate) + rate, np.float32)
        spoken, speech_spans = [], []
        for it, clip, t0, timing in zip(items, line_clips, starts, line_timings):
            if clip is None:
                continue
            a = int(t0 * rate)
            voice[a:a + len(clip)] = clip[:max(len(voice) - a, 0)]
            speech_spans.append((t0, t0 + len(clip) / rate))
            for part, s0, s1 in (timing or [(it["line"], 0, len(clip))]):
                spoken.append((part, t0 + s0 / rate, t0 + s1 / rate))
        if closing is not None:
            t0 = bounds[-2] / fps + 0.4
            a = int(t0 * rate)
            voice[a:a + len(closing)] = closing[:max(len(voice) - a, 0)]
            speech_spans.append((t0, t0 + len(closing) / rate))
            for part, s0, s1 in (closing_timings or [(closing_text, 0, len(closing))]):
                spoken.append((part, t0 + s0 / rate, t0 + s1 / rate))
        clip_sound = np.zeros((2, n), np.float32)
        loud = []
        if clip_volume > 0:
            for k, it in enumerate(items):
                f = files[it["file"]]
                if it["kind"] != "clip" or not f.get("audio"):
                    continue
                s, e = it["segment"]
                seconds = frames[k] / fps
                snd = media_io.audio(f["path"], s, seconds, render.OUT_RATE, 2)
                fade = min(int(0.03 * render.OUT_RATE), snd.shape[1] // 2)
                if fade:
                    ramp = np.linspace(0, 1, fade, dtype=np.float32)
                    snd[:, :fade] *= ramp
                    snd[:, -fade:] *= ramp[::-1]
                a = int(bounds[k] / fps * render.OUT_RATE)
                b = min(a + snd.shape[1], n)
                clip_sound[:, a:b] += snd[:, :b - a]
                # Loud parts (a voice, a cheer): the music steps back.
                step = render.OUT_RATE // 10
                for j in range(0, snd.shape[1] - step, step):
                    if float(np.sqrt(np.mean(snd[:, j:j + step] ** 2))) > 0.03:
                        loud.append(((a + j) / render.OUT_RATE, (a + j + step) / render.OUT_RATE))
        sound = render.mix(n, voice if speech_spans else None, rate, speech_spans, clip_sound, loud, music_wave,
                           music_rate, music_volume if music != "none" else 0.0, clip_volume, duck,
                           bool(speech_spans))

        captions = d._Captions(spoken, style, True, W, H, subtitle_size, device,
                               skip=follow_text.strip()) if subtitles and spoken else None
        finish = d._Finish(style["finish"], W, H, device)
        fx = d._Transitions(W, H, device)
        title_layer = None
        if title_card and (plan.get("hook") or plan.get("title")):
            unit = min(W, H)
            font, lines = d._fit(plan.get("hook") or plan["title"], style["title_font"], unit * 0.1, W * 0.84, 3)
            title_layer = d._text_layer(lines, font, device, stroke=max(2, round(unit * 0.004)),
                                        shadow=max(3, round(unit * 0.006)))
        # Subtitles at the bottom, above Instagram's caption; at the top over a shot whose subject is low.
        cue_x, cue_low, cue_high = W * 0.46, H * 0.8, H * 0.24
        high = [bool(it.get("caption_high")) for it in items] + [False]

        def scene_frame(j, g):
            scene = scenes[j]
            if isinstance(scene, render.ClipScene):
                return scene.frame(g - bounds[j])
            first, span = bounds[j] - h_in[j], frames[j] + h_in[j] + h_out[j]
            return scene.frame(min(max((g - first) / max(span - 1, 1), 0), 1), (g - bounds[j]) / fps)

        def frames_iter():
            j = 0
            with torch.no_grad():
                for g in range(bounds[-1]):
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    while g >= bounds[j + 1]:
                        j += 1
                        if j >= 2:
                            scenes[j - 2].release()
                    if j > 0 and g < bounds[j] + h_in[j]:
                        kind, h = kinds[j - 1]
                        frame = fx(kind, scene_frame(j - 1, g), scene_frame(j, g), (g - bounds[j] + h + 0.5) / (2 * h))
                    elif j < len(scenes) - 1 and g >= bounds[j + 1] - h_out[j]:
                        kind, h = kinds[j]
                        frame = fx(kind, scene_frame(j, g), scene_frame(j + 1, g),
                                   (g - bounds[j + 1] + h + 0.5) / (2 * h))
                    else:
                        frame = scene_frame(j, g)
                    frame = finish(frame.clamp(0, 1)).contiguous()
                    t = g / fps
                    if title_layer is not None and t < 3.0:
                        a = min(max((t - 0.15) / 0.3, 0), 1) * min(max((2.8 - t) / 0.4, 0), 1)
                        d._paste(frame, title_layer, W / 2, H * 0.3, a)
                    cue_y = cue_high if high[j] and not (title_layer is not None and t < 3.0) else cue_low
                    for layer, opacity in (captions.layers(t) if captions else ()):
                        d._paste(frame, layer, cue_x, cue_y - layer.shape[1] / 2, opacity)
                    yield (frame[0].permute(1, 2, 0) * 255).round().to(torch.uint8).cpu().numpy().tobytes()
            for scene in scenes:
                scene.release()

        try:
            path = render.encode(frames_iter(), W, H, fps, sound, render.OUT_RATE)
        finally:
            for scene in scenes:
                scene.release()
        total = bounds[-1] / fps
        target = sr.get("target", 0)
        lines = [f"Reel {total:.1f} s (target {target:.0f} s, {100 * (total - target) / max(target, 1):+.0f} %), "
                 f"{len(items)} items + follow card {outro_s:.1f} s; narration "
                 f"{'on' if speech_spans else 'off'}, music {music if music_wave is not None else 'none'}"]
        for k, it in enumerate(items):
            what = (f"{it['segment'][0]:.2f}-{it['segment'][1]:.2f} s, {it.get('mode')}" if it["kind"] == "clip"
                    else it["camera_move"])
            lines.append(f"{bounds[k] / fps:6.2f} s  {it['file']} ({what}) -> {kinds[k][0]}")
        lines += [f"note: {p}" for p in problems]
        print("[storyreel] " + "\n[storyreel] ".join(lines))
        return (InputImpl.VideoFromFile(path), "\n".join(lines))


# Uploads in pieces: ComfyUI's own /upload/image takes at most 100 MB a request
# (--max-upload-size), less than a phone's 4K clip.
def _safe(text, what):
    text = re.sub(r"[^\w .()+-]", "_", os.path.basename(str(text or "").strip())).strip(" .")
    if not text:
        raise ValueError(f"no {what}")
    return text[:120]


try:
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.post("/storyreel/upload")
    async def _upload(request):
        q = request.rel_url.query
        try:
            folder, name = _safe(q.get("folder"), "folder"), _safe(q.get("name"), "file name")
            offset, size = int(q.get("offset", 0)), int(q.get("total", 0))
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)
        if not media_io.kind_of(name):
            return web.json_response({"error": f"{name}: not a photo or video file"}, status=400)
        base = os.path.join(_base(), folder)
        os.makedirs(base, exist_ok=True)
        part = os.path.join(base, f".{name}.part")
        data = await request.read()
        if offset == 0 or not os.path.exists(part):
            if offset != 0:
                return web.json_response({"error": "upload restarted: send from the start"}, status=409)
            open(part, "wb").close()
        with open(part, "r+b") as f:
            f.seek(offset)
            f.write(data)
        if offset + len(data) < size:
            return web.json_response({"done": False, "received": offset + len(data)})
        final, stem, ext, k = os.path.join(base, name), *os.path.splitext(name), 1
        while os.path.exists(final):
            if os.path.getsize(final) == os.path.getsize(part) and media_io.file_key(final) == media_io.file_key(part):
                os.remove(part)  # the same file again
                return web.json_response({"done": True, "name": os.path.basename(final), "folder": folder})
            final = os.path.join(base, f"{stem} ({k}){ext}")
            k += 1
        os.replace(part, final)
        return web.json_response({"done": True, "name": os.path.basename(final), "folder": folder})

    @PromptServer.instance.routes.get("/storyreel/folders")
    async def _list_folders(request):
        return web.json_response({"folders": _folders()})
except (ImportError, AttributeError):
    pass  # not running inside ComfyUI's server

WEB_DIRECTORY = "./web"

NODE_CLASS_MAPPINGS = {
    "StoryReelMedia": StoryReelMedia,
    "StoryReelAnalyze": StoryReelAnalyze,
    "StoryReelPlan": StoryReelPlan,
    "StoryReelRender": StoryReelRender,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "StoryReelMedia": "Story Reel Media (upload)",
    "StoryReelAnalyze": "Story Reel Analyze",
    "StoryReelPlan": "Story Reel Plan",
    "StoryReelRender": "Story Reel Render",
}
