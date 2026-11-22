"""The story: which files, in what order, which part of each clip, how long.

prompt() is what the writer model sees (compact: 30 files must fit mistral-
nemo's 12k context); validate() turns its answer (or a hand-edited
plan_override) into a plan the renderer can trust: known files, segments
inside the clips, the length within 10 % of the target. fallback() is date
order when the model fails twice. No ComfyUI imports (test_storyreel.py).
"""
import json
import re

ROLES = ["hook", "setup", "build", "peak", "ending"]
CAMERA = ["zoom in", "zoom out", "pan right", "pan left", "none"]
WORDS_PER_SECOND = 2.6  # narration budget per second of a shot (Chatterbox speaks ~2.8-3.3)
PHOTO_SECONDS = (1.5, 5.0)
CLIP_SECONDS = (1.2, 8.0)
TOLERANCE = 0.10


def _round(x):
    return round(float(x), 2)


# How the narration sounds (2026-11-22, the user: "make it a story, not describing the scene; a warm,
# human style with emotions"). The mood only colours it.
STORY_VOICE = (
    "The lines are ONE story told by the person who filmed it, in the first person ('I', 'we'), warm, "
    "conversational and human, like telling a friend about a day that mattered: feelings, small surprises, what "
    "it was like to be there, why it stayed with them. Each line picks up where the last one ended (so, then, "
    "and that's when, by the time...), so the lines together read as one story with a beginning, a turn and an "
    "ending; the last line lands the feeling. The viewer already sees the pictures: never describe what is on "
    "screen ('a bird perches on a wire', 'the drone flies over', 'here we see'); say what the pictures can't "
    "show: what happened just before, what it felt like, what it meant. Plain spoken words, short sentences, "
    "real emotion (wonder, joy, nerves, quiet, a laugh), no poetic cliches or stock phrases. "
)


def describe(files):
    """The model's view of the material: one compact entry per file."""
    out = []
    for f in files:
        a = f.get("analysis") or {}
        cap = a.get("caption") or {}
        e = {"file": f["name"], "type": f["kind"], "date": (f.get("date") or "")[:16].replace("T", " "),
             "shape": f.get("orientation")}
        if f.get("gps"):
            e["gps"] = f["gps"]
        if f["kind"] == "photo":
            e.update({k: v for k, v in cap.items() if v not in ("", None)})
            e["quality"] = a.get("quality")
        else:
            e["length_s"] = _round(f.get("duration", 0))
            e["sound"] = bool(f.get("audio"))
            e["parts"] = []
            for c in a.get("candidates", []):
                part = {"segment": c["span"], "quality": c.get("quality")}
                part.update({k: v for k, v in (c.get("caption") or {}).items() if v not in ("", None)})
                if c.get("sound", -90) > -35:
                    part["audible"] = True
                if c.get("weak"):
                    part["weak"] = True
                e["parts"].append(part)
        if f.get("note"):
            e["note"] = f["note"]
        out.append(e)
    return out


def prompt(files, target, style, brief, open_with="", must_include=(), notes="", language="English",
           narration=True, moods=None):
    seen = describe(files)
    words = int(target * WORDS_PER_SECOND * 0.7)
    text = (
        f"You are the editor of a {target:.0f}-second vertical story reel (9:16) made from a person's own "
        f"video clips and photos. Put them in the order that tells the best story. "
        f"The material, as an observer saw it (dates are when each was taken): "
        f"{json.dumps(seen, ensure_ascii=False, separators=(',', ':'))}. "
        + (f"Background from the person (treat as true): {brief.strip()} " if brief.strip() else "")
        + (f"Notes from the person about the files (treat as true): {notes.strip()} " if notes.strip() else "")
        + "How to build the story: "
        "1. The hook: open on the strongest, most striking moving shot or picture, so the first 1.5 seconds "
        "make people stop scrolling. "
        "2. Then setup (where we are, who is there), build (things happen, momentum), the peak (the best "
        "moment, the most emotional or exciting) and a quiet ending or payoff that closes the story. "
        "3. Mix clips and photos: never more than two photos in a row when clips are left. "
        "4. When the story does not decide the order, keep the dates' order. "
        "5. Leave out weak, blurred or near-duplicate material (two parts that show the same thing) and say "
        "why in 'dropped'. Prefer parts without 'weak'. "
        "6. A clip is used through one of its 'parts': give that part's segment [start, end] in seconds, or "
        "a shorter piece inside it (at least 1.5 s). You may use two different parts of one clip. A photo "
        "has segment [0, 0] and stays 2 to 4 seconds. "
        f"7. The 'seconds' of all items together must be about {target:.0f}. "
        "8. camera_move is for photos (the slow pan or zoom over the still); a clip gets 'none'. "
        "transition is how this item goes into the next: 'cut' between clips that belong together, a soft "
        "one (dissolve, push, whip pan, light leak...) into or out of a photo and for a change of place or time. "
        + (f"9. line: what the narrator says over this item, in {language}. " + STORY_VOICE
           + f"At most about {WORDS_PER_SECOND:.1f} words per second of the item; leave a line empty ('') where "
           "the clip's own sound or the moment should breathe (one or two in the reel). Never invent names, places "
           f"or numbers the material doesn't give. About {words} words in all. " if narration else
           "9. line: always ''. ")
        + "The title: 2 to 6 words. The hook text: 3 to 5 words shown over the first shot. The outro: one "
        "short line, at most 8 words, that asks the viewer to follow, in the story's tone. "
    )
    if open_with:
        text += f"The person wants the reel to open with {json.dumps(open_with)}. "
    if must_include:
        text += f"These files must be in the reel: {json.dumps(list(must_include))}. "
    if style:
        text += f"The mood, as a colour on that personal voice (still the same person telling it): {style} "
    if moods:
        text += (f"Also choose the mood that fits best (it sets the music and the look), one of: "
                 f"{json.dumps(moods)}. ")
    text += ('Answer only with JSON: {"title": "...", "hook": "...", ' + ('"mood": "...", ' if moods else "")
             + '"items": [{"file": "...", "segment": [start, end], "seconds": 3.0, "role": "hook", '
             '"camera_move": "none", "transition": "cut", "line": "..."}], "dropped": [{"file": "...", '
             '"why": "..."}], "outro": "..."}')
    return text


def schema(files, transitions, moods=None):
    names = [f["name"] for f in files]
    item = {"type": "object", "properties": {
        "file": {"type": "string", "enum": names},
        "segment": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
        "seconds": {"type": "number"},
        "role": {"type": "string", "enum": ROLES},
        "camera_move": {"type": "string", "enum": CAMERA},
        "transition": {"type": "string", "enum": transitions},
        "line": {"type": "string"}},
        "required": ["file", "segment", "seconds", "role", "camera_move", "transition", "line"]}
    props = {"title": {"type": "string"}, "hook": {"type": "string"},
             "items": {"type": "array", "items": item, "minItems": 2, "maxItems": 40},
             "dropped": {"type": "array", "items": {"type": "object", "properties": {
                 "file": {"type": "string"}, "why": {"type": "string"}}, "required": ["file", "why"]}},
             "outro": {"type": "string"}}
    if moods:
        props["mood"] = {"type": "string", "enum": moods}
    return {"type": "object", "properties": props, "required": list(props)}


def _overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def _best_free(f, used):
    """The clip's best candidate that doesn't overlap a segment already used."""
    cands = sorted((f.get("analysis") or {}).get("candidates", []), key=lambda c: -c.get("quality", c["score"]))
    for c in cands:
        if all(_overlap(c["span"], u) < 0.5 for u in used.get(f["name"], [])):
            return list(c["span"])
    return None


# Words a cut line must not end on ("...stands still on the.").
DANGLING = {"a", "an", "the", "and", "or", "but", "so", "yet", "of", "in", "on", "at", "to", "for", "with", "by",
            "from", "into", "onto", "over", "under", "as", "its", "his", "her", "their", "our", "your", "my", "this",
            "that", "these", "those", "is", "are", "was", "were", "than", "then", "while", "where", "when", "which",
            "who", "like", "through", "across", "between", "toward", "towards", "i", "we", "you", "it"}


def _trim_words(text, most):
    """Whole sentences up to `most` words. A first sentence longer alone is cut
    at its last clause break (comma, dash, semicolon) within the limit, else at
    the limit; never on a dangling word ('and', 'the', 'on')."""
    sentences = re.split(r"(?<=[.!?…])\s+", text.strip())
    kept, count = [], 0
    for s in sentences:
        n = len(s.split())
        if count + n > most:
            break
        kept.append(s)
        count += n
    if kept:
        return " ".join(kept)
    words = text.split()[:most]
    breaks = [i for i, w in enumerate(words[:-1], 1) if w.endswith((",", ";", ":", "—", "–"))]
    if breaks and breaks[-1] >= max(most // 2, 2):
        words = words[:breaks[-1]]
    while len(words) > 1 and words[-1].lower().strip(",;:—–-") in DANGLING:
        words.pop()
    return " ".join(words).rstrip(",;:—–- ") + "." if words else ""


def line_budget(item):
    return max(3, int(item["seconds"] * WORDS_PER_SECOND))


def long_lines(plan, slack=1.3):
    """Indexes of items whose line is too long to speak over the item (a little
    over is fine: a line running into the next shot sounds natural)."""
    return [k for k, it in enumerate(plan["items"]) if it["line"] and len(it["line"].split()) > line_budget(it) * slack]


def trim_lines(plan, slack=1.5):
    for it in plan["items"]:
        if it["line"] and len(it["line"].split()) > line_budget(it) * slack:
            it["line"] = _trim_words(it["line"], round(line_budget(it) * 1.2))


def validate(raw, files, target, outro_seconds, transitions, open_with="", must_include=(), narration=True,
             log=print):
    """A clean plan from the model's answer (or the user's override). Returns
    (plan, problems): problems are what was fixed, for the report."""
    by_name = {f["name"]: f for f in files}
    problems = []
    used = {}
    items = []
    for k, it in enumerate(raw.get("items") or []):
        if not isinstance(it, dict):
            continue
        name = str(it.get("file", "")).strip()
        f = by_name.get(name) or next((v for n, v in by_name.items() if n.lower() == name.lower()), None)
        if f is None:
            problems.append(f"item {k + 1}: unknown file {name!r}, left out")
            continue
        name = f["name"]
        item = {"file": name, "kind": f["kind"],
                "role": it.get("role") if it.get("role") in ROLES else "build",
                "transition": it.get("transition") if it.get("transition") in transitions else "cut",
                "line": str(it.get("line") or "").replace("*", "").strip() if narration else ""}
        if f["kind"] == "photo":
            if any(i["file"] == name for i in items):
                problems.append(f"item {k + 1}: photo {name} used twice, second left out")
                continue
            try:
                seconds = float(it.get("seconds") or 3.0)
            except (TypeError, ValueError):
                seconds = 3.0
            item.update(segment=None, seconds=_round(min(max(seconds, PHOTO_SECONDS[0]), PHOTO_SECONDS[1])),
                        camera_move=it.get("camera_move") if it.get("camera_move") in CAMERA[:4] else
                        CAMERA[len(items) % 4])
        else:
            dur = float(f.get("duration") or 0)
            seg = it.get("segment")
            try:
                s, e = (float(seg[0]), float(seg[1])) if isinstance(seg, (list, tuple)) and len(seg) == 2 else (0, 0)
            except (TypeError, ValueError):
                s, e = 0.0, 0.0
            s, e = max(0.0, min(s, dur)), max(0.0, min(e, dur))
            cands = [c["span"] for c in (f.get("analysis") or {}).get("candidates", [])]
            # Inside a measured good part (at least half of it), else the clip's best free part:
            # the model sometimes invents a segment, or picks the shaky bit.
            good = e - s >= CLIP_SECONDS[0] and (not cands or any(_overlap((s, e), c) >= 0.5 * (e - s) for c in cands))
            if good and any(_overlap((s, e), u) >= 0.5 for u in used.get(name, [])):
                good = False
            if not good:
                span = _best_free(f, used)
                if span is None:
                    problems.append(f"item {k + 1}: {name} has no unused good part left, left out")
                    continue
                problems.append(f"item {k + 1}: {name} segment {seg} not a good part: using {span}")
                s, e = span
            if e - s > CLIP_SECONDS[1]:
                e = s + CLIP_SECONDS[1]
            used.setdefault(name, []).append((s, e))
            item.update(segment=[_round(s), _round(e)], seconds=_round(e - s), camera_move="none")
        items.append(item)
    # The person's wishes win.
    for name in [n for n in must_include if n in by_name and all(i["file"] != n for i in items)]:
        extra = _new_item(by_name[name], used, "build", transitions)
        if extra:
            items.insert(max(len(items) - 1, 0), extra)
            problems.append(f"{name} must be in it: added")
    if open_with in by_name:
        first = next((i for i in items if i["file"] == open_with), None)
        if first is None:
            first = _new_item(by_name[open_with], used, "hook", transitions)
        else:
            items.remove(first)
        if first:
            items.insert(0, first)
            if items[0]["role"] != "hook":
                items[0]["role"] = "hook"
    plan = {"title": str(raw.get("title") or "").strip().strip('"'), "hook": str(raw.get("hook") or "").strip().strip('"'),
            "outro": str(raw.get("outro") or "").strip(), "items": items,
            "dropped": [d for d in (raw.get("dropped") or []) if isinstance(d, dict)]}
    if raw.get("mood"):
        plan["mood"] = raw["mood"]
    # The follow card is ~3.5 s: its line has to be short.
    if len(plan["outro"].split()) > 10:
        plan["outro"] = _trim_words(plan["outro"], 10)
    if plan["outro"] and plan["outro"][-1] not in ".!?…":
        plan["outro"] += "."
    used_names = {i["file"] for i in items}
    plan["dropped"] = [x for x in plan["dropped"] if str(x.get("file")) not in used_names]
    fit_length(plan, files, target - outro_seconds, used, transitions, problems, keep=set(must_include) | {open_with})
    if len(plan["items"]) < 2:
        raise ValueError("fewer than 2 usable items: " + "; ".join(problems[-5:]))
    for p in problems:
        log(f"[storyreel] plan: {p}")
    return plan, problems


def _new_item(f, used, role, transitions):
    if f["kind"] == "photo":
        return {"file": f["name"], "kind": "photo", "role": role, "transition": "dissolve" if "dissolve" in transitions
                else transitions[0], "line": "", "segment": None, "seconds": 3.0, "camera_move": "zoom in"}
    span = _best_free(f, used)
    if span is None:
        return None
    used.setdefault(f["name"], []).append(tuple(span))
    return {"file": f["name"], "kind": "clip", "role": role, "transition": "cut", "line": "",
            "segment": [_round(span[0]), _round(span[1])], "seconds": _round(span[1] - span[0]), "camera_move": "none"}


def total(plan):
    return sum(i["seconds"] for i in plan["items"])


def fit_length(plan, files, want, used, transitions, problems, keep=()):
    """Bring the items' total within TOLERANCE of `want`: photo times first, then
    clip segments (trimmed, or stretched over good frames), then add unused good
    parts (too short) or drop the weakest middle items (too long)."""
    by_name = {f["name"]: f for f in files}
    items = plan["items"]
    lo, hi = want * (1 - TOLERANCE / 2), want * (1 + TOLERANCE / 2)  # aim inside, the render adds beat snaps

    def photos():
        return [i for i in items if i["kind"] == "photo"]

    def clips():
        return [i for i in items if i["kind"] == "clip"]

    # Too short: stretch what is there, then add unused good parts (best first; what the
    # editor dropped last) before the ending.
    added = 0
    dropped_names = {str(d.get("file")) for d in plan.get("dropped", [])}
    while total(plan) < lo:
        pool = []
        for f in files:
            penalty = 10.0 if f["name"] in dropped_names else 0.0
            if f["kind"] == "photo":
                if all(i["file"] != f["name"] for i in items):
                    pool.append((float((f.get("analysis") or {}).get("quality") or 5) - penalty, f))
            elif _best_free(f, used):
                c = max((f.get("analysis") or {}).get("candidates", [{}]), key=lambda c: c.get("quality", 0) or 0)
                pool.append((float(c.get("quality") or 5) + 0.5 - penalty, f))
        stretched = _stretch(plan, by_name, want - total(plan))
        if total(plan) >= lo:
            break
        if not pool:
            if not stretched:
                problems.append(f"only {total(plan):.0f} s of good material for {want:.0f} s: the reel is shorter")
                break
            continue
        pool.sort(key=lambda x: -x[0])
        f = pool[0][1]
        new = _new_item(f, used, "build", transitions)
        if new is None:
            continue
        # By date, between its neighbours, but never before the hook or after the ending.
        dates = [by_name[i["file"]].get("date") or "" for i in items]
        d = f.get("date") or ""
        at = next((k for k in range(1, len(items)) if dates[k] > d), max(len(items) - 1, 1))
        items.insert(max(1, min(at, len(items) - 1 if len(items) > 1 else 1)), new)
        plan["dropped"] = [x for x in plan["dropped"] if x.get("file") != f["name"]]
        added += 1
    if added:
        problems.append(f"too short: added {added} unused part(s)")
    # Too long: photos down to their minimum, clips trimmed, then drop the weakest middle items.
    if total(plan) > hi:
        for i in photos():
            if total(plan) <= hi:
                break
            i["seconds"] = _round(max(PHOTO_SECONDS[0] + 0.5, i["seconds"] - (total(plan) - hi)))
        for i in sorted(clips(), key=lambda i: -i["seconds"]):
            over = total(plan) - hi
            if over <= 0:
                break
            cut = min(over, i["seconds"] - 2.0)
            if cut > 0:
                i["segment"][1] = _round(i["segment"][1] - cut)
                i["seconds"] = _round(i["seconds"] - cut)
        dropped = 0
        while total(plan) > hi and len(items) > 3:
            middle = [i for i in items[1:-1] if i["role"] not in ("hook", "peak") and i["file"] not in keep]
            if not middle:
                break
            weakest = min(middle, key=lambda i: _quality(by_name[i["file"]], i))
            items.remove(weakest)
            plan["dropped"].append({"file": weakest["file"], "why": "the reel was too long for its length"})
            dropped += 1
        if dropped:
            problems.append(f"too long: dropped {dropped} item(s)")
    # Fine-tune with photo times (a reel of clips only stays a little off).
    rest = want - total(plan)
    ph = photos()
    if ph and abs(rest) > 0.05:
        for i in ph:
            i["seconds"] = _round(min(max(i["seconds"] + rest / len(ph), PHOTO_SECONDS[0]), PHOTO_SECONDS[1]))


def _quality(f, item):
    a = f.get("analysis") or {}
    if item["kind"] == "photo":
        return float(a.get("quality") or 5)
    for c in a.get("candidates", []):
        if _overlap(c["span"], item["segment"]) > 0:
            return float(c.get("quality") or 5)
    return 5.0


def _stretch(plan, by_name, need):
    """Lengthen clip segments over good frames next to them (and photos up to their
    maximum) by about `need` seconds. True if anything grew."""
    grew = False
    for i in plan["items"]:
        if need <= 0.05:
            break
        if i["kind"] == "photo":
            add = min(need, PHOTO_SECONDS[1] - i["seconds"])
            if add > 0.05:
                i["seconds"] = _round(i["seconds"] + add)
                need -= add
                grew = True
            continue
        f = by_name[i["file"]]
        a = f.get("analysis") or {}
        good, fps = a.get("good") or [], a.get("fps") or 8
        s, e = i["segment"]
        room = CLIP_SECONDS[1] - (e - s)
        k = int(e * fps)
        while room > 0.05 and need > 0.05 and k < len(good) and good[k] and (k + 1) / fps <= f.get("duration", 0):
            e = (k + 1) / fps
            k += 1
            step = e - i["segment"][1]
            if step >= 0.5 or need - step <= 0:
                need -= step
                room -= step
                i["segment"][1] = _round(e)
                i["seconds"] = _round(e - s)
                grew = True
    return grew


def fallback(files, target, outro_seconds, transitions, title=""):
    """Date order: every photo for 3 s, every clip through its best part."""
    used = {}
    items = []
    for f in sorted(files, key=lambda f: f.get("date") or ""):
        it = _new_item(f, used, "build", transitions)
        if it:
            it["transition"] = "dissolve" if f["kind"] == "photo" and "dissolve" in transitions else "cut"
            items.append(it)
    if items:
        items[0]["role"], items[-1]["role"] = "hook", "ending"
    plan = {"title": title, "hook": title, "outro": "", "items": items, "dropped": [], "fallback": True}
    fit_length(plan, files, target - outro_seconds, used, transitions, [])
    return plan
