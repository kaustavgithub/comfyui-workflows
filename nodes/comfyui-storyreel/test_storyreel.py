"""Tests for the parts without ComfyUI: plan checks and fallback, and the clip
analysis on a made-up clip with a shaky middle (needs ffmpeg and OpenCV).

    /data/venv/bin/python test_storyreel.py      (in the ComfyUI pod)
"""
import os
import subprocess
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
pkg = types.ModuleType("storyreel")
pkg.__path__ = [HERE]
sys.modules["storyreel"] = pkg

from storyreel import analyze, media, plan  # noqa: E402

TRANSITIONS = ["cut", "dissolve", "push left", "whip pan"]


def clip(name, kind, duration=10.0, quality=6.0, spans=((0.5, 4.0), (6.0, 9.5))):
    cands = [{"span": list(s), "score": 0.6, "quality": quality, "caption": {"subject": name}} for s in spans]
    good = [True] * int(duration * 15)
    return {"name": name, "kind": kind, "duration": duration, "date": f"2026-05-01T10:00:0{len(name) % 10}",
            "orientation": "landscape", "audio": True,
            "analysis": {"candidates": cands, "good": good, "fps": 15} if kind == "clip" else
            {"caption": {"subject": name}, "quality": quality}}


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.files = [clip("a.mp4", "clip"), clip("b.mov", "clip", 12.0), clip("c.jpg", "photo"),
                      clip("d.jpg", "photo"), clip("e.mp4", "clip", 8.0, spans=((1.0, 6.0),))]

    def test_unknown_files_and_bad_segments(self):
        raw = {"title": "T", "hook": "H", "outro": "Follow", "items": [
            {"file": "zzz.mp4", "segment": [0, 3], "seconds": 3},
            {"file": "a.mp4", "segment": [4.0, 6.0], "seconds": 2},  # between the good parts
            {"file": "c.jpg", "segment": [0, 0], "seconds": 30},
            {"file": "b.mov", "segment": [6.5, 9.0], "seconds": 2.5, "line": "x " * 40},
        ]}
        p, problems = plan.validate(raw, self.files, 40, 3.5, TRANSITIONS, log=lambda *_: None)
        names = [i["file"] for i in p["items"]]
        self.assertNotIn("zzz.mp4", names)
        a = next(i for i in p["items"] if i["file"] == "a.mp4")
        self.assertIn(a["segment"][0], (0.5, 6.0))  # a good part (maybe stretched over good frames)
        c = next(i for i in p["items"] if i["file"] == "c.jpg")
        self.assertLessEqual(c["seconds"], plan.PHOTO_SECONDS[1])
        for i in p["items"]:
            if i["kind"] == "clip":
                f = next(f for f in self.files if f["name"] == i["file"])
                self.assertGreaterEqual(i["segment"][0], 0)
                self.assertLessEqual(i["segment"][1], f["duration"])
        self.assertTrue(problems)

    def test_length_within_tolerance(self):
        raw = {"items": [{"file": "a.mp4", "segment": [0.5, 4.0], "seconds": 3.5},
                         {"file": "c.jpg", "segment": [0, 0], "seconds": 3}]}
        for target in (20, 30, 40):
            p, _ = plan.validate(raw, self.files, target, 3.5, TRANSITIONS, log=lambda *_: None)
            want = target - 3.5
            self.assertLessEqual(abs(plan.total(p) - want), want * plan.TOLERANCE, (target, plan.total(p)))

    def test_too_long_drops_middle(self):
        raw = {"items": [{"file": f["name"], "segment": c["span"], "seconds": 5}
                         for f in self.files if f["kind"] == "clip" for c in f["analysis"]["candidates"]]
               + [{"file": "c.jpg", "segment": [0, 0], "seconds": 4}]}
        p, _ = plan.validate(raw, self.files, 15, 3.5, TRANSITIONS, log=lambda *_: None)
        self.assertLessEqual(plan.total(p), 11.5 * 1.1)

    def test_open_with_and_must_include(self):
        raw = {"items": [{"file": "a.mp4", "segment": [0.5, 4.0], "seconds": 3.5},
                         {"file": "b.mov", "segment": [0.5, 4.0], "seconds": 3.5}]}
        p, _ = plan.validate(raw, self.files, 20, 3.5, TRANSITIONS, open_with="d.jpg", must_include=["e.mp4"],
                             log=lambda *_: None)
        self.assertEqual(p["items"][0]["file"], "d.jpg")
        self.assertIn("e.mp4", [i["file"] for i in p["items"]])

    def test_override_order_kept(self):
        raw = {"items": [{"file": "d.jpg", "segment": [0, 0], "seconds": 3},
                         {"file": "b.mov", "segment": [6.0, 9.5], "seconds": 3.5},
                         {"file": "a.mp4", "segment": [0.5, 4.0], "seconds": 3.5},
                         {"file": "c.jpg", "segment": [0, 0], "seconds": 3}]}
        p, _ = plan.validate(raw, self.files, 16.5, 3.5, TRANSITIONS, log=lambda *_: None)
        self.assertEqual([i["file"] for i in p["items"]], ["d.jpg", "b.mov", "a.mp4", "c.jpg"])

    def test_fallback_is_date_order(self):
        p = plan.fallback(self.files, 30, 3.5, TRANSITIONS, "x")
        dates = [next(f for f in self.files if f["name"] == i["file"])["date"] for i in p["items"]]
        self.assertGreaterEqual(len(p["items"]), 2)
        self.assertEqual(dates[:len(self.files)], sorted(dates[:len(self.files)]))

    def test_prompt_fits(self):
        files = [clip(f"IMG_{k:04d}.mov" if k % 2 else f"IMG_{k:04d}.jpg", "clip" if k % 2 else "photo")
                 for k in range(30)]
        text = plan.prompt(files, 60, "warm", "a trip", moods=["funny", "poetic"])
        # mistral-nemo: 12k tokens context, ~3.5 characters a token, room for the answer.
        self.assertLess(len(text) / 3.5, 8000)

    def test_trim_keeps_mid_sentence_ellipsis(self):
        line = "We waited... and then the fog lifted. Everything glowed after that."
        trimmed = plan._trim_words(line, 10)
        self.assertEqual(trimmed, "We waited... and then the fog lifted.")

    def test_story_prompt_has_anti_description_context(self):
        raw = {"title": "T", "hook": "H", "outro": "Follow", "items": [
            {"file": "a.mp4", "segment": [0.5, 4.0], "seconds": 3.5, "role": "hook", "line": ""},
            {"file": "c.jpg", "segment": [0, 0], "seconds": 3.0, "role": "ending", "line": ""},
        ]}
        p, _ = plan.validate(raw, self.files, 15, 3.5, TRANSITIONS, log=lambda *_: None)
        sp = plan.story_prompt(p, self.files, brief="", notes="", style="calm",
                               narration_style=plan.NARRATION_STYLES[1])
        self.assertIn("story of a day", sp.lower())
        slots = plan.spoken_slots(p["items"])
        self.assertGreaterEqual(len(slots), 2)
        sch = plan.story_schema(len(slots))
        self.assertEqual(sch["properties"]["lines"]["minItems"], len(slots))

    def test_wildlife_story_prompt_and_tones(self):
        raw = {"title": "T", "hook": "H", "outro": "Follow", "items": [
            {"file": "a.mp4", "segment": [0.5, 4.0], "seconds": 3.5, "role": "hook", "line": "Hold still..."},
            {"file": "b.mov", "segment": [6.0, 9.5], "seconds": 3.5, "role": "peak", "line": "Right there — a quick turn."},
            {"file": "c.jpg", "segment": [0, 0], "seconds": 3.0, "role": "ending", "line": "Then quiet again."},
        ]}
        p, _ = plan.validate(raw, self.files, 20, 3.5, TRANSITIONS, log=lambda *_: None)
        sp = plan.story_prompt(p, self.files, brief="morning bird walk", notes="", style="calm")
        self.assertIn("not a documentary", sp.lower())
        tones = plan.beat_tones_for_plan(p)
        self.assertEqual(len(tones), 4)  # 3 spoken items + outro
        self.assertGreater(tones[1]["intensity"], tones[2]["intensity"])  # peak > ending

    def test_wildlife_spoken_slots_no_cross_subject_spill(self):
        files = [
            clip("a.jpg", "photo", quality=8),
            clip("b.jpg", "photo", quality=8),
            clip("c.jpg", "photo", quality=8),
            clip("d.jpg", "photo", quality=8),
        ]
        files[0]["analysis"]["caption"]["subject"] = "Fallow deer"
        files[1]["analysis"]["caption"]["subject"] = "Asian elephant"
        files[2]["analysis"]["caption"]["subject"] = "Asian elephant"
        files[3]["analysis"]["caption"]["subject"] = "Peacock"
        items = [
            {"file": "a.jpg", "kind": "photo", "role": "hook", "seconds": 5.0, "segment": None, "line": ""},
            {"file": "b.jpg", "kind": "photo", "role": "build", "seconds": 5.0, "segment": None, "line": ""},
            {"file": "c.jpg", "kind": "photo", "role": "build", "seconds": 5.0, "segment": None, "line": ""},
            {"file": "d.jpg", "kind": "photo", "role": "ending", "seconds": 5.0, "segment": None, "line": ""},
        ]
        slots = plan.spoken_slots(items, files=files, wildlife=True)
        # Fallow deer (0) and Asian elephant (1) are different subjects; second elephant (2) shares with (1); peacock (3) is ending.
        self.assertEqual(slots, [0, 1, 3])
        p = {"items": items}
        sp = plan.story_prompt(p, files, narration_style=plan.NARRATION_STYLES[0])
        self.assertIn('"max_words":9', sp)   # 5.0s deer beat: (5.0 - 0.65) * 2.1 = 9 words
        self.assertIn('"max_words":19', sp)  # 10.0s elephant pair: (10.0 - 0.65) * 2.1 = 19 words
        self.assertNotIn("approx_words", sp)

    def test_crop_mode_and_strict_fit_to_lines(self):
        # Load render.py with lightweight stubs for ComfyUI-only imports
        fp_mod = types.ModuleType("folder_paths")
        fp_mod.get_temp_directory = lambda: "/tmp"
        sys.modules.setdefault("folder_paths", fp_mod)
        doc_mod = types.ModuleType("storyreel.doc")
        doc_mod.D = lambda: None
        sys.modules.setdefault("storyreel.doc", doc_mod)
        from storyreel import render

        # Subject box wider than 9:16 crop window (0.316) -> framed
        f_wide_box = {
            "orientation": "landscape", "width": 3840, "height": 2160, "duration": 15.8,
            "analysis": {
                "fps": 15,
                "track": {"cx": [0.73] * 238, "cy": [0.5] * 238},
                "candidates": [{"span": [2.13, 6.47], "caption": {"shot": "medium"}, "subject_box": [0.35, 0.32, 0.89, 0.98]}],
            },
        }
        self.assertEqual(render.crop_mode(f_wide_box, {"kind": "clip", "segment": [2.13, 6.47]}, "auto"), "framed")

        # Vision box disagrees with tracker by > window*0.5 -> framed (not frozen single-frame crop)
        f_disagree = {
            "orientation": "landscape", "width": 3840, "height": 2160, "duration": 11.4,
            "analysis": {
                "fps": 15,
                "track": {"cx": [0.64] * 170, "cy": [0.5] * 170},
                "candidates": [{"span": [0.0, 4.33], "caption": {"shot": "medium"}, "subject_box": [0.33, 0.45, 0.44, 0.56]}],
            },
        }
        self.assertEqual(render.crop_mode(f_disagree, {"kind": "clip", "segment": [0.0, 4.33]}, "auto"), "framed")

        # Small centered subject matching tracker inside analysed span -> cover
        f_centered = {
            "orientation": "landscape", "width": 3840, "height": 2160, "duration": 10.0,
            "analysis": {
                "fps": 15,
                "track": {"cx": [0.50] * 150, "cy": [0.5] * 150},
                "candidates": [{"span": [1.0, 5.0], "caption": {"shot": "close-up"}, "subject_box": [0.42, 0.25, 0.58, 0.75]}],
            },
        }
        self.assertEqual(render.crop_mode(f_centered, {"kind": "clip", "segment": [1.0, 5.0]}, "auto"), "cover")
        # Stretched past analysed candidate span -> framed
        self.assertEqual(render.crop_mode(f_centered, {"kind": "clip", "segment": [1.0, 7.0]}, "auto"), "framed")

        # Strict fit_to_lines grows the spoken photo instead of spilling onto a different-subject silent shot
        items = [
            {"file": "deer.jpg", "kind": "photo", "seconds": 4.0},
            {"file": "elephant.jpg", "kind": "photo", "seconds": 5.0},
        ]
        by_name = {
            "deer.jpg": {"analysis": {"caption": {"subject": "Deer"}}},
            "elephant.jpg": {"analysis": {"caption": {"subject": "Elephant"}}},
        }
        clips = [[0.0] * (1000 * 6), None]  # 6.0 s of speech at 1000 Hz
        problems = []
        render.fit_to_lines(
            items, clips, by_name, 1000, problems,
            strict_sync=True,
            same_subject_fn=lambda a, b: plan.same_subject(a, b, by_name),
        )
        self.assertAlmostEqual(items[0]["seconds"], 6.35, places=2)
        self.assertEqual(problems, [])

    def test_brief_is_primary_story_spine(self):
        brief = "Driving from Bangalore to Ooty through Bandipur forest; rare leopard in a tree."
        p1 = plan.prompt(self.files, 60, "warm", brief)
        self.assertIn("THE STORY TO TELL", p1)
        self.assertLess(p1.index(brief), p1.index("The material, as an observer saw it"))
        raw = {"title": "T", "hook": "H", "outro": "Follow", "items": [
            {"file": "a.mp4", "segment": [0.5, 4.0], "seconds": 3.5, "role": "hook", "line": ""},
            {"file": "c.jpg", "segment": [0, 0], "seconds": 4.0, "role": "peak", "line": ""},
        ]}
        p, _ = plan.validate(raw, self.files, 15, 3.5, TRANSITIONS, log=lambda *_: None)
        for style in plan.NARRATION_STYLES:
            sp = plan.story_prompt(p, self.files, brief=brief, narration_style=style)
            self.assertIn("PRIMARY STORY BRIEF", sp)
            # Brief is both near the top and reinforced after the Beats JSON to counter recency bias.
            self.assertLess(sp.index(brief), sp.index("Beats:"))
            self.assertGreater(sp.rindex(brief), sp.index("Beats:"))
            if style == plan.NARRATION_STYLES[0]:
                self.assertIn("complete, natural spoken sentence", sp.lower())
                self.assertIn("brief or notes", sp.lower())


class AnalyzeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.path = os.path.join(cls.tmp, "shaky.mp4")
        photo = os.environ.get("TEST_PHOTO") or cls._photo()
        # 12 s of a slow pan over a real photo (a steady camera), 4-8 s shaken hard (a bumped phone),
        # with a test pattern moving on its own in a corner (a subject: not shake).
        jitter = "if(between(t,4,8),28*sin(t*41)+22*sin(t*67),0)"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", photo, "-f", "lavfi", "-i",
                        "testsrc2=s=320x240:r=30:d=12", "-f", "lavfi", "-i", "sine=f=440:d=12", "-filter_complex",
                        f"[0]scale=2400:-2,crop=1920:1080:'100+t*12+{jitter}':'80+({jitter})*0.7'[bg];"
                        "[bg][1]overlay=1500:700:shortest=1,fps=30",
                        "-t", "12", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", cls.path],
                       check=True)

    @staticmethod
    def _photo():
        base = "/data/input"
        for name in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            if name.lower().endswith(".jpg"):
                return os.path.join(base, name)
        raise unittest.SkipTest("no photo for the test clip (set TEST_PHOTO)")

    def test_info(self):
        i = media.info(self.path)
        self.assertEqual((i["kind"], i["orientation"], i["audio"]), ("clip", "landscape", True))
        self.assertAlmostEqual(i["duration"], 12, delta=0.2)

    def test_shaky_part_skipped(self):
        i = media.info(self.path)
        sig = analyze.video_signals(self.path, i)
        shake = sig["shake"]
        fps = analyze.SIGNAL_FPS
        calm, shaky = shake[1 * fps:int(3.5 * fps)], shake[int(4.5 * fps):int(7.5 * fps)]
        print("shake (share of SHAKE_BAD):", [round(s / analyze.SHAKE_BAD, 1) for s in shake[::3]])
        self.assertGreater(sum(s > analyze.SHAKE_BAD for s in shaky) / len(shaky), 0.8,
                           "the shaken part should count as shaky")
        self.assertLess(max(calm), analyze.SHAKE_BAD, "the steady part should not")
        for c in analyze.candidates(sig, i["duration"]):
            s, e = c["span"]
            self.assertTrue(e <= 4.3 or s >= 7.7, f"candidate {c['span']} overlaps the shaky 4-8 s")


if __name__ == "__main__":
    unittest.main(verbosity=2)
