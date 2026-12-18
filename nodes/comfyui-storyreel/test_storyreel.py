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
