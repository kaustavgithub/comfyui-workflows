"""Tests for batch_logic.py (run: python3 -m unittest test_batch_logic, in this folder).
ComfyUI only imports the pack's __init__.py, so this file is never loaded there. No torch needed."""
import unittest
import urllib.error

import batch_logic


class FakeApp:
    def __init__(self, llm_queued=2, clips=2, jobs_finish_after=2):
        self.calls, self.polls = [], 0
        self.llm_queued, self.finish_after = llm_queued, jobs_finish_after
        self.clips = [{"exercise_id": f"Ex_{i}", "name": f"Ex {i}", "prompt": f"do ex {i}"} for i in range(clips)]
        self.uploaded, self.failed = [], []

    def call(self, method, path, body=None, timeout=30, files=None, form=None):
        self.calls.append((method, path))
        if path == "/internal/batch":
            return {"llm_queued": self.llm_queued, "clips": [c for c in self.clips
                                                              if c["exercise_id"] not in self.uploaded + self.failed]}
        if path == "/internal/batch/clip-prompts":
            self.prompted = True
            return {"written": len(self.clips), "kept_template": 0}
        if path == "/internal/batch/llm/start":
            return {"started": self.llm_queued}
        if path == "/internal/batch/llm":
            self.polls += 1
            done = self.polls >= self.finish_after
            if done:
                self.llm_queued = 0
            return {"open": not done, "left": 0 if done else 1, "done": 2 if done else 1, "failed": 0,
                    "current": None if done else {"stage": "Planning menus"}}
        if path.endswith("/failed"):
            self.failed.append(path.split("/")[-2])
            return {}
        if path.startswith("/internal/batch/clips/"):
            assert set(files) == {"clip", "step1", "step2", "step3"}
            self.uploaded.append(path.split("/")[-1])
            return {}
        raise AssertionError(path)


class FakeGate:
    def __init__(self, running, after=None, down=False):
        self.now, self.after, self.down = list(running), after, down
        self.loaded, self.unloaded = [], 0

    def running(self):
        if self.down:
            raise urllib.error.URLError("gate down")
        return list(self.now)

    def unload(self, gpu):
        self.unloaded += 1
        gone, self.now = self.now, []
        return gone

    def load(self, model):
        self.loaded.append(model)
        self.now.append(model)


def render_ok(item):
    return {"clip": b"webm", "step1": b"1", "step2": b"2", "step3": b"3", "seed": 1, "seconds": 200}


class BatchTest(unittest.TestCase):
    def test_one_unload_and_the_old_models_come_back(self):
        app, gate = FakeApp(), FakeGate(["qwen3:14b", "pixtral:12b"])
        freed = []
        s = batch_logic.run_batch(app, gate, render_ok, lambda: freed.append(1), poll=0, log=lambda m: None)
        assert s["jobs_done"] == 2 and s["clips_done"] == 2
        assert gate.unloaded == 1 and freed == [1]
        assert gate.loaded == ["qwen3:14b", "pixtral:12b"] and s["restored"] == gate.loaded
        # plans before clips
        order = [p for _, p in app.calls]
        assert order.index("/internal/batch/llm/start") < order.index("/internal/batch/clip-prompts") \
            < order.index("/internal/batch/clips/Ex_0")


    def test_nothing_queued_touches_nothing(self):
        app, gate = FakeApp(llm_queued=0, clips=0), FakeGate(["qwen3.8-fast"])
        s = batch_logic.run_batch(app, gate, render_ok, lambda: None, poll=0, log=lambda m: None)
        assert gate.unloaded == 0 and gate.loaded == [] and s["jobs"] == 0


    def test_a_failed_clip_is_reported_and_the_rest_go_on(self):
        def render(item):
            if item["exercise_id"] == "Ex_0":
                raise RuntimeError("CUDA out of memory")
            return render_ok(item)
        app, gate = FakeApp(llm_queued=0), FakeGate([])
        s = batch_logic.run_batch(app, gate, render, lambda: None, poll=0, log=lambda m: None)
        assert s["clips_failed"] == 1 and s["clips_done"] == 1 and app.failed == ["Ex_0"]


    def test_someone_elses_model_is_left_alone(self):
        app, gate = FakeApp(llm_queued=0), FakeGate(["qwen3:14b"])
        orig_unload = gate.unload

        def unload_then_someone_loads(gpu):
            out = orig_unload(gpu)
            gate.now.append("qwen3-coder:30b")  # loaded by someone else during the clips
            return out
        gate.unload = unload_then_someone_loads
        s = batch_logic.run_batch(app, gate, render_ok, lambda: None, poll=0, log=lambda m: None)
        assert s["restored"] == [] and gate.loaded == []


    def test_errors_still_free_comfy_and_restore(self):
        app, gate = FakeApp(llm_queued=0), FakeGate(["qwen3:14b"])
        app.call = lambda *a, **k: (_ for _ in ()).throw(urllib.error.URLError("myhealth down"))
        freed = []
        try:
            batch_logic.run_batch(app, gate, render_ok, lambda: freed.append(1), poll=0, log=lambda m: None)
        except urllib.error.URLError:
            pass
        assert freed == [1]  # ComfyUI's memory is freed even when the batch fails


    def test_gate_unreachable_means_no_reload(self):
        app, gate = FakeApp(llm_queued=0, clips=1), FakeGate([], down=True)
        s = batch_logic.run_batch(app, gate, render_ok, lambda: None, free_gpu=lambda: None, poll=0, log=lambda m: None)
        assert s["clips_done"] == 1 and s["restored"] == []


if __name__ == "__main__":
    unittest.main()
