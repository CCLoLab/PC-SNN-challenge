"""Check the results-page tools: site/profile.py, and the network that site/pcsnn.js runs in the browser."""
import importlib.util
import json
import shutil
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("profile_tool", HERE / "site" / "profile.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


class RuleTests(unittest.TestCase):
    RULES = [
        {"stage": "wait", "function": "relax"},
        {"stage": "eligibility", "function": "sample_grad", "lines": [241, 272]},
        {"stage": "errors", "function": "Model::loss_and_gradients"},
    ]

    def stage(self, chain):
        return next((s for s in (tool.stage_of_frame(self.RULES, *f) for f in chain) if s), "other")

    def test_names(self):
        self.assertEqual(tool.clean("pcsnn::Model::train_batch::{{closure}}"), "Model::train_batch")
        self.assertEqual(tool.clean("sample_grad"), "sample_grad")

    def test_innermost_frame_first_then_outer(self):
        self.assertEqual(self.stage([("relax", "main.c", 316), ("work", "main.c", 377)]), "wait")
        self.assertEqual(self.stage([("slope_v", "main.c", 94), ("sample_grad", "main.c", 250)]), "eligibility")
        self.assertEqual(self.stage([("sample_grad", "main.c", 200)]), "other")  # outside the line range
        self.assertEqual(self.stage([("pcsnn::Model::loss_and_gradients", "main.rs", 9)]), "errors")


class ParserTests(unittest.TestCase):
    def test_addr2line_inlined_frames(self):
        output = "0x0000000000001234\nslope_v\n/src/main.c:94\nsample_grad\n/src/main.c:189 (discriminator 2)\n" \
                 "0x0000000000005678\nwork\n/src/main.c:377\n"
        with patch.object(tool.shutil, "which", lambda name: None), \
             patch.object(tool.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=output)):
            frames = tool.symbolize("exe", [0x1234, 0x5678])
        self.assertEqual(frames[0x1234], [("slope_v", "/src/main.c", 94), ("sample_grad", "/src/main.c", 189)])
        self.assertEqual(frames[0x5678], [("work", "/src/main.c", 377)])

    def test_nsys_csv_after_progress_lines(self):
        output = ("Generating SQLite file rep.sqlite from rep.nsys-rep\nProcessing [rep.sqlite] with [x.py]...\n"
                  "Time (%),Total Time (ns),Instances,Name\n60.0,3000,2,\"forward_step(float *, int)\"\n")
        with patch.object(tool.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=output)):
            rows = tool.nsys_report("rep.nsys-rep", "cuda_gpu_kern_sum")
        self.assertEqual([(r["Name"], r["Total Time (ns)"]) for r in rows], [("forward_step(float *, int)", "3000")])


@unittest.skipUnless(shutil.which("node"), "needs Node.js")
class BrowserNetworkTests(unittest.TestCase):
    """The introduction page runs the network in JavaScript; it must stay the real one."""

    def test_model_json_holds_the_contest_initial_weights(self):
        import numpy as np
        model = json.loads((HERE / "site" / "model.json").read_text())
        with np.load(HERE / "artifacts" / "contest" / "inputs.npz") as arrays:
            for key, name in (("w0", "weight_0"), ("b0", "bias_0"), ("w1", "weight_1"), ("b1", "bias_1")):
                self.assertTrue(np.array_equal(np.array(model[key]), arrays[name].ravel()), key)

    def test_javascript_gradient_matches_python(self):
        import numpy as np
        from contest import make_model
        script = ("const P = require('./site/pcsnn.js'), M = require('./site/model.json');"
                  "console.log(JSON.stringify(P.DIGITS.map((d, label) => ({ pixels: d,"
                  " dw1: Array.from(P.simulate(M, d.map((b) => b / 16), label).dw1) }))));")
        runs = json.loads(subprocess.run(["node", "-e", script], cwd=HERE, capture_output=True, text=True, check=True).stdout)
        with np.load(HERE / "artifacts" / "contest" / "inputs.npz") as arrays:
            state = {k: arrays[k] for k in arrays.files}
        for label, run in enumerate(runs):
            model = make_model()
            model.load_state_dict(state)
            _, dw, _ = model.loss_and_gradients(np.array(run["pixels"], dtype=float)[None, :] / 16, np.eye(10)[[label]])
            np.testing.assert_allclose(np.array(run["dw1"]).reshape(32, 10), dw[1], rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
