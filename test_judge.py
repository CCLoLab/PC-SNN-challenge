"""Check judge.py: the answer comparison, the scoring, and a full judging pass."""
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import judge
from contest import load_text, make_model, save_text

# A stand-in run.sh: copies the initial weights, predicts class 0 everywhere.
UNTRAINED_RUN = f"""\
"{sys.executable}" -c "
import numpy as np, sys
s = np.load(sys.argv[1])
np.savez(sys.argv[2], **{{k: s[k] for k in ('weight_0', 'bias_0', 'weight_1', 'bias_1')}},
         predictions=np.zeros(len(s['y_val']), dtype=np.int64))
" "$1" "$2"
"""


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.expected = judge.load(judge.CHECK)
        self.answers = {key: self.expected[key].copy() for key in judge.ANSWERS}

    def test_reference_answers_pass(self):
        self.assertEqual(judge.check_answers(self.expected, self.answers), [])

    def test_float_tolerance(self):
        self.answers["voltage"] = self.answers["voltage"] + 5e-6
        self.answers["small_energy"] = np.float32(self.answers["small_energy"])
        self.assertEqual(judge.check_answers(self.expected, self.answers), [])
        self.answers["voltage"] = self.answers["voltage"] + 1e-3
        problems = judge.check_answers(self.expected, self.answers)
        self.assertEqual([p.split(":")[0] for p in problems], ["voltage"])

    def test_spikes_must_match_exactly(self):
        self.answers["spikes"] = self.answers["spikes"].astype(np.int8)
        self.answers["small_counts"] = self.answers["small_counts"].astype(np.int64)
        self.assertEqual(judge.check_answers(self.expected, self.answers), [])
        self.answers["spikes"][0, 0] ^= 1
        problems = judge.check_answers(self.expected, self.answers)
        self.assertEqual([p.split(":")[0] for p in problems], ["spikes"])

    def test_missing_field_wrong_shape_and_nan(self):
        del self.answers["gradient_sum"]
        self.answers["eligibility"] = self.answers["eligibility"][:3]
        self.answers["updated_bias_1"] = np.full(2, np.nan)
        fields = [p.split(":")[0] for p in judge.check_answers(self.expected, self.answers)]
        self.assertEqual(sorted(fields), ["eligibility", "gradient_sum", "updated_bias_1"])


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.inputs = judge.load(judge.INPUTS)
        model = make_model()
        model.load_state_dict(self.inputs)
        self.reference = model.predict(self.inputs["x_val"])
        self.result = {**model.state_dict(), "predictions": self.reference.copy()}

    def test_accuracy_uses_reference_inference(self):
        self.result["predictions"] = (self.reference + 1) % 10  # wrong but well-formed
        correct, total, problems = judge.score_result(self.inputs, self.result)
        self.assertEqual(total, 360)
        self.assertEqual(correct, int(np.count_nonzero(self.reference == self.inputs["y_val"])))
        self.assertEqual(len(problems), 1)  # untrained weights are far below the bar
        self.assertIn("below 90%", problems[0])

    def test_passes_when_accuracy_clears_the_bar(self):
        self.result["weight_0"] = self.result["weight_0"].astype(np.float32)
        with patch.object(judge, "PASS_PERCENT", 0):
            self.assertEqual(judge.score_result(self.inputs, self.result)[2], [])

    def test_format_problems(self):
        self.result["weight_1"] = self.result["weight_1"][:, :9]
        self.result["bias_0"] = np.full_like(self.result["bias_0"], np.inf)
        self.result["predictions"] = self.result["predictions"].astype(np.float64)
        del self.result["bias_1"]
        correct, _, problems = judge.score_result(self.inputs, self.result)
        self.assertIsNone(correct)
        self.assertEqual(sorted(p.split(":")[0] for p in problems),
                         ["bias_0", "bias_1", "predictions", "weight_1"])


class TextFormatTests(unittest.TestCase):
    def test_published_text_matches_npz(self):
        for npz in (judge.INPUTS, judge.CHECK):
            binary, text = judge.load(npz), judge.load(npz.with_suffix(".txt"))
            self.assertEqual(list(text), list(binary))
            for key in binary:
                self.assertTrue(np.array_equal(text[key], binary[key]), key)

    def test_round_trip_and_errors(self):
        arrays = {"scalar": np.float64(-0.1), "flags": np.array([True, False]),
                  "ints": np.array([[-3, 4]]), "cube": np.arange(12.0).reshape(2, 3, 2) / 7,
                  "odd": np.array([np.nan, np.inf, 1e-300])}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.txt"
            save_text(path, arrays)
            back = load_text(path)
            for key, value in arrays.items():
                self.assertEqual(back[key].shape, np.shape(value), key)
                self.assertTrue(np.array_equal(back[key], value, equal_nan=True), key)
            path.write_text("w 2 2\n1 2 3\n")
            with self.assertRaisesRegex(ValueError, "expected 4 values"):
                load_text(path)
            path.write_text("0.5 1\n")
            with self.assertRaisesRegex(ValueError, "expected 'name"):
                load_text(path)


class ReferenceSubmissionTests(unittest.TestCase):
    def test_reference_check_matches(self):
        # Import submissions/reference/main.py directly; its uv environment is not needed here.
        spec = importlib.util.spec_from_file_location(
            "reference_main", judge.HERE / "submissions" / "reference" / "main.py")
        assert spec and spec.loader
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "check_out.npz"
            reference.check(judge.CHECK, out)
            self.assertEqual(judge.check_answers(judge.load(judge.CHECK), judge.load(out)), [])


class JudgeTests(unittest.TestCase):
    """Run judge() on throwaway submission folders."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name) / "alice"
        self.folder.mkdir()
        (self.folder / "README.md").write_text("test submission\n")
        self.write("check.sh", 'cp "$1" "$2"\n')  # check.npz itself holds every answer
        self.write("run.sh", UNTRAINED_RUN)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, text):
        (self.folder / name).write_text(text)

    def run_judge(self, runs=1):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            passed = judge.judge(self.folder, runs, out=Path(self.tmp.name) / "out")
        return passed, output.getvalue()

    def test_passing_submission(self):
        self.write("build.sh", "touch built\n")
        with patch.object(judge, "PASS_PERCENT", 0):
            passed, output = self.run_judge(runs=2)
        self.assertTrue(passed, output)
        self.assertTrue((self.folder / "built").exists())
        self.assertIn("all 10 fields match", output)
        self.assertIn("PASS: median", output)
        record = json.loads((Path(self.tmp.name) / "out" / "judge.json").read_text())
        self.assertEqual((record["passed"], record["stage"], record["total"]), (True, "done", 360))
        self.assertEqual(len(record["seconds"]), 2)
        self.assertEqual(record["median"], round(sorted(record["seconds"])[0] / 2 + sorted(record["seconds"])[1] / 2, 4))
        self.assertIsNotNone(record["build_seconds"])

    def test_plain_text_submission_without_numpy(self):
        # Everything through the .txt files: check.sh copies the answers that
        # check.txt already holds; run.sh keeps the initial weights and predicts 0.
        self.write("check.sh", 'cp "${1%.npz}.txt" "${2%.npz}.txt"\n')
        self.write("run.sh", """\
awk '/^[a-z]/ { keep = ($1 ~ /^(weight|bias)_[01]$/) }
     keep { print }
     END { print "predictions 360"; for (i = 1; i <= 360; i++) printf "0%s", (i < 360 ? " " : "\\n") }
' "${1%.npz}.txt" > "${2%.npz}.txt"
""")
        with patch.object(judge, "PASS_PERCENT", 0):
            passed, output = self.run_judge()
        self.assertTrue(passed, output)
        self.assertIn("all 10 fields match", output)

    def test_writing_both_formats_fails(self):
        self.write("check.sh", 'cp "$1" "$2"\ncp "${1%.npz}.txt" "${2%.npz}.txt"\n')
        passed, output = self.run_judge()
        self.assertFalse(passed)
        self.assertIn("write only one", output)

    def test_run_stderr_is_saved_and_gpu_phases_are_read(self):
        self.write("run.sh", UNTRAINED_RUN + 'echo "device done at 1.5ms" >&2\n'
                   'echo "buffers and pipelines done at 2.5ms" >&2\necho "training done at 10ms" >&2\n')
        with patch.object(judge, "PASS_PERCENT", 0):
            passed, output = self.run_judge()
        self.assertTrue(passed, output)
        out = Path(self.tmp.name) / "out"
        self.assertIn("training done at 10ms", (out / "run_1.stderr.txt").read_text())
        spec = importlib.util.spec_from_file_location("collect", judge.HERE / "site" / "collect.py")
        assert spec and spec.loader
        collect = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(collect)
        phases = collect.phases(out, json.loads((out / "judge.json").read_text()))
        self.assertEqual((phases["run"], phases["device"], phases["setup"], phases["training"]), (1, 0.0015, 0.001, 0.0075))

    def test_untrained_weights_fail_on_accuracy(self):
        passed, output = self.run_judge()
        self.assertFalse(passed)
        self.assertIn("below 90%", output)

    def test_wrong_check_answer_stops_judging(self):
        self.write("check.sh", f'''"{sys.executable}" -c "
import numpy as np, sys
a = dict(np.load(sys.argv[1])); a['voltage'] = a['voltage'] + 0.1
np.savez(sys.argv[2], **a)
" "$1" "$2"
''')
        passed, output = self.run_judge()
        self.assertFalse(passed)
        self.assertIn("FAIL  voltage", output)
        self.assertNotIn("run.sh, run 1", output)
        record = json.loads((Path(self.tmp.name) / "out" / "judge.json").read_text())
        self.assertEqual((record["passed"], record["stage"]), (False, "check"))
        self.assertTrue(record["problems"][0].startswith("voltage"))

    def test_crash_missing_file_and_timeout(self):
        self.write("build.sh", "exit 3\n")
        passed, output = self.run_judge()
        self.assertFalse(passed)
        self.assertIn("build.sh exited with status 3", output)

        (self.folder / "build.sh").unlink()
        (self.folder / "README.md").unlink()
        passed, output = self.run_judge()
        self.assertFalse(passed)
        self.assertIn("missing README.md", output)

        (self.folder / "README.md").write_text("back\n")
        self.write("run.sh", "sleep 30 &\nsleep 30\n")
        with patch.object(judge, "LIMIT", 0.5):
            passed, output = self.run_judge()
        self.assertFalse(passed)
        self.assertIn("run.sh hit the", output)


if __name__ == "__main__":
    unittest.main()
