"""Judge one submission folder the way the contest does.

    uv run --offline python judge.py submissions/<name>             # one timed run
    uv run --offline python judge.py submissions/<name> --runs 3    # the official judging

1. build.sh, if present (untimed, 30-minute limit).
2. check.sh, compared with check.npz: floats within atol=1e-5, rtol=1e-4,
   spike results exactly. A failure here stops judging.
3. run.sh, timed from the outside, --runs times (30-minute limit each).
4. After the last timed run, each result is scored: right fields and shapes,
   finite values, and at least 90% validation accuracy from the reference free
   inference on the submitted weights. The submitted predictions are only
   checked for format.

Every script runs as `bash <script> <args>` inside the submission folder: a
plain shell, not a login shell, because login startup files are not part of a
submission (on the judging Orin they cost about 0.45 s per run). The judge
puts ~/.local/bin (uv), ~/.cargo/bin and /usr/local/cuda/bin (nvcc) at the
front of PATH instead. On
Windows that bash is Git for Windows', even when WSL's comes first on PATH,
and it still runs as a login shell so Git Bash sets up its own PATH. Scripts get
.npz paths; each input also exists as .txt (same arrays, plain text), and a
script may write its output as .txt at the same path instead of .npz.
Outputs go to artifacts/judge/<name>/. Exits with status 1 unless everything passes.
"""
import argparse
import json
import os
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from contest import load_text, make_model

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "artifacts" / "contest" / "inputs.npz"
CHECK = HERE / "artifacts" / "contest" / "check.npz"
LIMIT = 30 * 60  # seconds, for build.sh and for each run.sh

ATOL, RTOL = 1e-5, 1e-4
ANSWERS = ("spikes", "voltage", "eligibility", "gradient_sum", "small_energy",
           "updated_weight_0", "updated_bias_0", "updated_weight_1", "updated_bias_1",
           "small_counts")
EXACT = ("spikes", "small_counts")
PASS_PERCENT = 90


def load(path):
    """Arrays from an .npz file, or from its plain-text form (.txt)."""
    if Path(path).suffix == ".txt":
        return load_text(path)
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def check_answers(expected, actual):
    """Problems with a check.sh output, one per failing field; empty means pass."""
    problems = []
    for key in ANSWERS:
        if key not in actual:
            problems.append(f"{key}: missing")
            continue
        want, got = np.asarray(expected[key]), np.asarray(actual[key])
        if want.ndim == 0 and got.size == 1:
            got = got.reshape(())
        if got.shape != want.shape:
            problems.append(f"{key}: shape {got.shape}, expected {want.shape}")
            continue
        try:
            if key in EXACT:
                differ = np.count_nonzero(got != want)
                if differ:
                    problems.append(f"{key}: {differ} entries differ; spike results must match exactly")
            elif not np.allclose(got, want, atol=ATOL, rtol=RTOL):
                worst = np.max(np.abs(got.astype(np.float64) - want))
                problems.append(f"{key}: max |difference| {worst:.3e} is outside atol={ATOL}, rtol={RTOL}")
        except (TypeError, ValueError) as error:
            problems.append(f"{key}: cannot compare ({error})")
    return problems


def score_result(inputs, result):
    """Return (correct or None, total, problems) for a run.sh output; empty problems means pass."""
    y_val = inputs["y_val"]
    problems = []
    model = make_model()
    for key, initial in model.state_dict().items():
        value = np.asarray(result.get(key))
        if key not in result:
            problems.append(f"{key}: missing")
        elif value.shape != initial.shape:
            problems.append(f"{key}: shape {value.shape}, expected {initial.shape}")
        elif value.dtype.kind not in "iuf" or not np.isfinite(value).all():
            problems.append(f"{key}: must be finite numbers")
    predictions = np.asarray(result.get("predictions"))
    if "predictions" not in result:
        problems.append("predictions: missing")
    elif predictions.shape != y_val.shape:
        problems.append(f"predictions: shape {predictions.shape}, expected {y_val.shape}")
    elif predictions.dtype.kind not in "iu" or predictions.min() < 0 or predictions.max() > 9:
        problems.append("predictions: must be integer classes 0-9")
    if problems:
        return None, len(y_val), problems
    model.load_state_dict(result)
    correct = int(np.count_nonzero(model.predict(inputs["x_val"]) == y_val))
    if correct * 100 < PASS_PERCENT * len(y_val):
        problems.append(f"accuracy {correct}/{len(y_val)} is below {PASS_PERCENT}%")
    return correct, len(y_val), problems


def find_bash():
    """The bash that runs the scripts, or None if there is no usable one.

    On Windows, the `bash` that PowerShell and cmd find first is usually
    WSL's launcher, which cannot open the C:\\... paths passed to the
    scripts. Use Git for Windows' bash there instead.
    """
    found = shutil.which("bash")
    if os.name != "nt":
        return found
    if found and Path(found).parent.name.lower() not in ("system32", "windowsapps"):
        return found
    roots = [Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git"]
    if shutil.which("git"):
        roots += Path(shutil.which("git")).resolve().parents[:3]
    for root in roots:
        if (root / "bin" / "bash.exe").is_file():
            return str(root / "bin" / "bash.exe")
    return None


BASH = find_bash()


def tee(stream, path):
    """Copy a script's stderr to ours and to path as it arrives."""
    with open(path, "wb") as copy:
        for chunk in iter(lambda: stream.read1(65536), b""):
            copy.write(chunk)
            sys.stderr.buffer.write(chunk)
            sys.stderr.buffer.flush()


def run_script(folder, script, *args, limit=None, log=None):
    """Run `bash script args` in folder. Return (exit status, or None on timeout; seconds).

    With log, the script's stderr is also saved to that file (the results page
    reads phase timings from it); it still shows on the console as usual.
    """
    # Drop the judge's own virtual environment, which `uv run` would otherwise
    # warn about inside every submission that uses its own.
    env = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    login = ["-l"] if os.name == "nt" else []
    if os.name != "nt":
        home = Path.home()
        extra = [str(home / ".local" / "bin"), str(home / ".cargo" / "bin"), "/usr/local/cuda/bin"]
        env["PATH"] = os.pathsep.join(extra + [env.get("PATH", "")])
    start = time.perf_counter()
    process = subprocess.Popen([BASH, *login, script, *map(str, args)], cwd=folder, env=env,
                               start_new_session=True, stderr=subprocess.PIPE if log else None)
    copier = None
    if log:
        copier = threading.Thread(target=tee, args=(process.stderr, log), daemon=True)
        copier.start()
    try:
        status = process.wait(timeout=limit or LIMIT)
    except subprocess.TimeoutExpired:
        if hasattr(os, "killpg"):
            os.killpg(process.pid, signal.SIGKILL)  # the script and everything it started
        else:
            process.kill()
        process.wait()
        status = None
    seconds = time.perf_counter() - start
    if copier:
        copier.join(timeout=2)  # a leftover child may hold stderr open; do not wait for it
    return status, seconds


def failed(script, status):
    if status is None:
        return f"{script} hit the {LIMIT / 60:g}-minute limit"
    return f"{script} exited with status {status}"


def clear_output(path):
    """Remove an earlier output in either form before a script runs."""
    for candidate in (path, path.with_suffix(".txt")):
        candidate.unlink(missing_ok=True)


def read_output(path, script):
    """Load what a script wrote at path (.npz) or at the same path as .txt."""
    found = [p for p in (path, path.with_suffix(".txt")) if p.exists()]
    if not found:
        return None, [f"{script} wrote neither {path.name} nor {path.with_suffix('.txt').name}"]
    if len(found) == 2:
        return None, [f"{script} wrote both {found[0].name} and {found[1].name}; write only one"]
    try:
        return load(found[0]), []
    except Exception as error:  # a broken file is the submission's problem, not a crash
        return None, [f"cannot read {found[0].name}: {error}"]


def show(problems):
    for problem in problems:
        print(f"FAIL  {problem}")


def judge(folder, runs=1, out=None, name=None):
    """Judge one submission folder; print each step and return True if it passes.

    Every outcome, pass or fail, is also written to <out>/judge.json for the
    results page (see site/collect.py).
    """
    folder = Path(folder).resolve()
    name = name or folder.name
    out = Path(out).resolve() if out else HERE / "artifacts" / "judge" / name
    out.mkdir(parents=True, exist_ok=True)
    record = {"name": name, "judged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "host": platform.node(), "runs": runs, "passed": False, "stage": None,
              "build_seconds": None, "seconds": [], "correct": [], "total": None, "median": None,
              "problems": []}

    def finish(stage, problems=()):
        record["stage"], record["problems"] = stage, list(problems)
        record["passed"] = stage == "done"
        show(record["problems"])
        (out / "judge.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        return record["passed"]

    if BASH is None:
        return finish("setup", ["no bash found; on Windows install Git for Windows, or run judge.py inside WSL"])
    missing = [name for name in ("README.md", "check.sh", "run.sh") if not (folder / name).is_file()]
    if missing:
        return finish("setup", [f"missing {name}" for name in missing])

    if (folder / "build.sh").is_file():
        print("== build.sh (untimed)", flush=True)
        status, seconds = run_script(folder, "build.sh")
        if status != 0:
            return finish("build", [failed("build.sh", status)])
        record["build_seconds"] = round(seconds, 3)
        print(f"   done in {seconds:.1f} s")

    print("== check.sh (untimed)", flush=True)
    check_out = out / "check_out.npz"
    clear_output(check_out)
    status, _ = run_script(folder, "check.sh", CHECK, check_out)
    answers, problems = read_output(check_out, "check.sh") if status == 0 else (None, [failed("check.sh", status)])
    problems = problems or check_answers(load(CHECK), answers)
    if problems:
        return finish("check", problems)
    print(f"   all {len(ANSWERS)} fields match")

    # Every run is timed first and scored only after the last one. Scoring
    # runs NumPy, whose OpenBLAS worker threads keep a core busy for a while
    # after a matrix product; scored between runs, they slowed the next timed
    # run of every multi-threaded entry on the Orin (by 12-80 ms).
    timed = []
    for run in range(1, runs + 1):
        print(f"== run.sh, run {run} of {runs} (timed)", flush=True)
        result_path = out / f"result_{run}.npz"
        clear_output(result_path)
        status, seconds = run_script(folder, "run.sh", INPUTS, result_path, log=out / f"run_{run}.stderr.txt")
        result, problems = read_output(result_path, "run.sh") if status == 0 else (None, [failed("run.sh", status)])
        if problems:
            return finish(f"run {run}", problems)
        print(f"   {seconds:.3f} s")
        timed.append((result, seconds))

    inputs = load(INPUTS)
    total = record["total"] = len(inputs["y_val"])
    for run, (result, seconds) in enumerate(timed, start=1):
        correct, _, problems = score_result(inputs, result)
        if correct is not None:
            print(f"   run {run}: validation {correct}/{total} ({correct / total:.2%})")
        if problems:
            return finish(f"run {run}", problems)
        record["seconds"].append(round(seconds, 4))
        record["correct"].append(correct)

    record["median"] = round(statistics.median(record["seconds"]), 4)
    print(f"PASS: median {record['median']:.3f} s over {runs} run(s); outputs in {out}")
    return finish("done")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="submission folder, e.g. submissions/<name>")
    parser.add_argument("--runs", type=int, default=1, help="timed runs of run.sh (judging uses 3)")
    parser.add_argument("--name", help="name for the results (default: the folder name), e.g. to keep a GPU build apart from a CPU build of the same folder")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    passed = judge(args.folder, args.runs, name=args.name)
    # Refresh the results page's data with this judgment (standard library only).
    collect = HERE / "site" / "collect.py"
    if collect.is_file():
        sys.stdout.flush()
        subprocess.run([sys.executable, str(collect)], check=False)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
