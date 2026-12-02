"""Try the build variants on this machine and keep the fastest correct one.

Run from the project root, on the machine that will judge (the Orin):

    uv run --offline python submissions/pan-jia-cheng/tune_orin.py [--backward]

Each variant (compiler, extra flags, optional NEON tricks, sample
interleaving, thread pinning, thread count) is compiled into a temporary
folder, checked against check.npz with judge.py's comparison and scored with
judge.py's free inference; variants that fail are dropped. Runs are timed the
way judge.py sees them: right before each run the reference free inference
scores the previous result, as the judge does between its runs (on the Orin
NumPy's BLAS threads can still be busy then). A quick round with 3 runs per
variant picks the 6 best, which then get 11 runs each. The winner goes to
build.conf, which build.sh reads; delete build.conf to go back to the
defaults. --backward also tries the backward-pass gradient (PCSNN_BACKWARD=1,
allowed by docs/contest.md); without it the step-by-step eligibility is kept.
judge.py never runs this file.
"""
import itertools
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import judge  # noqa: E402

INPUTS = ROOT / "artifacts" / "contest" / "inputs.npz"
CHECK = ROOT / "artifacts" / "contest" / "check.npz"
BASE_FLAGS = ["-O3", "-std=gnu11", "-pthread", "-ffinite-math-only", "-fno-signed-zeros"]


def build(cc, extra, out):
    arch = "-mcpu=native" if platform.machine() in ("aarch64", "arm64") else "-march=native"
    cmd = [cc, *BASE_FLAGS, *extra.split(), arch, "-o", str(out), str(HERE / "main.c"), "-lm"]
    return subprocess.run(cmd, capture_output=True, text=True).returncode == 0


def timed_runs(binary, env, runs, inputs, scratch):
    """Wall times like judge.py: score the previous result, then time one run."""
    result = scratch / "result.npz"
    times = []
    for _ in range(runs):
        if result.exists():
            judge.score_result(inputs, judge.load(result))
        start = time.perf_counter()
        subprocess.run([str(binary), "run", str(INPUTS), str(result)], env=env, check=True)
        times.append(time.perf_counter() - start)
    return times, judge.score_result(inputs, judge.load(result))


def main():
    backward = "--backward" in sys.argv[1:]
    arm = platform.machine() in ("aarch64", "arm64")
    compilers = [cc for cc in ("gcc", "clang") if shutil.which(cc)]
    flag_sets = ["", "-funroll-loops"]
    tricks = ["", "-DPCSNN_RECIP=1"] + (["-DPCSNN_NEON_BITS=1", "-DPCSNN_RECIP=1 -DPCSNN_NEON_BITS=1"] if arm else [])
    interleave = [2, 1]
    modes = [0, 1] if backward else [0]
    ncpu = len(os.sched_getaffinity(0))
    threads = sorted({t for t in (ncpu, ncpu - 1) if t >= 1}, reverse=True)
    pinning = [1, 0]
    expected_check = judge.load(CHECK)
    inputs = judge.load(INPUTS)
    total = len(inputs["y_val"])
    print(f"compilers {compilers}, threads {threads}, pinning {pinning}, backward {modes}")
    candidates = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for n, (cc, flags, trick, il, bw) in enumerate(itertools.product(compilers, flag_sets, tricks, interleave, modes)):
            extra = " ".join(x for x in (flags, trick, f"-DPCSNN_INTERLEAVE={il}", f"-DPCSNN_BACKWARD={bw}") if x)
            binary = tmp / f"pcsnn{n}"
            if not build(cc, extra, binary):
                print(f"{cc:5s} {extra:60s} build failed")
                continue
            out = tmp / "check_out.npz"
            ok = subprocess.run([str(binary), "check", str(CHECK), str(out)]).returncode == 0
            problems = judge.check_answers(expected_check, judge.load(out)) if ok else ["check crashed"]
            if problems:
                print(f"{cc:5s} {extra:60s} CHECK FAILED: {problems[0]}")
                continue
            for nt, pin in itertools.product(threads, pinning):
                env = {**os.environ, "PCSNN_THREADS": str(nt), "PCSNN_NOPIN": str(1 - pin)}
                times, (correct, _, problems) = timed_runs(binary, env, 3, inputs, tmp)
                label = f"{extra} -DPCSNN_PIN={pin} -DPCSNN_MAX_THREADS={nt}"
                status = "ok" if not problems else "FAIL " + problems[0]
                print(f"{cc:5s} {label:85s} median {statistics.median(times) * 1e3:7.1f} ms  val {correct}/{total}  {status}", flush=True)
                if not problems:
                    candidates.append((statistics.median(times), cc, label, binary, env))
        if not candidates:
            sys.exit("no variant passed; build.conf left unchanged")
        candidates.sort(key=lambda c: c[0])
        print("\nfinal round, 11 runs each:")
        final = []
        for _, cc, label, binary, env in candidates[:6]:
            times, (correct, _, _) = timed_runs(binary, env, 11, inputs, tmp)
            final.append((statistics.median(times), cc, label, correct))
            print(f"{cc:5s} {label:85s} median {statistics.median(times) * 1e3:7.1f} ms  val {correct}/{total}", flush=True)
    final.sort()
    median, cc, label, correct = final[0]
    print(f"\nfastest: {cc} {label}: {median * 1e3:.1f} ms, val {correct}/{total}")
    (HERE / "build.conf").write_text(
        "# written by tune_orin.py on " + platform.node() + "; read by build.sh\n"
        f'CC="{cc}"\nEXTRA="{label}"\n')
    print(f"wrote {HERE / 'build.conf'}; now run: uv run --offline python judge.py submissions/{HERE.name} --runs 3")


if __name__ == "__main__":
    main()
