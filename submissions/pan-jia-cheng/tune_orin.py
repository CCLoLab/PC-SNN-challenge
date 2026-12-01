"""Try the build variants on this machine and keep the fastest correct one.

Run from the project root, on the machine that will judge (the Orin):

    uv run --offline python submissions/pan-jia-cheng/tune_orin.py

For every compiler found (gcc, clang), extra flags, the optional NEON tricks
(reciprocal estimate, add-across), sample interleaving and thread count it compiles main.c into a temporary folder, checks it against
check.npz with judge.py's comparison, times run 5 times (wall clock, process
start included) and scores the result with judge.py's free inference.
Variants that fail the check or the 90% threshold are dropped. The winner is
written to build.conf, which build.sh reads; delete build.conf to go back to
the defaults. Not part of judging; judge.py never runs this file.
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
RUNS = 5


def build(cc, extra, out):
    arch = "-mcpu=native" if platform.machine() in ("aarch64", "arm64") else "-march=native"
    cmd = [cc, "-O3", "-std=gnu11", "-pthread", *extra.split(), arch, "-o", str(out), str(HERE / "main.c"), "-lm"]
    return subprocess.run(cmd, capture_output=True, text=True).returncode == 0


def main():
    compilers = [cc for cc in ("gcc", "clang") if shutil.which(cc)]
    flag_sets = ["", "-funroll-loops"]
    interleave = [2, 1]
    pinning = [1]  # unpinned threads can stall badly if another program takes a core
    arm = platform.machine() in ("aarch64", "arm64")
    tricks = ["", "-DPCSNN_RECIP=1", "-DPCSNN_RECIP=1 -DPCSNN_NEON_BITS=1"] + (["-DPCSNN_NEON_BITS=1"] if arm else [])
    ncpu = len(os.sched_getaffinity(0))
    threads = sorted({t for t in (ncpu, ncpu - 1, ncpu - 2, 8) if 1 <= t <= max(ncpu, 1)}, reverse=True)
    expected_check = judge.load(CHECK)
    inputs = judge.load(INPUTS)
    total = len(inputs["y_val"])
    print(f"compilers {compilers}, threads {threads}, {RUNS} timed runs each")
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for cc, flags, il, pin, trick in itertools.product(compilers, flag_sets, interleave, pinning, tricks):
            extra = f"{flags} {trick} -DPCSNN_INTERLEAVE={il} -DPCSNN_PIN={pin}".replace("  ", " ").strip()
            binary = tmp / "pcsnn"
            if not build(cc, extra, binary):
                print(f"{cc:5s} {extra:40s} build failed")
                continue
            out = tmp / "check_out.npz"
            ok = subprocess.run([str(binary), "check", str(CHECK), str(out)]).returncode == 0
            problems = judge.check_answers(expected_check, judge.load(out)) if ok else ["check crashed"]
            if problems:
                print(f"{cc:5s} {extra:40s} CHECK FAILED: {problems[0]}")
                continue
            for nt in threads:
                env = {**os.environ, "PCSNN_THREADS": str(nt)}
                result = tmp / "result.npz"
                times = []
                for _ in range(RUNS):
                    start = time.perf_counter()
                    subprocess.run([str(binary), "run", str(INPUTS), str(result)], env=env, check=True)
                    times.append(time.perf_counter() - start)
                correct, _, problems = judge.score_result(inputs, judge.load(result))
                median = statistics.median(times)
                status = "ok" if not problems else "FAIL " + problems[0]
                print(f"{cc:5s} {extra:40s} threads {nt}: median {median * 1e3:7.1f} ms  "
                      f"min {min(times) * 1e3:7.1f}  val {correct}/{total}  {status}")
                if not problems:
                    results.append((median, cc, f"{extra} -DPCSNN_MAX_THREADS={nt}", correct))
    if not results:
        sys.exit("no variant passed; build.conf left unchanged")
    results.sort()
    median, cc, extra, correct = results[0]
    print(f"\nfastest: {cc} {extra}: {median * 1e3:.1f} ms, val {correct}/{total}")
    (HERE / "build.conf").write_text(
        "# written by tune_orin.py on " + platform.node() + "; read by build.sh\n"
        f'CC="{cc}"\nEXTRA="{extra}"\n')
    print(f"wrote {HERE / 'build.conf'}; now run: uv run --offline python judge.py submissions/{HERE.name} --runs 3")


if __name__ == "__main__":
    main()
