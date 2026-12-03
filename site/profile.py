"""Measure where a submission's time goes, for the results page's stage chart.

    python3 site/profile.py submissions/SkyNet                  # CPU code, with samply
    python3 site/profile.py submissions/<name> --nsys           # CUDA code, with Nsight Systems
    PCSNN_DEVICE=gpu python3 site/profile.py <folder> --name <name>

The result goes into site/stages.json under --name (default: the folder name);
collect.py then attaches it to that submission's results. This is one extra run
of run.sh, separate from judging; it does not change any timing.

CPU (default): copies the folder to a temporary directory, builds the copy with
debug information added (gcc/cc/g++/c++/clang/clang++ on PATH wrapped to add
-g, CFLAGS and CXXFLAGS += -g, CARGO_PROFILE_RELEASE_DEBUG=true; the
submission's own optimization flags stay),
and records one run with samply. Every sample in the submission's own
executables is resolved with llvm-symbolizer, or addr2line where that is
missing, inlined frames included. The innermost frame is tried against the
rules for this name in site/stage-map.json, then the frames around it; the
first rule that matches gives the stage. Unmatched code of the submission
counts as "other", other libraries and the kernel as "system". Values are CPU
seconds of all threads. Needs samply on PATH and kernel.perf_event_paranoid
at 1 or lower (sudo sysctl kernel.perf_event_paranoid=1).

CUDA (--nsys): records one run with Nsight Systems and adds up each kernel's GPU
time by the rules' "kernel" patterns (regular expressions searched in the
kernel name); values are GPU seconds. It also stores "gpu_startup": the time
spent in CUDA calls up to and including the first kernel launch (context
creation, allocations, copies, module loading). The page draws that apart from
the rest of the wall time.

Only the standard library is used, so the judging machine's system Python works.
"""
import argparse
import csv
import gzip
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

SITE = Path(__file__).resolve().parent
ROOT = SITE.parent
INPUTS = ROOT / "artifacts" / "contest" / "inputs.npz"
LIMIT = 30 * 60


def script_env(extra=None):
    """The environment judge.py gives scripts, plus extra variables."""
    env = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    home = Path.home()
    env["PATH"] = os.pathsep.join([str(home / ".local" / "bin"), str(home / ".cargo" / "bin"),
                                   "/usr/local/cuda/bin", env.get("PATH", "")])
    env.update(extra or {})
    return env


def run(cmd, cwd, env, what):
    done = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=LIMIT)
    if done.returncode != 0:
        sys.exit(f"{what} failed (status {done.returncode}):\n{(done.stdout + done.stderr)[-3000:]}")
    return done


def prepare(folder, work, debug):
    """Copy the submission and build the copy (with debug information for samply)."""
    copy = work / folder.name
    shutil.copytree(folder, copy, ignore=shutil.ignore_patterns("target", ".venv", "__pycache__"))
    extra = {}
    if debug:
        extra = {"CFLAGS": f"{os.environ.get('CFLAGS', '')} -g".strip(),
                 "CXXFLAGS": f"{os.environ.get('CXXFLAGS', '')} -g".strip(),
                 "CARGO_PROFILE_RELEASE_DEBUG": "true"}
        # C and C++ builds get -g from wrappers around the compilers on PATH,
        # which also covers a build.sh that names its compiler outright (CC=gcc).
        # CC itself is left alone: CC="gcc -g" breaks a build.sh that runs "$CC".
        shims, path = work / "debug-cc", script_env()["PATH"]
        shims.mkdir()
        for name in ("gcc", "cc", "g++", "c++", "clang", "clang++"):
            real = shutil.which(name, path=path)
            if real:
                (shims / name).write_text(f'#!/bin/sh\nexec "{real}" -g "$@"\n')
                (shims / name).chmod(0o755)
        extra["PATH"] = f"{shims}{os.pathsep}{path}"
    env = script_env(extra)
    if (copy / "build.sh").is_file():
        print("building a copy" + (" with debug information" if debug else "") + " ...", flush=True)
        run(["bash", "build.sh"], copy, env, "build.sh")
    return copy, script_env()


# ---- rules ---------------------------------------------------------------------------------

def clean(name):
    """pcsnn::Model::train_batch::{{closure}} -> Model::train_batch; C names stay as they are."""
    parts = [p for p in name.split("::")
             if p and not re.fullmatch(r"\{\{closure\}\}|\{closure#\d+\}|closure\$\d+|impl\$\d+", p)]
    if len(parts) > 1 and parts[0].isidentifier() and parts[0].islower():
        parts = parts[1:]  # drop the crate name
    return "::".join(parts)


def stage_of_frame(rules, function, file, line):
    name = clean(function)
    for rule in rules:
        target = rule.get("function")
        if not target or not (name == target or name.endswith("::" + target)):
            continue
        if "lines" in rule and not (line and rule["lines"][0] <= line <= rule["lines"][1]):
            continue
        if "file" in rule and not (file or "").endswith(rule["file"]):
            continue
        return rule["stage"]
    return None


# ---- CPU: samply -----------------------------------------------------------------------------

def symbolize(exe, addresses):
    """{address: [(function, file, line), ...]}, innermost inlined frame first."""
    text = "\n".join(map(hex, addresses))
    if shutil.which("llvm-symbolizer"):
        out = subprocess.run(["llvm-symbolizer", f"--obj={exe}", "--inlining", "--output-style=JSON"],
                             input=text, capture_output=True, text=True, check=True).stdout.splitlines()
        return {a: [(f.get("FunctionName", "??"), f.get("FileName", ""), f.get("Line", 0))
                    for f in json.loads(line).get("Symbol", [])] for a, line in zip(addresses, out)}
    out = subprocess.run(["addr2line", "-e", str(exe), "-a", "-f", "-i", "-C"],
                         input=text, capture_output=True, text=True, check=True).stdout.splitlines()
    frames, current, i = {}, None, 0
    while i < len(out):
        if re.fullmatch(r"0x[0-9a-fA-F]+", out[i]):
            current = int(out[i], 16)
            frames[current] = []
            i += 1
            continue
        place = out[i + 1] if i + 1 < len(out) else "??:0"
        file, _, rest = place.rpartition(":")
        number = re.match(r"\d+", rest)
        frames[current].append((out[i], file, int(number.group()) if number else 0))
        i += 2
    return frames


def profile_cpu(copy, env, out, rules):
    raw = out / "profile.json.gz"
    run(["samply", "record", "--save-only", "--rate", "4000", "-o", str(raw), "--",
         "bash", "run.sh", str(INPUTS), str(out / "result.npz")], copy, env, "samply record")
    data = json.load(gzip.open(raw))
    libs = data["libs"]
    ours = {i for i, lib in enumerate(libs)
            if lib.get("path") and Path(lib["path"]).resolve().is_relative_to(copy.resolve())}
    per_address, system = Counter(), 0.0
    for thread in data["threads"]:
        samples = thread["samples"]
        if not samples.get("length"):
            continue
        stacks, frames, funcs, resources = (thread[k] for k in ("stackTable", "frameTable", "funcTable", "resourceTable"))
        cpu = samples.get("threadCPUDelta")
        for i, stack in enumerate(samples["stack"]):
            if stack is None:
                continue
            # CPU time of this sample in microseconds when samply has it, else one interval.
            seconds = (cpu[i] or 0) / 1e6 if cpu else data["meta"]["interval"] / 1000
            frame = stacks["frame"][stack]
            resource = funcs["resource"][frames["func"][frame]]
            lib = resources["lib"][resource] if resource is not None and resource >= 0 else None
            if lib in ours:
                per_address[(libs[lib]["path"], frames["address"][frame])] += seconds
            else:
                system += seconds
    totals, detail = Counter({"system": system}), Counter()
    by_exe = defaultdict(list)
    for exe, address in per_address:
        by_exe[exe].append(address)
    for exe, addresses in by_exe.items():
        resolved = symbolize(exe, addresses)
        for address in addresses:
            chain = resolved.get(address) or [("??", "", 0)]
            stage = next((s for s in (stage_of_frame(rules, *f) for f in chain) if s), "other")
            seconds = per_address[(exe, address)]
            totals[stage] += seconds
            function, file, line = chain[0]
            detail[(stage, clean(function), Path(file).name, line)] += seconds
    return {"unit": "cpu", "seconds": totals}, detail


# ---- CUDA: Nsight Systems --------------------------------------------------------------------

def nsys_report(report_file, name):
    # --force-export: the first call exports a SQLite file that later calls would refuse to reuse.
    out = subprocess.run(["nsys", "stats", "--force-export=true", "--report", name, "--format", "csv",
                          "--output", "-", str(report_file)],
                         capture_output=True, text=True, check=True).stdout.splitlines()
    start = next((i for i, line in enumerate(out) if line.startswith(("Time (%)", "Start (ns)"))), None)
    return list(csv.DictReader(out[start:])) if start is not None else []


def profile_cuda(copy, env, out, rules):
    report = out / "profile"
    # --cuda-graph-trace=node: kernels replayed from a CUDA Graph are traced one by
    # one; by default a whole graph launch is one record with no kernel names.
    run(["nsys", "profile", "--trace=cuda", "--cuda-graph-trace=node", "--sample=none", "--cpuctxsw=none",
         "--force-overwrite=true", "-o", str(report), "bash", "run.sh", str(INPUTS), str(out / "result.npz")],
        copy, env, "nsys profile")
    report_file = report.with_suffix(".nsys-rep")
    totals, detail = Counter(), Counter()
    for row in nsys_report(report_file, "cuda_gpu_kern_sum"):
        name, seconds = row["Name"], float(row["Total Time (ns)"]) / 1e9
        stage = next((r["stage"] for r in rules if r.get("kernel") and re.search(r["kernel"], name)), "other")
        totals[stage] += seconds
        detail[(stage, name, "", 0)] += seconds
    startup = 0.0
    for row in sorted(nsys_report(report_file, "cuda_api_trace"), key=lambda r: int(r["Start (ns)"])):
        startup += int(row["Duration (ns)"]) / 1e9
        if "LaunchKernel" in row["Name"]:
            break
    return {"unit": "gpu", "seconds": totals, "gpu_startup": round(startup, 4)}, detail


# ---- main ------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="submission folder")
    parser.add_argument("--name", help="name in stages.json and stage-map.json (default: the folder name)")
    parser.add_argument("--nsys", action="store_true", help="CUDA: GPU time per kernel with Nsight Systems")
    parser.add_argument("--keep", action="store_true", help="keep the temporary copy and the raw profile")
    args = parser.parse_args()
    folder = args.folder.resolve()
    name = args.name or folder.name
    # Find tools where judge.py finds them (~/.local/bin, ~/.cargo/bin, CUDA), even
    # from a non-login SSH shell whose PATH lacks those folders.
    os.environ["PATH"] = script_env()["PATH"]
    tool = "nsys" if args.nsys else "samply"
    if not shutil.which(tool):
        sys.exit(f"{tool} is not on PATH")
    rule_file = SITE / "stage-map.json"
    rules = json.loads(rule_file.read_text(encoding="utf-8")).get(name, []) if rule_file.exists() else []
    if not rules:
        print(f"note: no rules for {name} in {rule_file.name}; everything of its own counts as 'other'")

    work = Path(tempfile.mkdtemp(prefix="pcsnn-profile-"))
    try:
        copy, env = prepare(folder, work, debug=not args.nsys)
        print(f"recording one run with {tool} ...", flush=True)
        result, detail = (profile_cuda if args.nsys else profile_cpu)(copy, env, work, rules)
    finally:
        if args.keep:
            print(f"kept {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)

    total = sum(result["seconds"].values())
    unit = "GPU" if result["unit"] == "gpu" else "CPU"
    print(f"\n{unit} seconds by stage ({total:.3f} s in all):")
    for stage, seconds in result["seconds"].most_common():
        print(f"  {stage:12s} {seconds:8.3f} s  {100 * seconds / total:5.1f}%")
    if "gpu_startup" in result:
        print(f"  CUDA start-up (calls up to the first kernel launch): {result['gpu_startup']:.3f} s")
    print("\nwhere it goes (innermost function and line, top 15):")
    for (stage, function, file, line), seconds in detail.most_common(15):
        place = f"{file}:{line}" if file else ""
        print(f"  {seconds:7.3f} s  {stage:12s} {function} {place}")

    stages_file = SITE / "stages.json"
    stages = json.loads(stages_file.read_text(encoding="utf-8")) if stages_file.exists() else {}
    entry = {"source": f"{'Nsight Systems' if args.nsys else 'samply'}，{platform.node()}，另外跑一次",
             "unit": result["unit"], "seconds": {k: round(v, 4) for k, v in result["seconds"].items() if v > 0}}
    if "gpu_startup" in result:
        entry["gpu_startup"] = result["gpu_startup"]
    stages[name] = entry
    stages_file.write_text(json.dumps(stages, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"\nwrote {name} into {stages_file}")


if __name__ == "__main__":
    main()
