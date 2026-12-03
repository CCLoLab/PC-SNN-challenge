"""Collect judge records into site/results.json for the results page.

    python3 site/collect.py                 # artifacts/judge/*/judge.json -> site/results.json
    python3 site/collect.py --out other.json

judge.py writes artifacts/judge/<name>/judge.json for every submission it
judges, pass or fail; this script gathers the latest record of each. Stage
times are optional: if site/stages.json exists, each entry in it is attached
to the result of the same name:

    {"SkyNet": {"source": "samply，lablcc-desktop，另外跑一次", "unit": "cpu",
                "seconds": {"eligibility": 0.31, "if": 0.12, "charge": 0.20, "errors": 0.09,
                            "system": 0.05, "wait": 0.30, "other": 0.01}}}

site/profile.py writes these (unit "cpu" or, for CUDA, "gpu" plus
"gpu_startup"). Stage ids are the ones in site/entries.json.

GPU start-up is read from the timed runs themselves: judge.py keeps each
run's stderr in run_<n>.stderr.txt, and a submission that prints lines like
`device done at 123.4ms` (the organizer's wgpu version does with
PCSNN_GPU_INFO=1) gets "phases" from the run whose time is the median:
"device" (GPU instance, adapter and device), "setup" (buffers and shader
pipelines) and "training", in seconds. The page draws device + setup as GPU
start-up, apart from the rest of the run.

Only the standard library is used, so the judging machine's system Python is enough.
"""
import argparse
import json
import platform
import re
from datetime import datetime, timezone
from pathlib import Path

SITE = Path(__file__).resolve().parent
ROOT = SITE.parent

# "<phase> done at <Rust Duration>", e.g. "device done at 182.3ms"; times count
# from the start of GPU setup inside the program.
PHASE = re.compile(r"^(?P<name>.+?) done at (?P<value>[0-9.]+)(?P<unit>ns|µs|us|ms|s)$")
UNITS = {"ns": 1e-9, "µs": 1e-6, "us": 1e-6, "ms": 1e-3, "s": 1.0}


def phases(folder, record):
    """GPU phase times of the median run, or None if the run printed none."""
    runs = record.get("seconds") or []
    if not runs or record.get("median") is None:
        return None
    run = min(range(len(runs)), key=lambda i: abs(runs[i] - record["median"])) + 1
    log = folder / f"run_{run}.stderr.txt"
    if not log.exists():
        return None
    marks = {}
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        match = PHASE.match(line.strip())
        if match:
            marks[match["name"]] = float(match["value"]) * UNITS[match["unit"]]
    if "device" not in marks or "buffers and pipelines" not in marks:
        return None
    found = {"run": run, "wall": runs[run - 1], "device": round(marks["device"], 4),
             "setup": round(marks["buffers and pipelines"] - marks["device"], 4)}
    if "training" in marks:
        found["training"] = round(marks["training"] - marks["buffers and pipelines"], 4)
    return found


def collect(judge_dir, stages_path):
    stages = json.loads(stages_path.read_text(encoding="utf-8")) if stages_path.exists() else {}
    results = []
    for path in sorted(judge_dir.glob("*/judge.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("name") in stages:
            record["stages"] = stages[record["name"]]
        found = phases(path.parent, record)
        if found:
            record["phases"] = found
        results.append(record)
    return {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "host": platform.node(), "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge-dir", type=Path, default=ROOT / "artifacts" / "judge")
    parser.add_argument("--stages", type=Path, default=SITE / "stages.json")
    parser.add_argument("--out", type=Path, default=SITE / "results.json")
    args = parser.parse_args()
    data = collect(args.judge_dir, args.stages)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(args.out)  # never leave a half-written file for the page to fetch
    passed = sum(r.get("passed", False) for r in data["results"])
    print(f"wrote {args.out}: {len(data['results'])} results, {passed} passed")


if __name__ == "__main__":
    main()
