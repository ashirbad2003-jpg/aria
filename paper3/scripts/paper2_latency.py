"""Paper 2 parse+route latency on this machine: 69 trials (23 commands x 3
simulated conditions), after a warm-up pass, repeated 5 times.

The Paper 2 pipeline latency covers simulate -> parse -> route -> Tier A
execute (Pipeline.handle). Writes results/checks/paper2_repro/latency.json.
"""
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aria.asr_sim import degrade  # noqa: E402
from aria.pipeline import Pipeline  # noqa: E402
from scripts.power_state import power_state  # noqa: E402

DATA = ROOT / "data" / "employees.csv"
CASES = json.loads((ROOT / "tests" / "test_commands.json").read_text())
CONDITIONS = ["clean", "noisy", "very_noisy"]
REPEATS = 5


def one_pass(pipe):
    lat = []
    for cond in CONDITIONS:
        for case in CASES:
            pipe.reset()
            r = pipe.handle(degrade(case["text"], cond), condition=cond)
            lat.append(r.latency_ms)
    return lat


def main():
    pipe = Pipeline(str(DATA))
    one_pass(pipe)  # warm-up: spaCy and pandas first-call costs
    runs = []
    for _ in range(REPEATS):
        lat = one_pass(pipe)
        runs.append({"mean_ms": round(statistics.mean(lat), 3),
                     "p50_ms": round(float(np.percentile(lat, 50)), 3),
                     "p95_ms": round(float(np.percentile(lat, 95)), 3)})
    out = {"n_trials_per_run": len(CASES) * len(CONDITIONS), "repeats": REPEATS,
           "warmup": True, "runs": runs,
           "mean_of_means_ms": round(statistics.mean(r["mean_ms"] for r in runs), 3),
           "mean_of_p95_ms": round(statistics.mean(r["p95_ms"] for r in runs), 3),
           "paper2_reported": {"mean_ms": 7.5, "p95_ms": 10.6},
           "power": power_state(),
           "written": datetime.now().isoformat(timespec="seconds")}
    path = ROOT / "results" / "checks" / "paper2_repro" / "latency.json"
    history = ROOT / "results" / "checks" / "paper2_repro" / "latency_history.jsonl"
    path.write_text(json.dumps(out, indent=2))
    with open(history, "a") as fh:
        fh.write(json.dumps(out) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
