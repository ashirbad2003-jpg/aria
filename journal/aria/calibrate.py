#!/usr/bin/env python3
"""
Trains the routing policy on EXECUTION OUTCOMES (contribution 2).

Procedure:
  1. Take every labelled command, under every acoustic condition
     (clean / noisy / very_noisy). That is the feature side.
  2. Force each one down Tier A regardless of what the router thinks,
     and check the resulting table against the independently computed
     ground truth. Did Tier A actually produce the right answer? That
     boolean is the label.
  3. Fit logistic regression on (features -> Tier A succeeded).
  4. Fit isotonic regression on top, so the score reads as a real
     probability rather than an arbitrary number.
  5. Save to data/router_model.json for router.py to pick up.

The label is deliberately NOT "did the reply sound right". It is "were
the rows correct". That is the whole argument of contribution 2, and it
is why this file exists rather than a hand-tuned threshold.
"""

import json
import os
import sys

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from aria.asr_sim import degrade, simulate            # noqa: E402
from aria.executor import Context, ExecutionError, run_plan   # noqa: E402
from aria.handlers import HANDLERS                    # noqa: E402
from aria.nlp_engine import parse                     # noqa: E402
from aria.router import FEATURE_ORDER, build_features, MODEL_PATH  # noqa: E402

import pandas as pd                                   # noqa: E402

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data", "employees.csv")
CASES = os.path.join(HERE, "..", "tests", "test_commands.json")
CONDITIONS = ["clean", "noisy", "very_noisy"]


def check_execution(log, expected: dict) -> bool:
    """Did the run produce the expected values? Compares against ground
    truth computed independently in tests/build_ground_truth.py."""
    if not expected:
        return True
    seen = {}
    for step in log:
        intent, detail = step["intent"], step["detail"]
        if isinstance(detail, dict):
            for k, v in detail.items():
                seen[f"{intent}.{k}"] = v
    for key, want in expected.items():
        if key not in seen:
            return False
        got = seen[key]
        if isinstance(want, float) and isinstance(got, (int, float)):
            if abs(float(got) - want) > 0.011:
                return False
        elif got != want:
            return False
    return True


def main():
    df = pd.read_csv(DATA)
    cases = json.load(open(CASES))

    X, y = [], []
    n_pos = n_neg = 0

    for case in cases:
        for cond in CONDITIONS:
            heard = degrade(case["text"], cond)
            parsed = parse(heard)
            ac = simulate(case["text"], cond).as_features()
            feats = build_features(parsed, ac)

            # Force Tier A and see whether it actually gets it right.
            ctx = Context(df_full=df)
            success = False
            if parsed.intents:
                try:
                    log = run_plan(ctx, parsed.intents, parsed.entities, HANDLERS)
                    intents_ok = set(parsed.intents) == set(case["expected_intents"])
                    success = intents_ok and check_execution(log, case["expected_execution"])
                except ExecutionError:
                    success = False
            # A command that should be refused counts as a Tier A success
            # only if Tier A correctly produced nothing.
            if case["expect_no_parse"]:
                success = not parsed.intents

            X.append([feats[k] for k in FEATURE_ORDER])
            y.append(int(success))
            n_pos += int(success)
            n_neg += int(not success)

    X = np.array(X, dtype=float)
    y = np.array(y, dtype=int)

    print(f"training examples: {len(y)}  (Tier A succeeded {n_pos}, failed {n_neg})")
    if n_pos == 0 or n_neg == 0:
        print("WARNING: only one outcome class present — the fit will be degenerate.")

    lr = LogisticRegression(max_iter=2000, C=1.0)
    lr.fit(X, y)
    raw = lr.predict_proba(X)[:, 1]

    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(raw, y)

    grid = np.linspace(0.0, 1.0, 51)
    blob = {
        "weights": {k: float(w) for k, w in zip(FEATURE_ORDER, lr.coef_[0])},
        "bias": float(lr.intercept_[0]),
        "isotonic_x": [float(v) for v in grid],
        "isotonic_y": [float(v) for v in iso.predict(grid)],
        "n_train": int(len(y)),
        "n_success": int(n_pos),
        "trained_on": "execution outcomes (row-level ground truth), simulated acoustics",
    }

    out = os.path.abspath(MODEL_PATH)
    with open(out, "w") as f:
        json.dump(blob, f, indent=2)

    print("\nlearned weights (positive = raises P(Tier A succeeds)):")
    for k, w in sorted(blob["weights"].items(), key=lambda kv: -abs(kv[1])):
        print(f"  {k:<18} {w:+.3f}")
    print(f"\ntraining accuracy: {lr.score(X, y):.1%}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
