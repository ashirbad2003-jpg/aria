#!/usr/bin/env python3
"""
Runs the labelled command set under all three acoustic conditions and
reports the numbers the paper needs.

Two accuracies are reported side by side on purpose:

  intent accuracy     — did we recover the right intents?
  execution accuracy  — did the right rows come out?

Where they disagree you get a SILENT FAILURE: the system reported
success, the intents looked right, and the table was wrong. That count
is the argument for contribution 2, so it is printed separately rather
than folded into one headline number.

Also reported: false escalations (the router sent something to Tier B
that Tier A would in fact have got right) — the cost side of routing.
"""
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from aria.asr_sim import degrade
from aria.executor import Context, ExecutionError, run_plan
from aria.handlers import HANDLERS
from aria.nlp_engine import parse
from aria.pipeline import Pipeline
from aria.scoring import check_execution

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data", "employees.csv")
CASES = os.path.join(HERE, "test_commands.json")
CONDITIONS = ["clean", "noisy", "very_noisy"]


def tier_a_would_succeed(df, heard, case):
    """Force Tier A and see what actually happens — used to detect false
    escalations (router said B, Tier A would have been right)."""
    parsed = parse(heard)
    if not parsed.intents:
        return case["expect_no_parse"]
    ctx = Context(df_full=df)
    try:
        log = run_plan(ctx, parsed.intents, parsed.entities, HANDLERS)
    except ExecutionError:
        return False
    if set(parsed.intents) != set(case["expected_intents"]):
        return False
    ok, _ = check_execution(log, case["expected_execution"])
    return ok


def main():
    cases = json.load(open(CASES))
    df = pd.read_csv(DATA)

    per_condition = {}
    all_rows = []
    latencies = []

    for cond in CONDITIONS:
        pipe = Pipeline(DATA)
        n = len(cases)
        intent_ok = exec_ok = silent = false_esc = refused_ok = 0
        n_refuse = sum(1 for c in cases if c["expect_no_parse"])

        for case in cases:
            pipe.reset()
            heard = degrade(case["text"], cond)
            r = pipe.handle(heard, condition=cond)
            latencies.append(r.latency_ms)

            i_ok = set(r.intents) == set(case["expected_intents"])
            if case["expect_no_parse"]:
                i_ok = (r.tier == "NO_PARSE")
                refused_ok += int(i_ok)

            e_ok, problems = (True, [])
            if r.tier == "A":
                e_ok, problems = check_execution(r.log, case["expected_execution"])
            elif case["expect_no_parse"]:
                e_ok = (r.tier == "NO_PARSE")
            else:
                e_ok = False   # escalated to a Tier B that isn't wired up

            intent_ok += int(i_ok)
            exec_ok += int(e_ok)

            # Silent failure: looked fine at the intent level, wrong data.
            is_silent = (r.tier == "A" and r.ok and i_ok and not e_ok)
            silent += int(is_silent)

            # False escalation: router said B, Tier A would have been right.
            is_false_esc = (r.tier == "B" and tier_a_would_succeed(df, heard, case))
            false_esc += int(is_false_esc)

            all_rows.append({
                "condition": cond, "said": case["text"], "heard": heard,
                "tier": r.tier, "confidence": r.confidence,
                "intent_ok": i_ok, "execution_ok": e_ok,
                "silent_failure": is_silent, "false_escalation": is_false_esc,
                "problems": problems, "latency_ms": r.latency_ms,
            })

        per_condition[cond] = {
            "intent_accuracy": intent_ok / n,
            "execution_accuracy": exec_ok / n,
            "silent_failures": silent,
            "false_escalations": false_esc,
            "correct_refusals": f"{refused_ok}/{n_refuse}",
        }

    print(f"{'condition':<12} {'intent acc':>11} {'exec acc':>10} "
          f"{'silent fail':>12} {'false esc':>10} {'refusals':>10}")
    print("-" * 70)
    for cond, m in per_condition.items():
        print(f"{cond:<12} {m['intent_accuracy']:>10.1%} {m['execution_accuracy']:>10.1%} "
              f"{m['silent_failures']:>12} {m['false_escalations']:>10} "
              f"{m['correct_refusals']:>10}")

    print(f"\nLatency (ms) across all {len(latencies)} runs: "
          f"mean={statistics.mean(latencies):.2f}  "
          f"min={min(latencies):.2f}  max={max(latencies):.2f}")

    silent_rows = [r for r in all_rows if r["silent_failure"]]
    if silent_rows:
        print(f"\nSilent failures — reported success, produced wrong data ({len(silent_rows)}):")
        for r in silent_rows:
            print(f"  [{r['condition']}] said: {r['said']}")
            print(f"              heard: {r['heard']}")
            for p in r["problems"]:
                print(f"              -> {p}")

    out = os.path.join(HERE, "results.json")
    with open(out, "w") as f:
        json.dump({"per_condition": per_condition,
                    "latency_ms": {"mean": statistics.mean(latencies),
                                   "min": min(latencies), "max": max(latencies)},
                    "rows": all_rows}, f, indent=2)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
