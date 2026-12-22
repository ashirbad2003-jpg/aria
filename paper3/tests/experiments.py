#!/usr/bin/env python3
"""
Produces every number and every figure-input the paper needs.

    python tests/experiments.py

Writes tests/experiment_results.json.

Four experiments:

  E1  Per-condition performance. Intent precision/recall/F1 (micro, over
      the multi-label intent set), execution accuracy, silent-failure
      rate, escalation rate, latency.

  E2  Router ablation — the direct test of contribution 1. Trains two
      routers on identical labels: one with lexical features only (what a
      text-only system like RouteLLM could build), one with acoustic
      features added. Compares AUC and Brier score under 5-fold
      stratified cross-validation. If the acoustic features carry no
      information, the two are the same and contribution 1 is empty.

  E3  Threshold sweep. Escalation is not free: raising the threshold
      catches more silent failures but escalates more commands Tier A
      would have handled. Traces that trade-off.

  E4  Execution ordering. Multi-intent commands run in spoken order vs
      dependency order, scored on the resulting rows.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from aria.asr_sim import degrade, simulate
from aria.executor import Context, ExecutionError, run_plan
from aria.handlers import HANDLERS
from aria.nlp_engine import parse
from aria.pipeline import Pipeline
from aria.router import FEATURE_ORDER, build_features
from aria.scoring import check_execution

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data", "employees.csv")
CASES = os.path.join(HERE, "test_commands.json")
CONDITIONS = ["clean", "noisy", "very_noisy"]

LEXICAL_ONLY = ["trigger_coverage", "n_conjunctions", "has_anaphora", "n_tokens_norm"]
ACOUSTIC = ["avg_logprob", "min_logprob", "no_speech_prob"]


# ----------------------------------------------------------------------
def tier_a_outcome(df, heard, case):
    """Force Tier A and report (succeeded, intents_recovered)."""
    parsed = parse(heard)
    if case["expect_no_parse"]:
        return (not parsed.intents), set()
    if not parsed.intents:
        return False, set()
    ctx = Context(df_full=df)
    try:
        log = run_plan(ctx, parsed.intents, parsed.entities, HANDLERS)
    except ExecutionError:
        return False, set(parsed.intents)
    if set(parsed.intents) != set(case["expected_intents"]):
        return False, set(parsed.intents)
    ok, _ = check_execution(log, case["expected_execution"])
    return ok, set(parsed.intents)


def build_dataset(df, cases):
    """Features + Tier-A-success labels across all conditions."""
    X, y, meta = [], [], []
    for case in cases:
        for cond in CONDITIONS:
            heard = degrade(case["text"], cond)
            parsed = parse(heard)
            feats = build_features(parsed, simulate(case["text"], cond).as_features())
            ok, _ = tier_a_outcome(df, heard, case)
            X.append(feats)
            y.append(int(ok))
            meta.append({"text": case["text"], "heard": heard, "condition": cond})
    return X, np.array(y), meta


# ----------------------------------------------------------------------
def e1_per_condition(df, cases):
    out = {}
    for cond in CONDITIONS:
        pipe = Pipeline(DATA)
        tp = fp = fn = 0
        exec_ok = silent = escalated = 0
        lat = []
        n = len(cases)

        for case in cases:
            pipe.reset()
            heard = degrade(case["text"], cond)
            r = pipe.handle(heard, condition=cond)
            lat.append(r.latency_ms)

            got, want = set(r.intents), set(case["expected_intents"])
            tp += len(got & want)
            fp += len(got - want)
            fn += len(want - got)

            if r.tier == "B":
                escalated += 1

            if case["expect_no_parse"]:
                e_ok = (r.tier == "NO_PARSE")
            elif r.tier == "A":
                e_ok, _ = check_execution(r.log, case["expected_execution"])
            else:
                e_ok = False
            exec_ok += int(e_ok)

            if r.tier == "A" and r.ok and got == want and not e_ok:
                silent += 1

        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

        out[cond] = {
            "intent_precision": round(prec, 4),
            "intent_recall": round(rec, 4),
            "intent_f1": round(f1, 4),
            "execution_accuracy": round(exec_ok / n, 4),
            "silent_failure_rate": round(silent / n, 4),
            "escalation_rate": round(escalated / n, 4),
            "latency_mean_ms": round(float(np.mean(lat)), 3),
            "latency_p95_ms": round(float(np.percentile(lat, 95)), 3),
        }
    return out


def e2_ablation(X, y):
    """Does adding acoustic features improve prediction of Tier A success?"""
    def matrix(keys):
        return np.array([[row[k] for k in keys] for row in X], dtype=float)

    variants = {
        "lexical_only": LEXICAL_ONLY,
        "acoustic_plus_lexical": FEATURE_ORDER,
    }
    results = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    for name, keys in variants.items():
        M = matrix(keys)
        aucs, briers = [], []
        oof = np.zeros(len(y), dtype=float)
        for tr, te in skf.split(M, y):
            lr = LogisticRegression(max_iter=2000)
            lr.fit(M[tr], y[tr])
            p = lr.predict_proba(M[te])[:, 1]
            oof[te] = p
            if len(set(y[te])) > 1:
                aucs.append(roc_auc_score(y[te], p))
            briers.append(brier_score_loss(y[te], p))
        results[name] = {
            "auc_mean": round(float(np.mean(aucs)), 4),
            "auc_std": round(float(np.std(aucs)), 4),
            "brier_mean": round(float(np.mean(briers)), 4),
            "n_features": len(keys),
            "oof_predictions": [round(float(v), 4) for v in oof],
        }

    a = results["lexical_only"]["auc_mean"]
    b = results["acoustic_plus_lexical"]["auc_mean"]
    results["auc_gain"] = round(b - a, 4)
    results["labels"] = [int(v) for v in y]
    return results


def e3_threshold_sweep(X, y, oof):
    """Trade-off: escalate too little and silent failures get through;
    escalate too much and you pay for Tier A commands needlessly."""
    rows = []
    for t in np.round(np.arange(0.05, 1.0, 0.05), 2):
        routed_a = oof >= t
        # Silent failure: kept on Tier A but Tier A actually fails.
        silent = int(np.sum(routed_a & (y == 0)))
        # False escalation: sent to Tier B though Tier A would have worked.
        false_esc = int(np.sum(~routed_a & (y == 1)))
        rows.append({
            "threshold": float(t),
            "silent_failures": silent,
            "false_escalations": false_esc,
            "silent_failure_rate": round(silent / len(y), 4),
            "false_escalation_rate": round(false_esc / len(y), 4),
            "escalation_rate": round(float(np.mean(~routed_a)), 4),
        })
    best = min(rows, key=lambda r: r["silent_failures"] + r["false_escalations"])
    return {"sweep": rows, "min_total_error_threshold": best["threshold"], "best": best}


def e4_ordering(df, cases):
    """Multi-intent commands: spoken order vs dependency order."""
    multi = [c for c in cases if len(c["expected_intents"]) > 1]
    extra = [
        {"text": "export it and filter sales",
         "expected_intents": ["filter_employees", "export_data"],
         "expected_execution": {"export_data.rows_exported": 11,
                                 "filter_employees.rows": 11},
         "expect_no_parse": False},
        {"text": "generate a report for the marketing team after you filter them",
         "expected_intents": ["filter_employees", "generate_report"],
         "expected_execution": {"generate_report.rows_covered": 5,
                                 "filter_employees.rows": 5},
         "expect_no_parse": False},
    ]
    pool = multi + extra

    out = {}
    for order in ["spoken", "dependency"]:
        pipe = Pipeline(DATA)
        ok = 0
        for case in pool:
            pipe.reset()
            r = pipe.handle(case["text"], order=order)
            if r.tier != "A":
                continue
            good, _ = check_execution(r.log, case["expected_execution"])
            ok += int(good)
        out[order] = {"correct": ok, "total": len(pool),
                       "accuracy": round(ok / len(pool), 4)}
    return out


# ----------------------------------------------------------------------
def main():
    df = pd.read_csv(DATA)
    cases = json.load(open(CASES))

    print("E1  per-condition performance")
    e1 = e1_per_condition(df, cases)
    for c, m in e1.items():
        print(f"  {c:<11} F1={m['intent_f1']:.3f}  exec={m['execution_accuracy']:.1%}  "
              f"silent={m['silent_failure_rate']:.1%}  esc={m['escalation_rate']:.1%}  "
              f"lat={m['latency_mean_ms']:.1f}ms")

    X, y, meta = build_dataset(df, cases)
    print(f"\n     dataset for routing: {len(y)} examples, "
          f"{int(y.sum())} Tier-A successes, {int((1-y).sum())} failures")

    print("\nE2  router ablation (5-fold CV)")
    e2 = e2_ablation(X, y)
    for name in ["lexical_only", "acoustic_plus_lexical"]:
        m = e2[name]
        print(f"  {name:<24} AUC={m['auc_mean']:.3f} (±{m['auc_std']:.3f})  "
              f"Brier={m['brier_mean']:.3f}  [{m['n_features']} features]")
    print(f"  AUC gain from acoustic features: {e2['auc_gain']:+.3f}")

    print("\nE3  threshold sweep")
    oof = np.array(e2["acoustic_plus_lexical"]["oof_predictions"])
    e3 = e3_threshold_sweep(X, y, oof)
    print(f"  lowest total error at threshold {e3['min_total_error_threshold']}: "
          f"{e3['best']['silent_failures']} silent, "
          f"{e3['best']['false_escalations']} false escalations")

    print("\nE4  execution ordering")
    e4 = e4_ordering(df, cases)
    for order, m in e4.items():
        print(f"  {order:<12} {m['correct']}/{m['total']} correct  ({m['accuracy']:.1%})")

    out = {"per_condition": e1, "ablation": e2, "threshold_sweep": e3,
           "ordering": e4, "n_routing_examples": int(len(y))}
    path = os.path.join(HERE, "experiment_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
