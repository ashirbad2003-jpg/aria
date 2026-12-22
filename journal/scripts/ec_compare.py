"""E-C: Paper 3's results on small.en transcripts next to the same analysis on large-v3 transcripts (runs/lv3_ec).

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/ec_compare.py

Left side : D:/voice rag/aria_p3/results (frozen, read only)        -> column small_en
Right side: runs/lv3_ec/results (scripts/ec_run_all.sh + wer.py)    -> column large_v3
Nothing is recomputed here: each output row copies one value from each side, matched on the key columns, plus
delta = large_v3 - small_en. A key present on one side only is kept with the other side blank.

Writes results/EC/compare_<name>.csv (long format: keys..., metric, small_en, large_v3, delta).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P3 = Path("D:/voice rag/aria_p3/results")
LV = ROOT / "runs" / "lv3_ec" / "results"
OUT = ROOT / "results" / "EC"

ROUTER_METRICS = ["n_test", "pos_rate_test", "auc", "auc_ci_lo", "auc_ci_hi", "brier", "ece", "silent_at_esc10",
                  "silent_at_esc20", "silent_at_esc30", "c5_tau_global", "c5_global_escalation_rate",
                  "c5_global_silent_failure_rate", "c5_global_false_escalation_rate"]

SPECS = {
    # name: (relative csv, key columns, metric columns, row filter)
    "routers": ("E1/metrics.csv", ["corpus", "variant", "model", "label_trained_on", "lambda", "seed"], ROUTER_METRICS,
                lambda d: d[d.corpus.isin(["timers", "stop"]) & (d.seed.astype(str).isin(["42", "mean", "std"]))]),
    "timers_cv": ("E1/timers_cv_summary.csv", ["model"],
                  ["folds", "auc_mean", "auc_std", "brier_mean", "ece_mean", "silent_at_esc20_mean"], None),
    "snr": ("E5/snr.csv", ["condition", "model"],
            ["n_clips", "wer", "gate_fail_rate", "no_parse_rate", "y_exec_all", "auc", "auc_seed_std", "ece",
             "mean_score", "risk_escalation_rate", "risk_silent_failure_rate", "risk_false_escalation_rate",
             "mean_avg_lp", "mean_min_lp", "mean_p_ns"], None),
    "transfer": ("E5/transfer.csv", ["model", "trained_on", "evaluated_on"],
                 ["n", "pos_rate", "auc", "brier", "ece", "silent_at_esc20", "global_tau_c5", "global_escalation_rate",
                  "global_silent_failure_rate"], None),
    "order": ("E3/order.csv", ["source", "unit"],
              ["n_total", "n_nested", "share_spoken_ne_dependency", "exec_correct_spoken", "exec_correct_dependency"],
              None),
    "accent_features": ("E5/accent_features.csv", ["group", "feature"],
                        ["n", "wer", "mean", "std", "p05", "p50", "p95", "ks_vs_slurp_headset"], None),
    "accent_confidence_auc": ("E5/accent_confidence_auc.csv", ["group", "feature"],
                              ["n", "share_clips_correct", "auc_predicting_correct"], None),
    "accent_wer_by_language": ("E5/accent_wer_by_language.csv", ["primary_language"],
                               ["clips", "wer", "wer_ci_lo", "wer_ci_hi", "empty_asr_outputs", "mean_avg_lp"], None),
    "wer": ("asr/wer.csv", ["corpus", "split", "device"],
            ["n_clips", "ref_words", "wer", "sub_rate", "del_rate", "ins_rate", "empty_hyp_clips",
             "sentence_error_rate"], None),
}


def side(path, keys, metrics, filt):
    if not path.exists():
        return None
    d = pd.read_csv(path)
    if filt is not None:
        d = filt(d)
    for k in keys:
        if k not in d.columns:
            d[k] = "brief" if k == "variant" else ""
        d[k] = d[k].fillna("brief" if k == "variant" else "").astype(str)
    return d[keys + [m for m in metrics if m in d.columns]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (rel, keys, metrics, filt) in SPECS.items():
        a, b = side(P3 / rel, keys, metrics, filt), side(LV / rel, keys, metrics, filt)
        if a is None or b is None:
            print(f"{name}: SKIPPED (missing {'Paper 3' if a is None else 'large-v3'} file {rel})")
            continue
        m = a.merge(b, on=keys, how="outer", suffixes=("_s", "_l"), indicator=True)
        rows = []
        for _, r in m.iterrows():
            for met in metrics:
                s, l = r.get(f"{met}_s"), r.get(f"{met}_l")
                if s is None and l is None:
                    continue
                s = pd.to_numeric(s, errors="coerce")
                l = pd.to_numeric(l, errors="coerce")
                rows.append({**{k: r[k] for k in keys}, "metric": met, "small_en": s, "large_v3": l,
                             "delta": (l - s) if pd.notna(s) and pd.notna(l) else None})
        out = pd.DataFrame(rows)
        out.to_csv(OUT / f"compare_{name}.csv", index=False)
        both = int((m["_merge"] == "both").sum())
        print(f"{name}: {len(m)} keys ({both} on both sides, {int((m['_merge'] == 'left_only').sum())} Paper 3 only, "
              f"{int((m['_merge'] == 'right_only').sum())} large-v3 only) -> results/EC/compare_{name}.csv")


if __name__ == "__main__":
    main()
