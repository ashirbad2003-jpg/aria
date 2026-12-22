"""Generate the E1/E2 markdown for RESULTS_FOR_PAPER.md straight from the CSVs (no hand copying).

    python scripts/results_tables.py      # -> results/E1/tables.md

Sources: results/E1/stats.csv (utterance-level bootstrap; R3/R3nolp averaged over 5 seeds),
results/E1/metrics.csv (Brier/ECE; seed means), results/E1/timers_cv_summary.csv,
results/E2/gap.csv.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = [("R0", "lexical (5)"), ("R1", "+ global acoustic (8)"), ("R2", "+ aligned acoustic (11)"),
          ("R3", "+ 1D-CNN over words (1,132 params)"), ("R3nolp", "R3 without the log-p channel (1,084 params)")]
PAIRS = ["R0 -> R1", "R1 -> R2", "R2 -> R3", "R2 -> R3nolp", "R3nolp -> R3"]
NAMES = {"slurp": "SLURP test (seen speakers)", "timers": "Timers and Such test (official split, unseen speakers)",
         "stop": "STOP held-out 20% (within-test split)"}


def f4(x):
    return f"{x:.4f}"


def main():
    st = pd.read_csv(ROOT / "results" / "E1" / "stats.csv")
    me = pd.read_csv(ROOT / "results" / "E1" / "metrics.csv")
    me["seed"] = me["seed"].astype(str)
    out = ["### E1: does acoustic evidence predict execution failure, and does alignment help?", "",
           "Sources: `E1/stats.csv` (all CIs and p-values: 1,000 bootstrap resamples of whole utterances,",
           "the same resamples for every model, so comparisons are paired), `E1/metrics.csv` (Brier, ECE),",
           "`E1/timers_cv_summary.csv`. R3 and R3nolp are the **mean over 5 seeds** (the seed std is shown); inside",
           "every bootstrap resample the metric is averaged over the seeds, so no single seed is reported.",
           "Population = test clips that pass the speech gate and that Tier A parsed. AUC is on the raw score;",
           "Brier/ECE are on the isotonic-calibrated score. Silent failure @ risk tau = share of test clips",
           "routed to Tier A that fail, with per-risk-class thresholds from calibration (c_sf = 5).", ""]
    for corpus in ("slurp", "timers", "stop"):
        s = st[(st.corpus == corpus) & (st.variant == "brief") & (st.unit == "utterance")]
        mm = s[s.kind == "model"].set_index("model")
        pp = s[s.kind == "pair"].set_index("model")
        n, ncl = int(mm.n_test.iloc[0]), int(mm.n_clusters.iloc[0])
        out += [f"**{NAMES[corpus]}**: {n} clips, {ncl} utterances.", "",
                "| Model | Features | AUC [95% CI] | Brier | ECE | Silent failure @ risk tau [95% CI] | Silent failures @ 20% escalation |",
                "|---|---|---|---|---|---|---|"]
        for m, feat in MODELS:
            r = mm.loc[m]
            seed = "mean" if r.n_seeds > 1 else "42"
            mr = me[(me.corpus == corpus) & (me.variant == "brief") & (me.model == m) & (me["lambda"] == 1.0)
                    & (me.label_trained_on == "y_exec") & (me.seed == seed)].iloc[0]
            auc = f"{f4(r.auc)} +- {r.auc_seed_std:.4f}" if r.n_seeds > 1 else f4(r.auc)
            out.append(f"| {m} | {feat} | {auc} [{f4(r.auc_ci_lo)}, {f4(r.auc_ci_hi)}] | {f4(mr.brier)} | "
                       f"{f4(mr.ece)} | {f4(r.silent_risk)} [{f4(r.silent_risk_ci_lo)}, {f4(r.silent_risk_ci_hi)}] | "
                       f"{f4(r.silent_esc20)} |")
        out += ["", "| Comparison | dAUC [95% CI] | p (AUC) | d silent @ 20% esc | p |", "|---|---|---|---|---|"]
        for pair in PAIRS:
            if pair in pp.index:
                r = pp.loc[pair]
                out.append(f"| {pair} | {r.d_auc:+.4f} [{r.d_auc_ci_lo:+.4f}, {r.d_auc_ci_hi:+.4f}] | {r.p_auc:.3f} | "
                           f"{r.d_silent_esc20:+.4f} | {r.p_silent_esc20:.3f} |")
        out.append("")
    cv = pd.read_csv(ROOT / "results" / "E1" / "timers_cv_summary.csv").set_index("model")
    out += ["**Timers and Such, speaker-disjoint 5-fold CV** over all 2,151 real clips (95 speakers; per fold, Tier A",
            "re-induced from the training speakers' text, router fit / isotonic + tau on a speaker split of the",
            "training folds). Mean +- std over folds; R3/R3nolp are also averaged over 5 seeds per fold.", "",
            "| Model | AUC | Brier | ECE | Silent failures @ 20% esc |", "|---|---|---|---|---|"]
    for m in ["R0", "R1", "R2", "R3", "R3nolp", "R1_intentlabel", "R2_intentlabel"]:
        r = cv.loc[m]
        out.append(f"| {m} | {r.auc_mean:.4f} +- {r.auc_std:.4f} | {r.brier_mean:.4f} | {r.ece_mean:.4f} | "
                   f"{r.silent_at_esc20_mean:.4f} |")
    out += ["", "| Comparison (paired by fold) | mean dAUC +- std | folds where the second model is better |", "|---|---|---|"]
    for m in PAIRS + ["R1_intentlabel -> R1", "R2_intentlabel -> R2"]:
        r = cv.loc[m]
        out.append(f"| {m} | {r.auc_mean:+.4f} +- {r.auc_std:.4f} | {int(r.folds_b_better)}/5 |")
    out += ["", "### E2: execution labels vs intent labels", "",
            "Both label choices are scored against y_exec. The intent-trained system is also calibrated and thresholded on",
            "y_intent (it believes intent-correct = success). Source: `E1/stats.csv` (pairs), `E1/metrics.csv`, `E2/gap.csv`.", "",
            "| Corpus | Model | AUC, trained on y_intent | AUC, trained on y_exec | dAUC [95% CI] | p | ECE intent / exec | Silent failure @ tau, intent / exec |",
            "|---|---|---|---|---|---|---|---|"]
    for corpus in ("slurp", "timers", "stop"):
        s = st[(st.corpus == corpus) & (st.variant == "brief") & (st.unit == "utterance")]
        mm = s[s.kind == "model"].set_index("model")
        pp = s[s.kind == "pair"].set_index("model")
        for m in ("R1", "R2"):
            r, ri, pr = mm.loc[m], mm.loc[f"{m}_intentlabel"], pp.loc[f"{m}_intentlabel -> {m}"]
            ece = {lab: me[(me.corpus == corpus) & (me.variant == "brief") & (me.model == m) & (me.seed == "42") &
                           (me.label_trained_on == lab) & (me["lambda"] == 1.0)].iloc[0].ece for lab in ("y_intent", "y_exec")}
            out.append(f"| {corpus} | {m} | {f4(ri.auc)} | {f4(r.auc)} | {pr.d_auc:+.4f} [{pr.d_auc_ci_lo:+.4f}, "
                       f"{pr.d_auc_ci_hi:+.4f}] | {pr.p_auc:.3f} | {ece['y_intent']:.4f} / {ece['y_exec']:.4f} | "
                       f"{f4(ri.silent_risk)} / {f4(r.silent_risk)} |")
    gap = pd.read_csv(ROOT / "results" / "E2" / "gap.csv")
    gap = gap[(gap.variant == "brief") & (gap.population == "all test clips")]
    out += ["", "Paper 2 gap on real speech (Tier A on all test clips of the corpus):", "",
            "| Corpus | Test clips | Tier A intent accuracy | Tier A y_exec | Right intent but wrong execution |", "|---|---|---|---|---|"]
    for r in gap.itertuples():
        out.append(f"| {r.corpus} | {r.n} | {r.intent_acc:.4f} | {r.y_exec_rate:.4f} | {r.silent_share:.4f} |")
    dest = ROOT / "results" / "E1" / "tables.md"
    dest.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
