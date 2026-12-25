"""E-D: leakage sensitivity (EmergIN reviewer 1, point 1). How do the main results change when the evaluation clips
whose normalised gold text also occurs in the training text are left out?

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" -I scripts/ed_leakage_sensitivity.py

Overlap sets (same definitions as scripts/ed_leakage_audit.py):
  - SLURP test clips whose normalised gold text is in SLURP train text (parser, routers);
  - SLURP test clips whose gold text is among the fine-tuning inputs (data/ft/slurp_train.jsonl user messages);
  - STOP router-test clips whose text is in STOP's official train text (parser);
  - Timers test clips whose text is in Timers train text.
Inputs, nothing refitted: results/EA/per_clip.npz (whole-test system outcomes, check off), router predictions
runs/lv3_full/cache/router_preds/slurp_brief.parquet and runs/lv3_ec/cache/router_preds/{stop,timers}_brief.parquet.
For each metric: value on all clips, value with the overlap removed, and the difference (reduced - all) with a 95%
percentile CI from 1,000 paired bootstrap resamples (seed 42) of clusters (slurp_id / utt_key / Timers normalised
sentence); both values are computed on the same resample. Writes results/ED/leakage_sensitivity.csv.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aria.normalise import normalise  # noqa: E402

SEED, N_BOOT = 42, 1000
OUT = ROOT / "results" / "ED" / "leakage_sensitivity.csv"


def load(corpus):
    return [json.loads(l) for l in open(ROOT / "data" / "manifests" / f"{corpus}.jsonl", encoding="utf-8")]


def boots(clusters):
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(SEED)
    return [np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))]) for _ in range(N_BOOT)]


def compare(metric_fn, keep, bs):
    """metric_fn(index array) -> value; keep = boolean mask of clips that stay."""
    idx_all = np.arange(len(keep))
    full, red = metric_fn(idx_all), metric_fn(idx_all[keep])
    d = []
    for ix in bs:
        kx = ix[keep[ix]]
        try:
            d.append(metric_fn(kx) - metric_fn(ix))
        except ValueError:          # a resample with one class only (AUC): skip it
            continue
    d = np.array(d)
    p = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
    return full, red, red - full, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), p, len(d)


def main():
    rows = []

    def add(corpus, population, metric, system, keep, fn, bs):
        full, red, diff, lo, hi, p, nb = compare(fn, keep, bs)
        rows.append({"corpus": corpus, "population": population, "metric": metric, "system": system,
                     "n_all": int(len(keep)), "n_overlap_removed": int((~keep).sum()), "all": round(full, 4),
                     "without_overlap": round(red, 4), "diff": round(diff, 4), "diff_ci_lo": round(lo, 4),
                     "diff_ci_hi": round(hi, 4), "p": round(p, 4), "n_boot_used": nb})

    # ---- SLURP: system outcomes on the whole test set
    s = load("slurp")
    man = {r["id"]: r for r in s}
    ttext = {normalise(r["gold_text"]) for r in s if r["split"] == "train"}
    fttext = {normalise(json.loads(l)["messages"][1]["content"])
              for l in open(ROOT / "data" / "ft" / "slurp_train.jsonl", encoding="utf-8")}
    z = np.load(ROOT / "results" / "EA" / "per_clip.npz", allow_pickle=True)
    ids = z["ids"]
    clusters = np.array([str(man[i]["slurp_id"]) for i in ids])
    bs = boots(clusters)
    in_train = np.array([normalise(man[i]["gold_text"]) in ttext for i in ids])
    in_ft = np.array([normalise(man[i]["gold_text"]) in fttext for i in ids])
    systems = [("none|tier_a_only", "Tier A only"), ("none|tier_b_only", "Tier B only"), ("none|oracle", "oracle"),
               ("R2|system_5.0|global", "R2 system global c5"), ("R3|system_5.0|risk", "R3 system risk c5"),
               ("R3|cap_0.75|global", "R3 cap 0.75")]
    for key, name in systems:
        v = z[f"sys_exec|{key}"]
        add("slurp", "whole test, text overlap with train removed", "y_plan", name, ~in_train, lambda ix, v=v: float(v[ix].mean()), bs)
    vb = z["sys_exec|none|tier_b_only"]
    add("slurp", "whole test, overlap with fine-tuning inputs removed", "y_plan", "Tier B only", ~in_ft,
        lambda ix: float(vb[ix].mean()), bs)

    # ---- router AUC on the router populations (gate pass and parsed)
    def router_rows(corpus, path, overlap_fn, cluster_fn):
        df = pd.read_parquet(path)
        base = df[(df.model == "R2") & (df.seed == 42)].set_index("id")
        order = base.index.to_numpy()
        keep = np.array([not overlap_fn(i) for i in order])
        bsr = boots(np.array([cluster_fn(i, base.loc[i, "cluster"]) for i in order]))
        y = base["y_exec"].to_numpy()
        add(corpus, "router test population, text overlap with train removed", "Tier A y_plan", "parser", keep,
            lambda ix: float(y[ix].mean()), bsr)
        for model in ("R2", "R3"):
            seeds = sorted(df[df.model == model].seed.unique())
            raws = [df[(df.model == model) & (df.seed == sd)].set_index("id").loc[order, "raw"].to_numpy() for sd in seeds]
            add(corpus, "router test population, text overlap with train removed", "AUC",
                f"{model} (mean of {len(seeds)} seed{'s' if len(seeds) > 1 else ''})", keep,
                lambda ix, raws=raws: float(np.mean([roc_auc_score(y[ix], r[ix]) for r in raws])), bsr)

    router_rows("slurp", ROOT / "runs" / "lv3_full" / "cache" / "router_preds" / "slurp_brief.parquet",
                lambda i: normalise(man[i]["gold_text"]) in ttext, lambda i, c: str(man[i]["slurp_id"]))
    st = load("stop")
    sman = {r["id"]: r for r in st}
    stext = {normalise(r["gold_text"]) for r in st if r["split"] == "train"}
    router_rows("stop", ROOT / "runs" / "lv3_ec" / "cache" / "router_preds" / "stop_brief.parquet",
                lambda i: normalise(sman[i]["gold_text"]) in stext, lambda i, c: sman[i]["utt_key"])
    t = load("timers")
    tman = {r["id"]: r for r in t}
    ttxt = {normalise(r["gold_text"]) for r in t if r["split"] == "train"}
    router_rows("timers", ROOT / "runs" / "lv3_ec" / "cache" / "router_preds" / "timers_brief.parquet",
                lambda i: normalise(tman[i]["gold_text"]) in ttxt, lambda i, c: normalise(tman[i]["gold_text"]))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
