"""B1 + B3: all router CIs and p-values from saved test predictions.

    python scripts/router_stats.py

Input: cache/router_preds/<corpus>_<variant>.parquet (written by train_router.py:
every model x seed, per test clip: y_exec, raw score, calibrated score s, risk tau).

Resampling units (Ashirbad, B1): "utterance" = whole utterances (SLURP slurp_id,
STOP utt_key, Timers identical normalised sentence) and, for the old-vs-new log,
"clip". 1,000 resamples (seed 42), the same resamples for every model, so model
comparisons are paired.

Multi-seed models (R3, R3nolp; B3): every statistic is the MEAN OVER SEEDS inside each
resample, so CIs and p-values describe the seed-averaged model and no single
seed is reported. Point values = mean over seeds (std over seeds also given).

Per model: AUC (raw score), silent-failure rate at the risk tau (c_sf = 5), silent
failures at 20% escalation. Pairs: R0-R1, R1-R2, R2-R3, R2-R3nolp, R3nolp-R3,
intent-vs-exec labels for R1 and R2. Two-sided p = 2 min(P(d <= 0), P(d >= 0)).
Writes results/E1/stats.csv (model rows and pair rows).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.metrics import roc_auc_score  # noqa: E402

from aria.normalise import normalise  # noqa: E402
from aria.router_p3 import silent_at_escalation  # noqa: E402

N_BOOT = 1000
PAIRS = [("R0", "R1"), ("R1", "R2"), ("R2", "R3"), ("R2", "R3nolp"), ("R3nolp", "R3"),
         ("R1_intentlabel", "R1"), ("R2_intentlabel", "R2")]


def resamples(clusters, n, seed=42):
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))]) for _ in range(n)]


def metrics(y, raws, ss, taus, ix=None):
    """Seed-averaged metrics on index set ix (None = all)."""
    if ix is not None:
        y = y[ix]
    out = {"auc": [], "silent_risk": [], "silent_esc20": []}
    for raw, s, tau in zip(raws, ss, taus):
        r, sv, t = (raw, s, tau) if ix is None else (raw[ix], s[ix], tau[ix])
        out["auc"].append(roc_auc_score(y, r))
        out["silent_risk"].append(float(np.mean((sv >= t) & (y == 0))))
        out["silent_esc20"].append(silent_at_escalation(r, y, 0.2))
    return {k: float(np.mean(v)) for k, v in out.items()}, {k: float(np.std(v)) for k, v in out.items()}


def main():
    rows = []
    for path in sorted((ROOT / "cache" / "router_preds").glob("*.parquet")):
        df = pd.read_parquet(path)
        corpus, variant = df["corpus"].iloc[0], df["variant"].iloc[0]
        if corpus == "timers":   # utterance = identical normalised sentence
            man = {r["id"]: normalise(r["gold_text"]) for r in map(
                json.loads, open(ROOT / "data" / "manifests" / "timers.jsonl", encoding="utf-8"))}
            df["cluster"] = df["id"].map(man)
        models = {}
        ref = None
        for name, g in df.groupby("model"):
            seeds = sorted(g.seed.unique())
            per = [g[g.seed == sd].set_index("id") for sd in seeds]
            if ref is None:
                ref = per[0].index
            per = [p.loc[ref] for p in per]
            models[name] = {"y": per[0].y_exec.to_numpy(), "raw": [p.raw.to_numpy() for p in per],
                            "s": [p.s.to_numpy() for p in per], "tau": [p.tau_risk_c5.to_numpy() for p in per],
                            "n_seeds": len(seeds)}
        cl = df.drop_duplicates("id").set_index("id").loc[ref, "cluster"].to_numpy()
        for unit, clusters in (("utterance", cl), ("clip", np.arange(len(ref)))):
            boots = resamples(clusters, N_BOOT)
            bstats = {}
            for name, m in models.items():
                point, sd = metrics(m["y"], m["raw"], m["s"], m["tau"])
                bs = [metrics(m["y"], m["raw"], m["s"], m["tau"], ix)[0] for ix in boots
                      if 0 < m["y"][ix].mean() < 1]
                bstats[name] = bs
                row = {"corpus": corpus, "variant": variant, "unit": unit, "kind": "model", "model": name,
                       "n_seeds": m["n_seeds"], "n_test": len(ref), "n_clusters": len(np.unique(clusters))}
                for k in ("auc", "silent_risk", "silent_esc20"):
                    vals = np.array([b[k] for b in bs])
                    row.update({k: round(point[k], 4), f"{k}_seed_std": round(sd[k], 4),
                                f"{k}_ci_lo": round(float(np.percentile(vals, 2.5)), 4),
                                f"{k}_ci_hi": round(float(np.percentile(vals, 97.5)), 4)})
                rows.append(row)
            for a, b in PAIRS:
                if a not in bstats or b not in bstats:
                    continue
                row = {"corpus": corpus, "variant": variant, "unit": unit, "kind": "pair", "model": f"{a} -> {b}",
                       "n_test": len(ref), "n_clusters": len(np.unique(clusters))}
                for k in ("auc", "silent_esc20", "silent_risk"):
                    d = np.array([y[k] - x[k] for x, y in zip(bstats[a], bstats[b])])
                    p = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
                    row.update({f"d_{k}": round(float(np.mean(d)), 4), f"d_{k}_ci_lo": round(float(np.percentile(d, 2.5)), 4),
                                f"d_{k}_ci_hi": round(float(np.percentile(d, 97.5)), 4), f"p_{k}": round(p, 4)})
                rows.append(row)
            print(f"{corpus}/{variant}/{unit}: done ({len(models)} models)", flush=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    dest = ROOT / "results" / "E1" / "stats.csv"
    with open(dest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("wrote", dest)


if __name__ == "__main__":
    main()
