"""E-A follow-up: 95% CIs for the router-score decile table (results/EA/s_bins.csv), as reviewer 3 asked for CIs on
small differences. Rebuilds the deciles exactly as scripts/ea_full_system.py does (seed-averaged calibrated score of
each router over the parsed test clips, rank-based deciles) and checks that the rebuilt shares equal s_bins.csv
before adding intervals.

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" -I scripts/ea_sbins_ci.py

Inputs: runs/lv3_full/cache/router_preds/slurp_brief.parquet (per-clip calibrated scores s and Tier A outcome y_exec
for the parsed, gate-passing test clips) and results/EA/per_clip.npz (Tier B outcome per clip, whole-set run).
Bootstrap: 1,000 resamples of utterances (slurp_id), seed 42; decile membership is fixed, shares and the difference
tier_a_right - tier_b_right are recomputed on each resample. Writes results/EA/s_bins_ci.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED, N_BOOT = 42, 1000


def main():
    man = {}
    for l in open(ROOT / "data" / "manifests" / "slurp.jsonl", encoding="utf-8"):
        r = json.loads(l)
        man[r["id"]] = str(r["slurp_id"])
    z = np.load(ROOT / "results" / "EA" / "per_clip.npz", allow_pickle=True)
    yb_by_id = dict(zip(z["ids"], z["sys_exec|none|tier_b_only"]))
    df = pd.read_parquet(ROOT / "runs" / "lv3_full" / "cache" / "router_preds" / "slurp_brief.parquet")
    ref = pd.read_csv(ROOT / "results" / "EA" / "s_bins.csv")
    rows = []
    for router in ("R2", "R3"):
        sub = df[df.model == router]
        seeds = sorted(sub.seed.unique())
        base = sub[sub.seed == seeds[0]].set_index("id")
        order = base.index.to_numpy()
        s = np.mean([sub[sub.seed == sd].set_index("id").loc[order, "s"].to_numpy() for sd in seeds], axis=0)
        yA = base.loc[order, "y_exec"].to_numpy().astype(float)
        yB = np.array([yb_by_id[i] for i in order], dtype=float)
        dec = np.minimum((np.argsort(np.argsort(s, kind="stable"), kind="stable") * 10) // len(s), 9)
        uniq, inv = np.unique(np.array([man[i] for i in order]), return_inverse=True)
        members = [np.where(inv == k)[0] for k in range(len(uniq))]
        rng = np.random.default_rng(SEED)
        boots = [np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))]) for _ in range(N_BOOT)]
        for d in range(10):
            k = dec == d
            a, b = float(yA[k].mean()), float(yB[k].mean())
            r0 = ref[(ref.router == router) & (ref.s_decile == d + 1)].iloc[0]
            assert int(k.sum()) == int(r0.n) and round(a, 4) == r0.tier_a_right and round(b, 4) == r0.tier_b_right, \
                (router, d + 1, int(k.sum()), a, b, r0.to_dict())
            diffs, sa, sbv = [], [], []
            for ix in boots:
                kk = ix[k[ix]]
                if len(kk) == 0:
                    continue
                sa.append(yA[kk].mean())
                sbv.append(yB[kk].mean())
                diffs.append(yA[kk].mean() - yB[kk].mean())
            diffs = np.array(diffs)
            p = float(min(1.0, 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))))
            rows.append({"router": router, "s_decile": d + 1, "n": int(k.sum()),
                         "tier_a_right": round(a, 4), "tier_a_ci_lo": round(float(np.percentile(sa, 2.5)), 4),
                         "tier_a_ci_hi": round(float(np.percentile(sa, 97.5)), 4),
                         "tier_b_right": round(b, 4), "tier_b_ci_lo": round(float(np.percentile(sbv, 2.5)), 4),
                         "tier_b_ci_hi": round(float(np.percentile(sbv, 97.5)), 4),
                         "a_minus_b": round(a - b, 4), "diff_ci_lo": round(float(np.percentile(diffs, 2.5)), 4),
                         "diff_ci_hi": round(float(np.percentile(diffs, 97.5)), 4), "p": round(p, 4)})
    out = ROOT / "results" / "EA" / "s_bins_ci.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("rebuilt deciles match s_bins.csv; wrote", out)


if __name__ == "__main__":
    main()
