"""J3/J4 paired test: routers trained on all large-v3 clips (runs/lv3_full) vs on Paper 3's clips (runs/lv3_sub).

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/j3_paired.py

Both runs score the same SLURP test clips with the same Tier A outcomes (checked below; any mismatch stops the
script), so the comparison is paired. It reuses Paper 3's router_stats.py unchanged (imported from runs/lv3_sub):
same resamples (1,000, seed 42, whole utterances = slurp_id; plus clips), same metrics (AUC on the raw score,
silent-failure rate at the risk tau with c_sf = 5, silent failures at 20% escalation), R3 averaged over its seeds
inside each resample. d = lv3_full - lv3_sub; two-sided p = 2 min(P(d <= 0), P(d >= 0)).
Writes results/J3/paired_full_vs_sub.csv.
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUB, FULL = ROOT / "runs" / "lv3_sub", ROOT / "runs" / "lv3_full"
sys.path.insert(0, str(SUB))
sys.path.insert(0, str(SUB / "scripts"))
import router_stats as rs  # noqa: E402  (Paper 3 code, unchanged copy in the run folder)

OUT = ROOT / "results" / "J3" / "paired_full_vs_sub.csv"
KEYS = ("auc", "silent_risk", "silent_esc20")


def load(run):
    df = pd.read_parquet(run / "cache" / "router_preds" / "slurp_brief.parquet")
    models = {}
    for name, g in df.groupby("model"):
        per = [g[g.seed == sd].set_index("id").sort_index() for sd in sorted(g.seed.unique())]
        models[name] = per
    return df, models


def main():
    t0 = time.time()
    dsub, msub = load(SUB)
    dfull, mfull = load(FULL)
    names = sorted(set(msub) & set(mfull))
    ref = msub[names[0]][0].index
    # Checks: same clips, same labels, same clusters in both runs.
    for name in names:
        for p in msub[name] + mfull[name]:
            if not p.index.equals(ref):
                raise SystemExit(f"{name}: test clip sets differ between runs")
            if not np.array_equal(p.y_exec.to_numpy(), msub[names[0]][0].y_exec.to_numpy()):
                raise SystemExit(f"{name}: y_exec differs between runs")
    cl_sub = dsub.drop_duplicates("id").set_index("id").loc[ref, "cluster"].to_numpy()
    cl_full = dfull.drop_duplicates("id").set_index("id").loc[ref, "cluster"].to_numpy()
    if not np.array_equal(cl_sub, cl_full):
        raise SystemExit("utterance clusters differ between runs")
    y = msub[names[0]][0].y_exec.to_numpy()
    print(f"checks passed: {len(names)} models, {len(ref)} test clips, {len(np.unique(cl_sub))} utterances, "
          f"y_exec rate {y.mean():.4f}", flush=True)

    def pack(per):
        return [p.raw.to_numpy() for p in per], [p.s.to_numpy() for p in per], [p.tau_risk_c5.to_numpy() for p in per]

    rows = []
    for unit, clusters in (("utterance", cl_sub), ("clip", np.arange(len(ref)))):
        boots = rs.resamples(clusters, rs.N_BOOT)
        keep = [ix for ix in boots if 0 < y[ix].mean() < 1]
        for name in names:
            a, b = pack(msub[name]), pack(mfull[name])
            pa, _ = rs.metrics(y, *a)
            pb, _ = rs.metrics(y, *b)
            ba = [rs.metrics(y, *a, ix)[0] for ix in keep]
            bb = [rs.metrics(y, *b, ix)[0] for ix in keep]
            row = {"unit": unit, "model": name, "n_seeds_sub": len(msub[name]), "n_seeds_full": len(mfull[name]),
                   "n_test": len(ref), "n_clusters": len(np.unique(clusters)), "n_boot_used": len(keep)}
            for k in KEYS:
                d = np.array([q[k] - p[k] for p, q in zip(ba, bb)])
                pval = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
                row.update({f"{k}_sub": round(pa[k], 4), f"{k}_full": round(pb[k], 4),
                            f"d_{k}": round(pb[k] - pa[k], 4),
                            f"d_{k}_ci_lo": round(float(np.percentile(d, 2.5)), 4),
                            f"d_{k}_ci_hi": round(float(np.percentile(d, 97.5)), 4), f"p_{k}": round(pval, 4)})
            rows.append(row)
            print(f"{unit} {name}: AUC {row['auc_sub']} -> {row['auc_full']} (d {row['d_auc']}, "
                  f"95% CI {row['d_auc_ci_lo']}..{row['d_auc_ci_hi']}, p {row['p_auc']})  "
                  f"[{time.time() - t0:.0f} s]", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
