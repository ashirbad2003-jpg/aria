"""RQ1 follow-up: paired comparison of the parser (Tier A) on the SLURP test set with small.en vs large-v3 transcripts.

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" -I scripts/j_rq1_paired.py

Inputs (per-recording labels written by the pipeline, nothing refitted): runs/p3check/cache/features/slurp.parquet
(small.en, the conference paper's transcripts) and runs/lv3_full/cache/features/slurp.parquet (large-v3). Both hold
all 13,078 SLURP test recordings. Metrics: intent accuracy (y_intent), plan correctness (y_exec), no-parse rate and
the intent-plan gap (y_intent - y_exec), over all test recordings (as in Section 1 and the conference paper), overall
and by microphone. Paired bootstrap: 1,000 resamples of utterances (slurp_id), seed 42. Writes results/J3/rq1_paired.csv.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED, N_BOOT = 42, 1000


def main():
    man = {}
    for l in open(ROOT / "data" / "manifests" / "slurp.jsonl", encoding="utf-8"):
        r = json.loads(l)
        man[r["id"]] = r
    cols = ["id", "y_intent", "y_exec", "no_parse"]
    a = pd.read_parquet(ROOT / "runs" / "p3check" / "cache" / "features" / "slurp.parquet")
    b = pd.read_parquet(ROOT / "runs" / "lv3_full" / "cache" / "features" / "slurp.parquet")
    a = a[a.split == "test"][cols].set_index("id")
    b = b[b.split == "test"][cols].set_index("id")
    ids = sorted(set(a.index) & set(b.index))
    a, b = a.loc[ids], b.loc[ids]
    dev = np.array([man[i]["device"] for i in ids])
    clusters = np.array([str(man[i]["slurp_id"]) for i in ids])
    rows = []
    for device in ("all", "headset", "far_field"):
        m = np.ones(len(ids), bool) if device == "all" else dev == device
        cl = clusters[m]
        uniq, inv = np.unique(cl, return_inverse=True)
        members = [np.where(inv == k)[0] for k in range(len(uniq))]
        rng = np.random.default_rng(SEED)
        boots = [np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))]) for _ in range(N_BOOT)]
        A = {"y_intent": a.y_intent.to_numpy()[m].astype(float), "y_exec": a.y_exec.to_numpy()[m].astype(float),
             "no_parse": a.no_parse.to_numpy()[m].astype(float)}
        B = {"y_intent": b.y_intent.to_numpy()[m].astype(float), "y_exec": b.y_exec.to_numpy()[m].astype(float),
             "no_parse": b.no_parse.to_numpy()[m].astype(float)}
        A["gap"], B["gap"] = A["y_intent"] - A["y_exec"], B["y_intent"] - B["y_exec"]
        for metric in ("y_intent", "y_exec", "no_parse", "gap"):
            va, vb = A[metric], B[metric]
            d = np.array([vb[ix].mean() - va[ix].mean() for ix in boots])
            ca = [va[ix].mean() for ix in boots]
            cb = [vb[ix].mean() for ix in boots]
            p = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
            rows.append({"device": device, "metric": metric, "n": int(m.sum()),
                         "small_en": round(float(va.mean()), 4), "small_en_ci_lo": round(float(np.percentile(ca, 2.5)), 4),
                         "small_en_ci_hi": round(float(np.percentile(ca, 97.5)), 4),
                         "large_v3": round(float(vb.mean()), 4), "large_v3_ci_lo": round(float(np.percentile(cb, 2.5)), 4),
                         "large_v3_ci_hi": round(float(np.percentile(cb, 97.5)), 4),
                         "diff": round(float(vb.mean() - va.mean()), 4), "diff_ci_lo": round(float(np.percentile(d, 2.5)), 4),
                         "diff_ci_hi": round(float(np.percentile(d, 97.5)), 4), "p": round(p, 4)})
    out = ROOT / "results" / "J3" / "rq1_paired.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
