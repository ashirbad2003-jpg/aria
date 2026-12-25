"""E-A follow-up: paired differences for EVERY whole-test operating point (Section 5 promises all four caps with equal
weight; results/EA/comparisons.csv holds only 8 pairs).

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" -I scripts/ea_all_pairs.py

Input: results/EA/per_clip.npz (per-command outcomes of every operating point on the 13,070 gated test commands,
written by scripts/ea_full_system.py; R3 rows are already averaged over the five seeds). Bootstrap exactly as
ea_full_system.py / j4_e4_system.py: 1,000 resamples of utterances (slurp_id), seed 42, the same resamples for every
pair; p = 2 x the smaller tail share. Before writing, every pair that also appears in results/EA/comparisons.csv is
recomputed and must match it to 4 decimals. Writes results/EA/comparisons_all.csv.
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
    ids = z["ids"]
    uniq, inv = np.unique(np.array([man[i] for i in ids]), return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(SEED)
    boots = [np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))]) for _ in range(N_BOOT)]

    def name(key):  # per_clip key -> comparisons.csv label
        p = key.split("|")
        return f"{p[0]} {p[1]}" if p[0] == "none" else f"{p[0]} {p[1]} {p[2]}"

    keys = sorted({k.split("|", 1)[1] for k in z.files if k.startswith("sys_exec|")})
    rows = []

    def pair(a, b):
        for m in ("sys_exec", "wrong_exec", "escalated"):
            va, vb = z[f"{m}|{a}"], z[f"{m}|{b}"]
            if m != "sys_exec" and ("oracle" in a or "oracle" in b):
                continue
            d = np.array([va[ix].mean() - vb[ix].mean() for ix in boots])
            p = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
            rows.append({"a": name(a), "b": name(b), "metric": m, "a_value": round(float(va.mean()), 4),
                         "b_value": round(float(vb.mean()), 4), "delta": round(float(va.mean() - vb.mean()), 4),
                         "ci_lo": round(float(np.percentile(d, 2.5)), 4), "ci_hi": round(float(np.percentile(d, 97.5)), 4),
                         "p": round(p, 4)})

    base = "none|tier_b_only"
    for k in keys:
        if k != base:
            pair(k, base)
    for cap in ("cap_0.10", "cap_0.25", "cap_0.50", "cap_0.75"):
        pair(f"R3|{cap}|global", f"R2|{cap}|global")
    out = pd.DataFrame(rows)
    old = pd.read_csv(ROOT / "results" / "EA" / "comparisons.csv")
    checked = 0
    for _, o in old.iterrows():
        hit = out[(out.a == o.a) & (out.b == o.b) & (out.metric == o.metric)]
        if len(hit) == 1:
            h = hit.iloc[0]
            for c in ("a_value", "b_value", "delta", "ci_lo", "ci_hi", "p"):
                assert abs(float(h[c]) - float(o[c])) < 1e-4, (o.a, o.b, o.metric, c, h[c], o[c])
            checked += 1
    path = ROOT / "results" / "EA" / "comparisons_all.csv"
    out.to_csv(path, index=False)
    print(f"{len(out)} rows; {checked} rows reproduce results/EA/comparisons.csv exactly; wrote {path}")
    sel = out[(out.metric == "sys_exec") & (out.b == "none tier_b_only") &
              (out.a.str.contains("cap_|brief_5.0|system_5.0|tier_a|oracle"))]
    print(sel.to_string(index=False))
    print(out[(out.b.str.startswith("R2 cap")) & (out.metric == "sys_exec")].to_string(index=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
