"""E-A: the J5 out-of-domain check on vs off, paired on the same 13,070 SLURP test clips.

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/ea_j5_diff.py

Reads results/EA/per_clip.npz (check off) and results/EA_j5/per_clip.npz (check on), written by
scripts/ea_full_system.py [--j5]. Each run chose its own taus on the calibration split. Paired bootstrap: 1,000
resamples of utterances (slurp_id), seed 42 (j4_e4_system.boot_index). Writes results/EA_j5/j5_on_vs_off.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import j4_e4_system as E  # noqa: E402

OPS = ["none|tier_a_only", "none|tier_b_only", "R3|cap_0.10|global", "R3|cap_0.25|global", "R3|cap_0.50|global",
       "R3|cap_0.75|global", "R3|system_5.0|global", "R3|system_5.0|risk", "R2|cap_0.75|global", "R2|system_5.0|global"]


def main():
    off, on = np.load(ROOT / "results/EA/per_clip.npz"), np.load(ROOT / "results/EA_j5/per_clip.npz")
    ids = [str(x) for x in off["ids"]]
    assert ids == [str(x) for x in on["ids"]], "clip order differs"
    man = E.manifest(ids)
    boots = E.boot_index(np.array([str(man[i]["slurp_id"]) for i in ids]))
    rows = []
    for op in OPS:
        for m in ("sys_exec", "wrong_exec", "escalated"):
            k = f"{m}|{op}"
            if k not in off.files or k not in on.files:
                print("missing", k)
                continue
            d, lo, hi, p = E.paired(on[k], off[k], boots)
            rows.append({"operating_point": op.replace("|", " "), "metric": m, "j5_off": round(float(off[k].mean()), 4),
                         "j5_on": round(float(on[k].mean()), 4), "delta_on_minus_off": d, "ci_lo": lo, "ci_hi": hi,
                         "p": p})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results/EA_j5/j5_on_vs_off.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
