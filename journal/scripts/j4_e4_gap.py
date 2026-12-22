"""J4-E4 oracle gap: why the router + route rule does not reach the oracle, on the same 600 test clips.

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/j4_e4_gap.py

The router predicts Tier A's execution outcome. A perfect router with the rule "Tier A if Tier A will be right,
else Tier B" gives the oracle exactly (y_A + (1 - y_A) * y_B). Routing only changes y_exec on the clips where the
tiers disagree (A right / B wrong = "A only"; A wrong / B right = "B only"); on agreeing clips it changes latency and
wrong-vs-not-executed only. So the router's job on those clips is to rank "A only" above "B only".

Uses the Side loader of j4_e4_system.py (same clips, features, routers, Tier B answers). Scores: R2, and R3 as the
mean of its 5 seed bundles' calibrated scores. Nothing is fitted; best-tau rows read off test are illustrations.
Writes results/J4E4/oracle_gap.csv and results/J4E4/s_bins.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import j4_e4_system as S  # noqa: E402

TAUS = np.round(np.linspace(0, 1, 101), 2)


def main():
    t_ids = json.loads((ROOT / "data/manifests/tierb_sample_slurp.json").read_text())["ids"]
    man = S.manifest(t_ids)
    gap, bins = [], []
    for name in ("P3", "P3+ft", "J"):
        side = S.Side(name, "test", t_ids, man)
        yA, yB = side.yA, side.yB
        a_only, b_only = (yA == 1) & (yB == 0), (yA == 0) & (yB == 1)
        both, neither = (yA == 1) & (yB == 1), (yA == 0) & (yB == 0)
        for router in ("R2", "R3"):
            s = np.mean([r["s"] for r in side.routers[router]], axis=0)
            par = side.parsed
            dis = a_only | b_only
            curve = [(t, float(np.where(s >= t, yA, yB).mean()), float((s < t).mean())) for t in TAUS]
            best = max(curve, key=lambda x: (round(x[1], 6), -x[2]))
            gap.append({
                "system": name, "router": router, "n": len(yA),
                "both_right": int(both.sum()), "a_only": int(a_only.sum()), "b_only": int(b_only.sum()),
                "neither": int(neither.sum()),
                "tier_a_only": round(float(yA.mean()), 4), "tier_b_only": round(float(yB.mean()), 4),
                "oracle": round(float(np.maximum(yA, yB).mean()), 4),
                "auc_s_yA_parsed": round(float(roc_auc_score(yA[par], s[par])), 4),
                "auc_s_aonly_vs_bonly": round(float(roc_auc_score(a_only[dis], s[dis])), 4),
                "mean_s_a_only": round(float(s[a_only].mean()), 4), "mean_s_b_only": round(float(s[b_only].mean()), 4),
                "mean_s_both": round(float(s[both].mean()), 4), "mean_s_neither": round(float(s[neither].mean()), 4),
                "best_tau_on_test": best[0], "best_y_exec_on_test": round(best[1], 4),
                "best_escalated_on_test": round(best[2], 4)})
            edges = np.quantile(s, np.linspace(0, 1, 11))
            k = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, 9)
            for b in range(10):
                m = k == b
                bins.append({"system": name, "router": router, "s_decile": b + 1, "n": int(m.sum()),
                             "s_min": round(float(s[m].min()), 4), "s_max": round(float(s[m].max()), 4),
                             "tier_a_right": round(float(yA[m].mean()), 4), "tier_b_right": round(float(yB[m].mean()), 4),
                             "a_only": int(a_only[m].sum()), "b_only": int(b_only[m].sum()),
                             "both_right": int(both[m].sum()), "neither": int(neither[m].sum())})
    S.write_csv(S.OUT / "oracle_gap.csv", gap)
    S.write_csv(S.OUT / "s_bins.csv", bins)
    for g in gap:
        print(g)
    for b in bins:
        if b["system"] == "J":
            print(b)


if __name__ == "__main__":
    main()
