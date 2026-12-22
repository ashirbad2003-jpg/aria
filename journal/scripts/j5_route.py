"""J5: does the out-of-domain rule still matter after routing? Journal configuration (runs/lv3_full routers).

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/j5_route.py

Rule = the dev-chosen variant in results/J5/choice.json; a clip it fires on becomes NO_PARSE, i.e. goes to Tier B.
Routers are NOT retrained. Operating points are the taus of scripts/j4_e4_latency.py (chosen on the 600 calib clips
WITHOUT the rule), kept fixed so that only the rule differs: R2 and R3 (5 seeds averaged), system tau and brief tau
(risk, c_sf 5), escalation caps 0.10-0.75, plus tau_0 (Tier A whenever it parsed; unparsed clips still go to Tier B).
Part 1  E4 replay, the 600 test-sample clips, J_lap (Tier B = the laptop Q4 answers): sys_exec, wrong executions,
        escalation with and without the rule; paired bootstrap (1,000 resamples of slurp_id, seed 42).
Part 2  all SLURP test clips (large-v3, gate passed): Tier A share, silent failures, false escalations.
Part 3  out-of-domain: 300 Svarah clips transcribed by large-v3 (cache/j5/svarah_lv3.jsonl, scripts/j5_svarah_lv3.py):
        share sent to Tier A (i.e. executed) with and without the rule. Skipped until all 300 are present.
Writes results/J5/{route_e4.csv, route_slurp_test.csv, route_svarah.csv}.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import j4_e4_system as E  # noqa: E402
import j4_e4_latency as L  # noqa: E402  (registers J_lap, cap_tau)
from aria.features import clip_features  # noqa: E402
from aria.router_p3 import RouterBundle  # noqa: E402
from aria.tier_a import TierA  # noqa: E402
from j5_ood import GATE, rule_fires  # noqa: E402

OUT = ROOT / "results/J5"
LV3 = E.LV3
C = 5.0


def operating_points(calib, router):
    """name -> (policy, taus per seed); calib = the J_lap calibration Side without the rule."""
    cs, per = calib, calib.routers[router]
    rd, wr = cs.risk == "read", cs.risk == "write"
    ops = {"tau_0": ("global", [{"global": 0.0}] * len(per))}
    for cap in L.CAPS:
        ops[f"esc_cap_{cap:.2f}"] = ("global", [{"global": L.cap_tau(r["s"], cs.yA, cs.yB, cap)} for r in per])
    ops["brief"] = ("risk", [r["tau"][C] for r in per])
    ops["system"] = ("risk", [{"read": E.system_tau(r["s"][rd], cs.yA[rd], cs.yB[rd], cs.typB[rd], C),
                               "write": E.system_tau(r["s"][wr], cs.yA[wr], cs.yB[wr], cs.typB[wr], C)} for r in per])
    return ops


def bundles():
    return {r: [RouterBundle(LV3 / "domains/slurp" / f) for f in fs] for r, fs in E.ROUTERS.items()}


def scores(bs, F, seqs):
    """F: DataFrame with the 11 features; returns router -> [s per seed]."""
    return {r: [b.calibrated(b.raw(F[b.features].to_numpy(), seqs if b.b.get("weights_file") else None)) for b in per]
            for r, per in bs.items()}


def to_a(s, parsed, risk, policy, t):
    return parsed & (s >= E.tau_vec(t, risk, policy))


def main():
    ch = json.loads((OUT / "choice.json").read_text())["chosen"]
    v = (ch["words"], ch["scope"], ch["slot"])
    tier = TierA.load(LV3 / "domains/slurp")
    risk_map = json.loads((LV3 / "domains/slurp/risk.json").read_text())["classes"]
    feat = pd.read_parquet(LV3 / "cache/features/slurp.parquet").set_index("id")

    # ---- Part 1: E4 replay ----
    t_ids = json.loads((ROOT / "data/manifests/tierb_sample_slurp.json").read_text())["ids"]
    c_ids = json.loads((ROOT / "data/manifests/tierb_sample_slurp_calib.json").read_text())["ids"]
    man = E.manifest(t_ids + c_ids)
    boots = E.boot_index(np.array([str(man[i]["slurp_id"]) for i in t_ids]))
    test, calib = E.Side("J_lap", "test", t_ids, man), E.Side("J_lap", "calib", c_ids, man)
    ops = {r: operating_points(calib, r) for r in E.ROUTERS}
    fired = np.array([rule_fires(tier.parse(feat.loc[i, "asr_text"]), tier, *v) for i in t_ids])
    print(f"E4 sample: rule fires on {fired.sum()}/600; Tier A right on {test.yA[fired].sum()}, "
          f"Tier B right on {test.yB[fired].sum()}")
    rows = []
    for r in E.ROUTERS:
        for op, (policy, taus) in ops[r].items():
            pcs = {}
            for rule in (False, True):
                acc = {k: [] for k in ("sys_exec", "wrong_exec", "escalated")}
                for q, t in zip(test.routers[r], taus):
                    a = to_a(q["s"], test.parsed & ~(fired & rule), test.risk, policy, t)
                    wrongB = (test.typB == "PLAN") & (test.yB == 0)
                    acc["sys_exec"].append(np.where(a, test.yA, test.yB))
                    acc["wrong_exec"].append(np.where(a, test.yA == 0, wrongB))
                    acc["escalated"].append(~a)
                pcs[rule] = {k: np.mean(np.array(x, float), axis=0) for k, x in acc.items()}
            d, lo, hi, p = E.paired(pcs[True]["sys_exec"], pcs[False]["sys_exec"], boots)
            w = E.paired(pcs[True]["wrong_exec"], pcs[False]["wrong_exec"], boots)
            rows.append({"router": r, "op": op, "y_exec_before": round(pcs[False]["sys_exec"].mean(), 4),
                         "y_exec_after": round(pcs[True]["sys_exec"].mean(), 4), "delta": d, "ci_lo": lo, "ci_hi": hi, "p": p,
                         "wrong_before": round(pcs[False]["wrong_exec"].mean(), 4),
                         "wrong_after": round(pcs[True]["wrong_exec"].mean(), 4), "wrong_delta": w[0], "wrong_p": w[3],
                         "esc_before": round(pcs[False]["escalated"].mean(), 4),
                         "esc_after": round(pcs[True]["escalated"].mean(), 4)})
    E.write_csv(OUT / "route_e4.csv", rows)
    print(pd.DataFrame(rows).to_string(index=False))

    # ---- Part 2: all SLURP test clips ----
    bs = bundles()
    f = feat[(feat.split == "test") & (feat.gate_pass == 1)].reset_index()
    z = np.load(LV3 / "cache/seq/slurp.npz")
    X, off, pos = z["X"], z["offsets"], {c: i for i, c in enumerate(z["ids"])}
    sc = scores(bs, f, [X[off[pos[i]]:off[pos[i] + 1]] for i in f.id])
    parsed = f.no_parse.to_numpy() == 0
    y = np.where(parsed, f.y_exec.to_numpy(int), 0)
    risk = f.pred_intent.map(risk_map).fillna("write").to_numpy()
    fire = np.array([rule_fires(tier.parse(t), tier, *v) for t in f.asr_text])
    rows = []
    for r in E.ROUTERS:
        for op, (policy, taus) in ops[r].items():
            row = {"router": r, "op": op, "n": len(f)}
            for tag, rule in (("before", False), ("after", True)):
                A = [to_a(s, parsed & ~(fire & rule), risk, policy, t) for s, t in zip(sc[r], taus)]
                row[f"tier_a_share_{tag}"] = round(float(np.mean([a.mean() for a in A])), 4)
                row[f"silent_fail_{tag}"] = round(float(np.mean([(a & (y == 0)).mean() for a in A])), 4)
                row[f"false_esc_{tag}"] = round(float(np.mean([(~a & (y == 1)).mean() for a in A])), 4)
            rows.append(row)
    E.write_csv(OUT / "route_slurp_test.csv", rows)
    print(pd.DataFrame(rows).to_string(index=False))

    # ---- Part 3: Svarah, large-v3 ----
    path = ROOT / "cache/j5/svarah_lv3.jsonl"
    recs = [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []
    if len(recs) < 300:
        print(f"Part 3 skipped: {len(recs)}/300 Svarah clips transcribed")
        return
    recs = [d for d in recs if d["text"].strip() and d["p_ns"] < GATE]
    P = [tier.parse(d["text"]) for d in recs]
    fx = [clip_features(d, p) for d, p in zip(recs, P)]
    F, seqs = pd.DataFrame([q[0] for q in fx]), [q[1] for q in fx]
    sc = scores(bs, F, seqs)
    parsed = np.array([not p.no_parse for p in P])
    fire = np.array([rule_fires(p, tier, *v) for p in P])
    risk = np.array([risk_map.get(p.intent, "write") for p in P])
    print(f"Svarah large-v3: {len(recs)} clips past the gate, NO_PARSE {1 - parsed.mean():.4f} -> "
          f"{1 - (parsed & ~fire).mean():.4f}")
    rows = []
    for r in E.ROUTERS:
        for op, (policy, taus) in ops[r].items():
            A = {g: np.mean([to_a(s, parsed & ~(fire & g), risk, policy, t) for s, t in zip(sc[r], taus)], axis=0)
                 for g in (False, True)}
            rows.append({"router": r, "op": op, "n": len(recs), "executed_by_tier_a_before": round(float(A[False].mean()), 4),
                         "executed_by_tier_a_after": round(float(A[True].mean()), 4),
                         "write_before": round(float((A[False] * (risk == "write")).mean()), 4),
                         "write_after": round(float((A[True] * (risk == "write")).mean()), 4)})
    E.write_csv(OUT / "route_svarah.csv", rows)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
