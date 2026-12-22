"""E-A: the journal system on the WHOLE SLURP test set (reviewer 1, point 4), with taus chosen on the whole
calibration split. Reuses the route rule, per-clip outcomes and tau rules of j4_e4_system.py / j4_e4_latency.py.

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/ea_full_system.py            # needs the E-A answers
    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/ea_full_system.py --sample   # self-test on the 600+600
        sample clips with the J4 answer files: must reproduce results/J4E4 for system J

System J: large-v3 + Tier A on large-v3 + lv3_full routers (R2; R3 = 5 seeds, outcomes averaged) + fine-tuned 7B
(Kaggle 2 x T4, fp16) answers on large-v3 text. Population: every test clip that passes the speech gate (13,070 of
13,078; the 8 others are asked to repeat and never reach either tier). Clips without a Tier A parse go to Tier B.
Taus, all chosen on the calibration split (10,125 gate-passing clips), nothing on test:
  system  argmin c_sf * wrong + c_fe * no action, c_fe = 1, c_sf swept over C_SF_SWEEP (reviewer 3: why 5?)
  brief   the router bundle's own calibration taus (Tier A outcomes only), c_sf in {2, 5, 10}
  cap e   one global tau: best calib y_plan with calib escalation share <= e, e in {0.10, 0.25, 0.50, 0.75}
Time per command (laptop CPU means, results/J4E4/latency_inputs.json "J_lap"): ASR + parse + route + escalated
share x the Q4 fine-tuned 7B call (the accuracy here uses the fp16 T4 answers; Q4 vs fp16 was n.s. on the sample).
Wrong actions on "write" commands (risk.json): a wrong plan executed whose intent is write-class (reviewer 1, point 5).
Bootstrap: 1,000 resamples of utterances (slurp_id), seed 42, paired across operating points.
Also: s-decile table (Tier A right vs Tier B right), oracle gap, reproducibility of the 1,200 sample answers inside
the whole-set run, and the 600-clip sample estimate next to the whole-population value (reviewer 3).
Writes results/EA/{summary, cost_sensitivity, curve, s_bins, oracle_gap, comparisons, repro_sample, sample_vs_full}.csv

--j5: the deployed configuration. Tier A runs with the J5 out-of-domain check on (TierA.load(..., ood_check=True), the
code path the demo uses): a clip it fires on becomes NO_PARSE and goes to Tier B, on calib (so the taus are chosen
with the check on) and on test. Routers are not retrained. Writes results/EA_j5/ (taus.json there is what the demo
reads).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import j4_e4_system as E  # noqa: E402
from j4_e4_latency import cap_tau  # noqa: E402

KG = ROOT / "cache_kaggle" / "tierb"
FULL = {"test": KG / "slurp_test_all_qwen2.5-7b-ft@large-v3.jsonl", "calib": KG / "slurp_calib_all_qwen2.5-7b-ft@large-v3.jsonl"}
SAMPLE = {"test": KG / "slurp_qwen2.5-7b-ft@large-v3.jsonl", "calib": KG / "slurp_calib_qwen2.5-7b-ft@large-v3.jsonl"}
C_SF_SWEEP = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0]
CAPS = [0.10, 0.25, 0.50, 0.75]
LAT = json.loads((ROOT / "results/J4E4/latency_inputs.json").read_text())["J_lap"]


def latency(router, esc):
    return LAT["asr_s"] + LAT["parse_s"] + (LAT["route_s"][router] if router else 0.0) + float(esc.mean()) * LAT["tierb_s"]


def executed_risk(side, router_s, tau, risk_map, tb, ids):
    """Risk class of the plan that is executed per clip (Tier A's intent if routed to A, Tier B's if escalated)."""
    toA = router_s >= tau
    rb = np.array([risk_map.get(tb[i].get("intent"), "write") if tb[i].get("type") == "PLAN" else "none" for i in ids],
                  dtype=object)
    return np.where(toA, side.risk, rb)


def side_name(side, test):
    return "test" if side is test else "calib"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--j5", action="store_true", help="Tier A with the J5 out-of-domain check on (deployed config)")
    a = ap.parse_args()
    out_dir = ROOT / "results" / (("EA_selftest" if a.sample else "EA") + ("_j5" if a.j5 else ""))
    files = SAMPLE if a.sample else FULL
    for p in files.values():
        if not p.exists():
            raise SystemExit(f"missing {p}: download the E-A output from Kaggle first")
    feat = pd.read_parquet(E.LV3 / "cache/features/slurp.parquet")
    if a.sample:
        t_ids = json.loads((ROOT / "data/manifests/tierb_sample_slurp.json").read_text())["ids"]
        c_ids = json.loads((ROOT / "data/manifests/tierb_sample_slurp_calib.json").read_text())["ids"]
    else:
        t_ids = feat[(feat.split == "test") & (feat.gate_pass == 1)].id.tolist()
        c_ids = feat[(feat.split == "calib") & (feat.gate_pass == 1)].id.tolist()
    E.SYSTEMS["J_full"] = dict(base=E.LV3, tierb=files, desc="journal system, whole split" if not a.sample else "self-test")
    man = E.manifest(t_ids + c_ids)
    boots = E.boot_index(np.array([str(man[i]["slurp_id"]) for i in t_ids]))
    test, calib = E.Side("J_full", "test", t_ids, man), E.Side("J_full", "calib", c_ids, man)
    risk_map = json.loads((E.LV3 / "domains/slurp/risk.json").read_text())["classes"]
    tb_test = E.answers(files["test"])
    if a.j5:
        from aria.tier_a import TierA
        tier = TierA.load(E.LV3 / "domains/slurp", ood_check=True)
        fa = feat.set_index("id")
        for side, ids in ((test, t_ids), (calib, c_ids)):
            fired = np.array([bool(side.parsed[k]) and tier.parse(fa.loc[i, "asr_text"]).no_parse
                              for k, i in enumerate(ids)])
            side.parsed = side.parsed & ~fired
            side.yA = np.where(side.parsed, side.yA, 0)
            side.n_no_parse += int(fired.sum())
            for per in side.routers.values():
                for r in per:
                    r["s"] = np.where(side.parsed, r["s"], -1.0)
            print(f"J5 check fired on {int(fired.sum())} {side_name(side, test)} clips")
    print(f"test {len(t_ids)} clips (no parse {test.n_no_parse}); Tier A {test.yA.mean():.4f}, Tier B {test.yB.mean():.4f}"
          f" | calib {len(c_ids)} (no parse {calib.n_no_parse}); Tier B {calib.yB.mean():.4f}")

    # ---- taus on calib ----
    taus = {}
    for router, seeds in calib.routers.items():
        rd, wr = calib.risk == "read", calib.risk == "write"
        taus[router] = []
        for r in seeds:
            s = r["s"]
            t = {f"system_{c}": {"global": E.system_tau(s, calib.yA, calib.yB, calib.typB, c),
                                 "read": E.system_tau(s[rd], calib.yA[rd], calib.yB[rd], calib.typB[rd], c),
                                 "write": E.system_tau(s[wr], calib.yA[wr], calib.yB[wr], calib.typB[wr], c)}
                 for c in C_SF_SWEEP}
            for c in (2.0, 5.0, 10.0):
                t[f"brief_{c}"] = r["tau"][c]
            for e in CAPS:
                g = cap_tau(s, calib.yA, calib.yB, e)
                t[f"cap_{e:.2f}"] = {"global": g, "read": g, "write": g}
            taus[router].append(t)

    rows, pcs, by_key = [], {}, {}
    n = len(test.yA)
    a_only = E.per_clip(test.yA, np.ones(n), np.zeros(n), test.yB, test.typB)
    npz = ~test.parsed
    a_only["wrong_exec"][npz], a_only["silent_failure"][npz], a_only["no_exec"][npz] = 0.0, 0.0, 1.0
    refs = {"tier_a_only": a_only, "tier_b_only": E.per_clip(test.yA, np.zeros(n), np.ones(n), test.yB, test.typB)}
    refs["oracle"] = E.oracle_pc(test.yA, test.yB)

    def add(key, router, rule, policy, c_sf, pc, tau_mean, esc_lat, wrong_write):
        pcs[key] = pc
        row = {"router": router, "rule": rule, "policy": policy, "c_sf": c_sf, "tau": tau_mean,
               **{k: round(float(pc[k].mean()), 4) for k in E.METRICS}}
        for m in ("sys_exec", "wrong_exec", "no_exec", "escalated"):
            row[f"{m}_ci_lo"], row[f"{m}_ci_hi"] = E.ci(pc[m], boots)
        row["wrong_write"] = round(float(wrong_write.mean()), 4) if wrong_write is not None else None
        row["mean_latency_s"] = round(esc_lat, 3)
        rows.append(row)
        by_key[key] = row

    for ref, pc in refs.items():
        esc = pc["escalated"]
        ww = None
        if ref != "oracle":
            tau0 = np.zeros(n) if ref == "tier_a_only" else np.ones(n)
            s0 = np.ones(n) if ref == "tier_a_only" else np.zeros(n)
            er = executed_risk(test, s0, tau0, risk_map, tb_test, t_ids)
            ww = pc["wrong_exec"] * (er == "write")
        add(("none", ref), "none", ref, ref, None, pc, None, latency(None, esc) if ref != "oracle" else float("nan"), ww)
    for router in E.ROUTERS:
        rules = [(f"system_{c}", c, pol) for c in C_SF_SWEEP for pol in ("global", "risk")]
        rules += [(f"brief_{c}", c, pol) for c in (2.0, 5.0, 10.0) for pol in ("global", "risk")]
        rules += [(f"cap_{e:.2f}", None, "global") for e in CAPS]
        for rule, c_sf, pol in rules:
            ts = [t[rule] for t in taus[router]]
            runs, ww = [], []
            for r, t in zip(test.routers[router], ts):
                tv = E.tau_vec(t, test.risk, pol)
                pc1 = E.per_clip(test.yA, r["s"], tv, test.yB, test.typB)
                runs.append(pc1)
                ww.append(pc1["wrong_exec"] * (executed_risk(test, r["s"], tv, risk_map, tb_test, t_ids) == "write"))
            pc = {k: np.mean([q[k] for q in runs], axis=0) for k in E.METRICS}
            tau_mean = round(float(np.mean([t["global"] for t in ts])), 4)
            add((router, rule, pol), router, rule.rsplit("_", 1)[0], pol, c_sf if c_sf else rule, pc, tau_mean,
                latency(router, pc["escalated"]), np.mean(ww, axis=0))
    out_dir.mkdir(parents=True, exist_ok=True)
    # per-seed taus (R2: one bundle; R3: seeds 42-46), chosen on the whole calibration split: the demo reads these
    (out_dir / "taus.json").write_text(json.dumps({
        "what": "taus chosen on the calibration split (no test data), per router bundle file",
        "bundles": {router: [r["file"] for r in calib.routers[router]] for router in calib.routers},
        "taus": taus}, indent=1))
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame([r for r in rows if r["rule"] == "system"]).to_csv(out_dir / "cost_sensitivity.csv", index=False)

    # ---- comparisons (paired) ----
    comp = []
    pairs = [(("R3", "cap_0.75", "global"), ("none", "tier_b_only")), (("R2", "cap_0.75", "global"), ("none", "tier_b_only")),
             (("R3", "cap_0.50", "global"), ("none", "tier_b_only")), (("R3", "system_5.0", "global"), ("none", "tier_b_only")),
             (("R2", "system_5.0", "global"), ("none", "tier_b_only")), (("R3", "system_5.0", "risk"), ("none", "tier_b_only")),
             (("none", "tier_b_only"), ("none", "tier_a_only")), (("R3", "cap_0.75", "global"), ("R2", "cap_0.75", "global"))]
    for ka, kb in pairs:
        for m in ("sys_exec", "wrong_exec", "escalated"):
            d, lo, hi, p = E.paired(pcs[ka][m], pcs[kb][m], boots)
            comp.append({"a": " ".join(ka), "b": " ".join(kb), "metric": m, "a_value": round(float(pcs[ka][m].mean()), 4),
                         "b_value": round(float(pcs[kb][m].mean()), 4), "delta": d, "ci_lo": lo, "ci_hi": hi, "p": p})
    pd.DataFrame(comp).to_csv(out_dir / "comparisons.csv", index=False)

    # ---- curve: one global tau 0..1 step 0.05 ----
    curve = []
    for router in E.ROUTERS:
        for t in E.CURVE_TAUS:
            ts = [{"global": float(t), "read": float(t), "write": float(t)}] * len(test.routers[router])
            pc = E.run(test, router, ts, "global")
            curve.append({"router": router, "tau": float(t), **{k: round(float(pc[k].mean()), 4) for k in E.METRICS},
                          "mean_latency_s": round(latency(router, pc["escalated"]), 3)})
    pd.DataFrame(curve).to_csv(out_dir / "curve.csv", index=False)

    # ---- s deciles and oracle gap ----
    sb, og = [], []
    for router, seeds in test.routers.items():
        s = np.mean([r["s"] for r in seeds], axis=0)
        par = test.parsed
        ss, yA, yB = s[par], test.yA[par], test.yB[par]
        dec = np.minimum((np.argsort(np.argsort(ss, kind="stable"), kind="stable") * 10) // len(ss), 9)
        for d in range(10):
            k = dec == d
            sb.append({"router": router, "s_decile": d + 1, "n": int(k.sum()), "s_min": round(float(ss[k].min()), 4),
                       "s_max": round(float(ss[k].max()), 4), "tier_a_right": round(float(yA[k].mean()), 4),
                       "tier_b_right": round(float(yB[k].mean()), 4), "a_only": int((yA[k] & ~yB[k].astype(bool)).sum()),
                       "b_only": int((yB[k] & ~yA[k].astype(bool)).sum()), "both": int((yA[k] & yB[k]).sum()),
                       "neither": int(((yA[k] == 0) & (yB[k] == 0)).sum())})
        og.append({"router": router, "n": n, "tier_a": round(float(test.yA.mean()), 4), "tier_b": round(float(test.yB.mean()), 4),
                   "oracle": round(float(np.maximum(test.yA, test.yB).mean()), 4),
                   "both": int(((test.yA == 1) & (test.yB == 1)).sum()), "a_only": int(((test.yA == 1) & (test.yB == 0)).sum()),
                   "b_only": int(((test.yA == 0) & (test.yB == 1)).sum()), "neither": int(((test.yA == 0) & (test.yB == 0)).sum())})
    pd.DataFrame(sb).to_csv(out_dir / "s_bins.csv", index=False)
    pd.DataFrame(og).to_csv(out_dir / "oracle_gap.csv", index=False)

    if not a.sample:
        # ---- reproducibility: the 1,200 sample clips inside the whole-set run vs the J4 answers ----
        rep = []
        for split in ("test", "calib"):
            full, samp = E.answers(FULL[split]), E.answers(SAMPLE[split])
            ids = [i for i in samp if i in full]
            same = sum(full[i].get("raw") == samp[i].get("raw") for i in ids)
            o_f = [E.plan_outcome(full[i], man.get(i, {}).get("gold_intent"), man.get(i, {}).get("gold_entities", []))["y_exec"]
                   if i in man else None for i in ids]
            o_s = [E.plan_outcome(samp[i], man.get(i, {}).get("gold_intent"), man.get(i, {}).get("gold_entities", []))["y_exec"]
                   if i in man else None for i in ids]
            agree = sum(x == y for x, y in zip(o_f, o_s))
            rep.append({"split": split, "clips": len(ids), "identical_raw_answer": same,
                        "identical_share": round(same / len(ids), 4), "same_y_plan": agree,
                        "y_plan_sample_run": round(float(np.mean(o_s)), 4), "y_plan_whole_run": round(float(np.mean(o_f)), 4)})
        pd.DataFrame(rep).to_csv(out_dir / "repro_sample.csv", index=False)
        print(pd.DataFrame(rep).to_string(index=False))
        # ---- the 600-clip sample estimate next to the whole-population value (J4E4 has no J5 check) ----
    if not a.sample and not a.j5:
        J4 = pd.read_csv(ROOT / "results/J4E4/latency_summary.csv")
        J4 = J4[J4.system == "J"]
        sv = []
        for (router, rule, pol), key in ((("none", "tier_a_only", "-"), ("none", "tier_a_only")),
                                         (("none", "tier_b_only", "-"), ("none", "tier_b_only")),
                                         (("R3", "esc_cap_0.75", "global"), ("R3", "cap_0.75", "global")),
                                         (("R3", "esc_cap_0.50", "global"), ("R3", "cap_0.50", "global")),
                                         (("R2", "system", "global"), ("R2", "system_5.0", "global")),
                                         (("R3", "system", "risk"), ("R3", "system_5.0", "risk"))):
            q = J4[(J4.router == router) & (J4.rule == rule) & ((J4.policy == pol) | (pol == "-"))]
            if rule == "system":
                q = q[q.c_sf == 5.0]
            if len(q) == 0:
                continue
            q = q.iloc[0]
            f = by_key[key]
            sv.append({"operating_point": " ".join(key), "sample_600_y_plan": q.sys_exec, "sample_ci": f"[{q.sys_exec_ci_lo}, {q.sys_exec_ci_hi}]",
                       "whole_y_plan": f["sys_exec"], "whole_ci": f"[{f['sys_exec_ci_lo']}, {f['sys_exec_ci_hi']}]",
                       "sample_escalated": q.escalated, "whole_escalated": f["escalated"]})
        pd.DataFrame(sv).to_csv(out_dir / "sample_vs_full.csv", index=False)
        print(pd.DataFrame(sv).to_string(index=False))
    # per-clip outcomes (test, clip order = t_ids) for paired comparisons across runs (e.g. scripts/ea_j5_diff.py)
    np.savez_compressed(out_dir / "per_clip.npz", ids=np.array(t_ids),
                        **{f"{m}|{'|'.join(map(str, k))}": pcs[k][m] for k in pcs
                           for m in ("sys_exec", "wrong_exec", "escalated")})
    show = [r for r in rows if r["rule"] in ("tier_a_only", "tier_b_only", "oracle", "cap") or
            (r["rule"] == "system" and r["c_sf"] == 5.0)]
    print(pd.DataFrame(show)[["router", "rule", "policy", "c_sf", "tau", "sys_exec", "sys_exec_ci_lo", "sys_exec_ci_hi",
                              "wrong_exec", "wrong_write", "escalated", "mean_latency_s"]].to_string(index=False))
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
