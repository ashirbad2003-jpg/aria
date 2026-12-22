"""J4-E4 with laptop latency: accuracy vs response time for the journal system, Paper 3's E4 latency formula.

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/j4_e4_latency.py

Systems (same 600 test-sample clips and route rule as scripts/j4_e4_system.py, whose Side/run code is reused):
  P3     Paper 3: small.en + P3 routers + prompt-only qwen2.5:7b-instruct
  J      journal, Tier B answers from Kaggle (2 x T4, fp16)
  J_lap  journal as it runs on the laptop: Tier B answers from the Q4_K_M GGUF in Ollama
         (cache/latency_journal/tierb.jsonl). No Q4 calib run exists, so taus chosen on calib use the T4 calib answers.
Latency per command (Paper 3 e4_replay.summarise): ASR mean + parse/features mean + route mean + escalated share x
Tier B mean call, all laptop CPU means:
  P3   aria_p3/results/latency.csv (small.en 500 clips) + aria_p3/results/tierb/latency_dev_v3.csv (7B, 20 dev calls)
  J*   results/latency_journal.csv (large-v3 500 clips; Q4 fine-tuned 7B, the 600 test-sample calls)
J_lap also gets mean_latency_perclip_s: the same sum but with each escalated clip's own measured Q4 call time.
Operating points (nothing fitted on test):
  system / brief taus at c_sf in {2, 5, 10} (as j4_e4_system.py), global and risk policy;
  escalation cap e in {0.10, 0.25, 0.50, 0.75}: one global tau chosen on the 600 calib clips as the tau with the
    highest calib system y_exec among taus whose calib escalation share is <= e (grid 0..1 step 0.01; ties -> lowest tau);
  references: Tier A only, Tier B only.
Curve: one global tau, 0..1 step 0.05 (test, descriptive).
Writes results/J4E4/latency_summary.csv, latency_curve.csv, latency_comparisons.csv.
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
from aria.router_p3 import TAU_GRID  # noqa: E402

OUT = ROOT / "results" / "J4E4"
P3_ROOT = Path("D:/voice rag/aria_p3")
CAPS = [0.10, 0.25, 0.50, 0.75]

E.SYSTEMS["J_lap"] = dict(base=E.LV3, tierb={"test": ROOT / "cache/latency_journal/tierb.jsonl",
                                             "calib": ROOT / "cache_kaggle/tierb/slurp_calib_qwen2.5-7b-ft@large-v3.jsonl"},
                          desc="large-v3 + lv3_full routers + fine-tuned 7B Q4_K_M on the laptop (calib taus from T4 answers)")
NAMES = ["P3", "J", "J_lap"]


def lat_table(path_stage, tierb_s):
    lat = pd.read_csv(path_stage).set_index("stage")
    return {"asr_s": float(lat.loc["asr", "mean"]), "parse_s": float(lat.loc["parse_features", "mean"]) / 1000,
            "route_s": {"R2": float(lat.loc["route_R2", "mean"]) / 1000, "R3": float(lat.loc["route_R3", "mean"]) / 1000},
            "tierb_s": tierb_s}


def latencies():
    p3_tb = pd.read_csv(P3_ROOT / "results/tierb/latency_dev_v3.csv")
    p3_tb = float(p3_tb[p3_tb.model == "qwen2.5:7b-instruct"].iloc[-1]["mean_s"])
    j = pd.read_csv(ROOT / "results/latency_journal.csv").set_index("stage")
    j_tb = float(j.loc["tier_b_ft7b_q4km", "mean"])
    jl = lat_table(ROOT / "results/latency_journal.csv", j_tb)
    return {"P3": lat_table(P3_ROOT / "results/latency.csv", p3_tb), "J": jl, "J_lap": jl}


def mean_latency(lat, router, esc):
    return lat["asr_s"] + lat["parse_s"] + (lat["route_s"][router] if router else 0.0) + float(esc.mean()) * lat["tierb_s"]


def cap_tau(s, yA, yB, cap):
    best, best_v = None, None
    for t in TAU_GRID:
        toA = s >= t
        if (~toA).mean() > cap + 1e-12:
            continue
        v = np.where(toA, yA, yB).mean()
        if best_v is None or v > best_v + 1e-12:
            best, best_v = float(t), v
    return best


def main():
    t_ids = json.loads((ROOT / "data/manifests/tierb_sample_slurp.json").read_text())["ids"]
    c_ids = json.loads((ROOT / "data/manifests/tierb_sample_slurp_calib.json").read_text())["ids"]
    man = E.manifest(t_ids + c_ids)
    boots = E.boot_index(np.array([str(man[i]["slurp_id"]) for i in t_ids]))
    lat = latencies()
    q4 = E.answers(ROOT / "cache/latency_journal/tierb.jsonl")
    q4_lat = np.array([q4[i]["latency_s"] for i in t_ids])
    test = {n: E.Side(n, "test", t_ids, man) for n in NAMES}
    calib = {n: E.Side(n, "calib", c_ids, man) for n in NAMES}

    pcs, rows = {}, []

    def add(name, router, rule, c_sf, policy, pc, taus=None):
        pcs[(name, router, rule, c_sf, policy)] = pc
        row = {"system": name, "router": router, "rule": rule, "policy": policy, "c_sf": c_sf,
               "tau": None if taus is None else json.dumps(taus)}
        row.update({k: round(float(pc[k].mean()), 4) for k in ("sys_exec", "wrong_exec", "no_exec", "escalated",
                                                              "silent_failure", "false_escalation")})
        row["sys_exec_ci_lo"], row["sys_exec_ci_hi"] = E.ci(pc["sys_exec"], boots)
        row["mean_latency_s"] = round(mean_latency(lat[name], router if router != "none" else None, pc["escalated"]), 3)
        row["mean_latency_perclip_s"] = (round(lat[name]["asr_s"] + lat[name]["parse_s"]
                                               + (lat[name]["route_s"][router] if router != "none" else 0.0)
                                               + float((pc["escalated"] * q4_lat).mean()), 3) if name == "J_lap" else None)
        rows.append(row)

    for name in NAMES:
        side, cs = test[name], calib[name]
        n = len(side.yA)
        a_only = E.per_clip(side.yA, np.ones(n), np.zeros(n), side.yB, side.typB)
        npz = ~side.parsed
        a_only["wrong_exec"][npz], a_only["silent_failure"][npz], a_only["no_exec"][npz] = 0.0, 0.0, 1.0
        a_only["escalated"][:] = 0.0
        add(name, "none", "tier_a_only", None, "-", a_only)
        add(name, "none", "tier_b_only", None, "-", E.per_clip(side.yA, np.zeros(n), np.ones(n), side.yB, side.typB))
        for router in E.ROUTERS:
            rd, wr = cs.risk == "read", cs.risk == "write"
            for c_sf in E.C_SF:
                sys_t = [{"global": E.system_tau(r["s"], cs.yA, cs.yB, cs.typB, c_sf),
                          "read": E.system_tau(r["s"][rd], cs.yA[rd], cs.yB[rd], cs.typB[rd], c_sf),
                          "write": E.system_tau(r["s"][wr], cs.yA[wr], cs.yB[wr], cs.typB[wr], c_sf)}
                         for r in cs.routers[router]]
                brief_t = [r["tau"][c_sf] for r in side.routers[router]]
                for rule, ts in (("system", sys_t), ("brief", brief_t)):
                    for policy in ("risk", "global"):
                        mt = {k: round(float(np.mean([t[k] for t in ts])), 4) for k in ("global", "read", "write")}
                        add(name, router, rule, c_sf, policy, E.run(side, router, ts, policy), mt)
            for cap in CAPS:
                ts = [{"global": cap_tau(r["s"], cs.yA, cs.yB, cap)} for r in cs.routers[router]]
                ts = [dict(t, read=t["global"], write=t["global"]) for t in ts]
                add(name, router, f"esc_cap_{cap:.2f}", None, "global", E.run(side, router, ts, "global"),
                    {"global": round(float(np.mean([t["global"] for t in ts])), 4)})
    E.write_csv(OUT / "latency_summary.csv", rows)

    comp = []
    for (a, b) in (("J_lap", "J"), ("J_lap", "P3")):
        for router in E.ROUTERS:
            for key in [("system", 5.0, "risk"), ("brief", 5.0, "risk")] + [(f"esc_cap_{c:.2f}", None, "global") for c in CAPS]:
                pa, pb = pcs[(a, router, key[0], key[1], key[2])], pcs[(b, router, key[0], key[1], key[2])]
                d, lo, hi, p = E.paired(pa["sys_exec"], pb["sys_exec"], boots)
                comp.append({"a": a, "b": b, "router": router, "rule": key[0], "c_sf": key[1], "policy": key[2],
                             "a_sys_exec": round(float(pa["sys_exec"].mean()), 4),
                             "b_sys_exec": round(float(pb["sys_exec"].mean()), 4), "delta": d, "ci_lo": lo, "ci_hi": hi,
                             "p": p})
        for ref in ("tier_a_only", "tier_b_only"):
            pa, pb = pcs[(a, "none", ref, None, "-")], pcs[(b, "none", ref, None, "-")]
            d, lo, hi, p = E.paired(pa["sys_exec"], pb["sys_exec"], boots)
            comp.append({"a": a, "b": b, "router": "none", "rule": ref, "c_sf": None, "policy": "-",
                         "a_sys_exec": round(float(pa["sys_exec"].mean()), 4),
                         "b_sys_exec": round(float(pb["sys_exec"].mean()), 4), "delta": d, "ci_lo": lo, "ci_hi": hi, "p": p})
    for router in E.ROUTERS:       # J_lap at each cap vs its own Tier B only
        pb = pcs[("J_lap", "none", "tier_b_only", None, "-")]
        for c in CAPS:
            pa = pcs[("J_lap", router, f"esc_cap_{c:.2f}", None, "global")]
            d, lo, hi, p = E.paired(pa["sys_exec"], pb["sys_exec"], boots)
            comp.append({"a": f"J_lap {router} esc_cap_{c:.2f}", "b": "J_lap tier_b_only", "router": router,
                         "rule": f"esc_cap_{c:.2f}", "c_sf": None, "policy": "global",
                         "a_sys_exec": round(float(pa["sys_exec"].mean()), 4),
                         "b_sys_exec": round(float(pb["sys_exec"].mean()), 4), "delta": d, "ci_lo": lo, "ci_hi": hi, "p": p})
    E.write_csv(OUT / "latency_comparisons.csv", comp)

    curve = []
    for name in NAMES:
        side = test[name]
        for router in E.ROUTERS:
            for t in E.CURVE_TAUS:
                ts = [{"global": float(t), "read": float(t), "write": float(t)}] * len(side.routers[router])
                pc = E.run(side, router, ts, "global")
                curve.append({"system": name, "router": router, "tau": float(t),
                              "sys_exec": round(float(pc["sys_exec"].mean()), 4),
                              "wrong_exec": round(float(pc["wrong_exec"].mean()), 4),
                              "escalated": round(float(pc["escalated"].mean()), 4),
                              "mean_latency_s": round(mean_latency(lat[name], router, pc["escalated"]), 3),
                              "mean_latency_perclip_s": (round(lat[name]["asr_s"] + lat[name]["parse_s"]
                                                               + lat[name]["route_s"][router]
                                                               + float((pc["escalated"] * q4_lat).mean()), 3)
                                                         if name == "J_lap" else None)})
    E.write_csv(OUT / "latency_curve.csv", curve)
    (OUT / "latency_inputs.json").write_text(json.dumps(lat, indent=1))


if __name__ == "__main__":
    main()
