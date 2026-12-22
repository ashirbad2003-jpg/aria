"""J4-E4: the full journal system vs Paper 3's system, on the same 600 SLURP test clips (E4 replay).

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/j4_e4_system.py

Systems (route rule of the brief: Tier A if Tier A parsed and s >= tau(plan), else Tier B):
  P3        small.en ASR + Tier A + Paper 3 routers (domains/slurp) + prompt-only qwen2.5:7b-instruct (main)
  P3+ft     small.en ASR + Tier A + Paper 3 routers + fine-tuned 7B (Kaggle T4 answers on small.en text)
  P3+ft_A40 the same with the 1 Dec RunPod A40 answers (hardware check only)
  J         large-v3 ASR + Tier A on large-v3 + lv3_full routers (runs/lv3_full) + fine-tuned 7B on large-v3 text (T4)

Clips: data/manifests/tierb_sample_slurp.json (600 test) and tierb_sample_slurp_calib.json (600 calib); the same ids
for every system. Under large-v3, Tier A gives no parse on 3 test and 5 calib clips: they always go to Tier B.
The samples were stratified on Paper 3's R2 deciles, so the numbers are means over these fixed 600 clips (a paired
comparison), not a reweighted estimate of the large-v3 test population.

Taus (nothing is fitted on test):
  brief   the router bundle's calibration taus (Tier A outcomes only; c_sf in {2, 5, 10}, c_fe = 1)
  system  chosen on the 600 calib clips with that system's own Tier B calib answers:
          argmin c_sf * wrong executions + c_fe * non-executions, grid 0..1 step 0.01, ties -> lowest tau
  each as one global tau or one tau per risk class; R2, and R3 per seed (5 bundles, outcomes averaged).
Bootstrap: 1,000 resamples of utterances (slurp_id), seed 42, the same resamples for every system (paired).
Latency is not reported: large-v3 and the fine-tuned 7B have no laptop CPU timings yet.

Writes results/J4E4/{summary.csv, comparisons.csv, cost_curve.csv, system_tau.json, repro_check.csv}.
"""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from aria.router_p3 import RouterBundle, TAU_GRID  # noqa: E402
from tierb import plan_outcome  # noqa: E402

LV3 = ROOT / "runs" / "lv3_full"
P3_E4 = Path(r"D:/voice rag/aria_p3/results/E4/system_tau_test.csv")
OUT = ROOT / "results" / "J4E4"
SEED, N_BOOT = 42, 1000
C_SF = [2.0, 5.0, 10.0]
C_FE = 1.0
MAIN_CSF = 5.0
CURVE_TAUS = np.round(np.arange(0.0, 1.0001, 0.05), 2)
ROUTERS = {"R2": ["router_R2.json"], "R3": [f"router_R3_s{s}.json" for s in range(42, 47)]}
METRICS = ["sys_exec", "wrong_exec", "no_exec", "escalated", "silent_failure", "false_escalation",
           "recovered", "lost", "clarify", "refuse", "invalid"]

SYSTEMS = {
    "P3": dict(base=ROOT, tierb={"test": ROOT / "cache/tierb/slurp_qwen2.5-7b-instruct.jsonl",
                                 "calib": ROOT / "cache/tierb/slurp_calib_qwen2.5-7b-instruct.jsonl"},
               desc="small.en + P3 routers + prompt-only 7B"),
    "P3+ft": dict(base=ROOT, tierb={"test": ROOT / "cache_kaggle/tierb/slurp_qwen2.5-7b-ft.jsonl",
                                    "calib": ROOT / "cache_kaggle/tierb/slurp_calib_qwen2.5-7b-ft.jsonl"},
                  desc="small.en + P3 routers + fine-tuned 7B (T4)"),
    "P3+ft_A40": dict(base=ROOT, tierb={"test": ROOT / "cache/tierb/slurp_qwen2.5-7b-ft.jsonl",
                                        "calib": ROOT / "cache/tierb/slurp_calib_qwen2.5-7b-ft.jsonl"},
                      desc="small.en + P3 routers + fine-tuned 7B (A40, 1 Dec)"),
    "J": dict(base=LV3, tierb={"test": ROOT / "cache_kaggle/tierb/slurp_qwen2.5-7b-ft@large-v3.jsonl",
                               "calib": ROOT / "cache_kaggle/tierb/slurp_calib_qwen2.5-7b-ft@large-v3.jsonl"},
              desc="large-v3 + lv3_full routers + fine-tuned 7B on large-v3 (T4)"),
}
PAIRS = [("J", "P3"), ("J", "P3+ft"), ("P3+ft", "P3"), ("P3+ft", "P3+ft_A40")]


def manifest(ids):
    want = set(ids)
    return {r["id"]: r for r in map(json.loads, open(ROOT / "data/manifests/slurp.jsonl", encoding="utf-8"))
            if r["id"] in want}


def answers(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            out[d["id"]] = d
    return out


def boot_index(clusters):
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(SEED)
    return [np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))]) for _ in range(N_BOOT)]


class Side:
    """One system on one split: Tier A outcome, router scores (forced to Tier B on no parse), Tier B outcome."""

    def __init__(self, name, split, ids, man):
        cfg = SYSTEMS[name]
        base = cfg["base"]
        feat = pd.read_parquet(base / "cache/features/slurp.parquet").set_index("id").loc[ids].reset_index()
        assert (feat.split == split).all() and (feat.gate_pass == 1).all(), (name, split)
        self.n_no_parse = int((feat.no_parse == 1).sum())
        parsed = feat.no_parse.to_numpy() == 0
        self.parsed = parsed
        risk = json.loads((base / "domains/slurp/risk.json").read_text())["classes"]
        self.risk = feat.pred_intent.map(risk).fillna("write").to_numpy()
        self.yA = np.where(parsed, feat.y_exec.to_numpy(int), 0)
        z = np.load(base / "cache/seq/slurp.npz")
        X, off, sid = z["X"], z["offsets"], z["ids"]
        pos = {c: i for i, c in enumerate(sid)}
        seqs = [X[off[pos[c]]:off[pos[c] + 1]] if c in pos else np.zeros((0, X.shape[1]), X.dtype) for c in feat.id]
        self.routers = {}
        for rname, files in ROUTERS.items():
            per = []
            for f in files:
                b = RouterBundle(base / "domains/slurp" / f)
                s = b.calibrated(b.raw(feat[b.features].to_numpy(), seqs if b.b.get("weights_file") else None))
                s = np.where(parsed, s, -1.0)          # no parse -> always Tier B
                per.append({"file": f, "s": s, "tau": {c: b.tau(c) for c in C_SF}})
            self.routers[rname] = per
        tb = answers(cfg["tierb"][split])
        miss = [i for i in ids if i not in tb]
        assert not miss, (name, split, len(miss))
        o = [plan_outcome(tb[i], man[i]["gold_intent"], man[i]["gold_entities"]) for i in ids]
        self.yB = np.array([q["y_exec"] for q in o], int)
        self.typB = np.array([tb[i].get("type") for i in ids], dtype=object)
        self.hw = sorted({str(tb[i].get("hw")) for i in ids})


def per_clip(yA, s, tau, yB, typB):
    toA = s >= tau
    esc = ~toA
    planB = typB == "PLAN"
    out = {"sys_exec": np.where(toA, yA, yB), "wrong_exec": np.where(toA, yA == 0, planB & (yB == 0)),
           "no_exec": esc & ~planB, "escalated": esc, "silent_failure": toA & (yA == 0),
           "false_escalation": esc & (yA == 1), "recovered": esc & (yA == 0) & (yB == 1),
           "lost": esc & (yA == 1) & (yB == 0), "clarify": esc & (typB == "CLARIFY"),
           "refuse": esc & (typB == "REFUSE"), "invalid": esc & (typB == "INVALID")}
    return {k: v.astype(float) for k, v in out.items()}


def system_tau(s, yA, yB, typB, c_sf):
    planB = typB == "PLAN"
    best, best_cost = 0.0, None
    for t in TAU_GRID:
        toA = s >= t
        cost = c_sf * np.sum(np.where(toA, yA == 0, planB & (yB == 0))) + C_FE * np.sum(~toA & ~planB)
        if best_cost is None or cost < best_cost:
            best, best_cost = float(t), float(cost)
    return best


def tau_vec(t, risk, policy):
    return np.full(len(risk), t["global"]) if policy == "global" else np.where(risk == "read", t["read"], t["write"])


def run(side, router, taus_per_seed, policy):
    """Outcomes averaged over the router's seeds; taus_per_seed[k] = {'global','read','write'}."""
    runs = [per_clip(side.yA, r["s"], tau_vec(t, side.risk, policy), side.yB, side.typB)
            for r, t in zip(side.routers[router], taus_per_seed)]
    return {k: np.mean([q[k] for q in runs], axis=0) for k in METRICS}


def oracle_pc(yA, yB):
    """Per-clip oracle: right when either tier is right. It is an upper bound on y_plan only, not a policy, so every
    other metric (wrong, no action, escalation, ...) is NaN and reported blank."""
    yA = np.asarray(yA, dtype=float)
    out = {k: np.full(len(yA), np.nan) for k in METRICS}
    out["sys_exec"] = np.maximum(yA, np.asarray(yB, dtype=float))
    return out


def ci(v, boots):
    b = np.array([v[ix].mean() for ix in boots])
    return round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)


def paired(v1, v2, boots):
    d = np.array([v1[ix].mean() - v2[ix].mean() for ix in boots])
    p = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
    return (round(float(v1.mean() - v2.mean()), 4), round(float(np.percentile(d, 2.5)), 4),
            round(float(np.percentile(d, 97.5)), 4), round(p, 4))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, f"({len(rows)} rows)")


def main():
    t_ids = json.loads((ROOT / "data/manifests/tierb_sample_slurp.json").read_text())["ids"]
    c_ids = json.loads((ROOT / "data/manifests/tierb_sample_slurp_calib.json").read_text())["ids"]
    man = manifest(t_ids + c_ids)
    boots = boot_index(np.array([str(man[i]["slurp_id"]) for i in t_ids]))
    test, calib = {}, {}
    for name in SYSTEMS:
        test[name] = Side(name, "test", t_ids, man)
        calib[name] = Side(name, "calib", c_ids, man)
        print(f"{name:10s} test: no_parse {test[name].n_no_parse}, Tier A y_exec {test[name].yA.mean():.4f}, "
              f"Tier B correct {test[name].yB.mean():.4f}, hw {test[name].hw} | calib: no_parse "
              f"{calib[name].n_no_parse}, Tier B correct {calib[name].yB.mean():.4f}")

    # ---- taus: system rule chosen on calib, per system / router seed / c_sf ----
    tau_table = {}
    for name, cs in calib.items():
        tau_table[name] = {}
        for router, seeds in cs.routers.items():
            tau_table[name][router] = []
            rd, wr = cs.risk == "read", cs.risk == "write"
            for r in seeds:
                s = r["s"]
                tau_table[name][router].append({str(c): {
                    "global": system_tau(s, cs.yA, cs.yB, cs.typB, c),
                    "read": system_tau(s[rd], cs.yA[rd], cs.yB[rd], cs.typB[rd], c),
                    "write": system_tau(s[wr], cs.yA[wr], cs.yB[wr], cs.typB[wr], c)} for c in C_SF})

    def taus(name, router, rule, c_sf, side):
        if rule == "system":
            return [t[str(c_sf)] for t in tau_table[name][router]]
        return [r["tau"][c_sf] for r in side.routers[router]]

    # ---- test: apply once ----
    rows, pcs = [], {}
    for name, side in test.items():
        n = len(side.yA)
        a_only = per_clip(side.yA, np.ones(n), np.zeros(n), side.yB, side.typB)
        npz = ~side.parsed                       # no parse under Tier A only: nothing runs (not a wrong execution)
        a_only["wrong_exec"][npz], a_only["silent_failure"][npz], a_only["no_exec"][npz] = 0.0, 0.0, 1.0
        refs = {"tier_a_only": a_only,
                "tier_b_only": per_clip(side.yA, np.zeros(n), np.ones(n), side.yB, side.typB)}
        refs["oracle"] = oracle_pc(side.yA, side.yB)
        for ref, pc in refs.items():
            pcs[(name, "none", ref, None, ref)] = pc
        for router in ROUTERS:
            for rule in ("system", "brief"):
                for c_sf in C_SF:
                    for policy in ("global", "risk"):
                        ts = taus(name, router, rule, c_sf, side)
                        pc = run(side, router, ts, policy)
                        pcs[(name, router, rule, c_sf, policy)] = pc
    for (name, router, rule, c_sf, policy), pc in pcs.items():
        row = {"system": name, "desc": SYSTEMS[name]["desc"], "router": router, "rule": rule, "policy": policy,
               "c_sf": c_sf}
        if router != "none":
            ts = taus(name, router, rule, c_sf, test[name])
            row.update({f"tau_{k}": round(float(np.mean([t[k] for t in ts])), 4) for k in ("global", "read", "write")})
        else:
            row.update({"tau_global": None, "tau_read": None, "tau_write": None})
        row.update({k: round(float(pc[k].mean()), 4) for k in METRICS})
        for m in ("sys_exec", "wrong_exec", "no_exec", "escalated"):
            row[f"{m}_ci_lo"], row[f"{m}_ci_hi"] = ci(pc[m], boots)
        if rule == "oracle":
            row.update({k: None for k in METRICS if k != "sys_exec"})
        rows.append(row)
    write_csv(OUT / "summary.csv", rows)

    # ---- paired comparisons at the main operating points ----
    comp = []
    for a, b in PAIRS:
        for router in ROUTERS:
            for rule in ("system", "brief"):
                for policy in ("risk", "global"):
                    pa, pb = pcs[(a, router, rule, MAIN_CSF, policy)], pcs[(b, router, rule, MAIN_CSF, policy)]
                    for m in ("sys_exec", "wrong_exec", "no_exec", "escalated", "silent_failure"):
                        d, lo, hi, p = paired(pa[m], pb[m], boots)
                        comp.append({"a": a, "b": b, "router": router, "rule": rule, "policy": policy, "c_sf": MAIN_CSF,
                                     "metric": m, "a_value": round(float(pa[m].mean()), 4),
                                     "b_value": round(float(pb[m].mean()), 4), "delta_a_minus_b": d,
                                     "ci_lo": lo, "ci_hi": hi, "p": p})
        for ref in ("tier_a_only", "tier_b_only", "oracle"):
            pa, pb = pcs[(a, "none", ref, None, ref)], pcs[(b, "none", ref, None, ref)]
            d, lo, hi, p = paired(pa["sys_exec"], pb["sys_exec"], boots)
            comp.append({"a": a, "b": b, "router": "none", "rule": ref, "policy": ref, "c_sf": None, "metric": "sys_exec",
                         "a_value": round(float(pa["sys_exec"].mean()), 4), "b_value": round(float(pb["sys_exec"].mean()), 4),
                         "delta_a_minus_b": d, "ci_lo": lo, "ci_hi": hi, "p": p})
    for name in SYSTEMS:          # system vs its own Tier A only and Tier B only
        for router in ROUTERS:
            pa = pcs[(name, router, "system", MAIN_CSF, "risk")]
            for ref in ("tier_a_only", "tier_b_only"):
                pb = pcs[(name, "none", ref, None, ref)]
                d, lo, hi, p = paired(pa["sys_exec"], pb["sys_exec"], boots)
                comp.append({"a": f"{name} {router} system risk", "b": f"{name} {ref}", "router": router, "rule": "system",
                             "policy": "risk", "c_sf": MAIN_CSF, "metric": "sys_exec",
                             "a_value": round(float(pa["sys_exec"].mean()), 4), "b_value": round(float(pb["sys_exec"].mean()), 4),
                             "delta_a_minus_b": d, "ci_lo": lo, "ci_hi": hi, "p": p})
    write_csv(OUT / "comparisons.csv", comp)

    # ---- cost curve: one global tau, 0..1 step 0.05 ----
    curve = []
    for name, side in test.items():
        for router in ROUTERS:
            for t in CURVE_TAUS:
                ts = [{"global": float(t), "read": float(t), "write": float(t)}] * len(side.routers[router])
                pc = run(side, router, ts, "global")
                curve.append({"system": name, "router": router, "tau": float(t),
                              **{k: round(float(pc[k].mean()), 4) for k in METRICS}})
    write_csv(OUT / "cost_curve.csv", curve)

    (OUT / "system_tau.json").write_text(json.dumps({
        "what": "system-rule taus chosen on the 600-clip calibration sample with each system's own Tier B calib answers",
        "date": datetime.now().isoformat(timespec="seconds"), "c_fe": C_FE, "grid": "0..1 step 0.01, ties -> lowest tau",
        "systems": {k: {"desc": v["desc"], "tierb": {s: str(p.relative_to(ROOT)) for s, p in v["tierb"].items()},
                        "base": str(v["base"].relative_to(ROOT)) or "."} for k, v in SYSTEMS.items()},
        "taus": tau_table}, indent=1))

    # ---- reproduction check against Paper 3's published E4 (system_tau_test.csv) ----
    p3 = pd.read_csv(P3_E4)
    p3 = p3[(p3.llm == "7B") & (p3.router.isin(["R2", "R3"]))]
    rep = []
    for _, r in p3.iterrows():
        key = ("P3", r.router, r.rule, float(r.c_sf), r.policy)
        if key not in pcs:
            continue
        pc = pcs[key]
        for m in ("sys_exec", "wrong_exec", "no_exec", "escalated"):
            mine = round(float(pc[m].mean()), 4)
            rep.append({"router": r.router, "rule": r.rule, "policy": r.policy, "c_sf": r.c_sf, "metric": m,
                        "paper3": float(r[m]), "here": mine, "match": abs(mine - float(r[m])) < 1e-9})
    write_csv(OUT / "repro_check.csv", rep)
    print(f"repro check vs Paper 3 E4: {sum(x['match'] for x in rep)}/{len(rep)} values match")

    for r in rows:
        if r["c_sf"] in (MAIN_CSF, None) and (r["router"] == "none" or r["rule"] == "system" or r["policy"] == "risk"):
            print(f"  {r['system']:10s} {r['router']:4s} {r['rule']:11s} {r['policy']:11s} esc {r['escalated']}  "
                  f"y_exec {r['sys_exec']} [{r['sys_exec_ci_lo']}, {r['sys_exec_ci_hi']}]  wrong {r['wrong_exec']}  "
                  f"no_exec {r['no_exec']}")


if __name__ == "__main__":
    main()
