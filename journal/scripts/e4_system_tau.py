"""E4 option 2 (Ashirbad, 29 Sep): a system-level tau rule chosen on CALIBRATION clips with Tier B's answers.

    python scripts/e4_system_tau.py        # after scripts/run_tierb_calib.sh
    python scripts/e4_system_tau.py --calib-cache DIR --out DIR     # tests only (scratchpad)

The brief's rule (Phase 6) picks tau on calibration from Tier A outcomes only:
    cost = c_sf * (routed to A and Tier A wrong) + c_fe * (routed to B and Tier A right),
so every escalation counts as safe. E4 showed that this fails when Tier B is weaker than Tier A.

The system rule keeps the router, its score s and the route rule (Tier A if s >= tau) and changes only
how tau is chosen. It uses the 600-clip calibration sample (R2-decile stratified, seed 42;
data/manifests/tierb_sample_slurp_calib.json) and the frozen Tier B answers of each LLM on it
(prompt v3, main condition):
    cost = c_sf * wrong executions (by either tier) + c_fe * commands not executed (Tier B CLARIFY / REFUSE /
           invalid); a correct execution costs 0.
Same costs as the brief (c_sf = 5, c_fe = 1; also c_sf = 2 and 10), same grid (0..1 step 0.01; ties -> the
lowest tau, i.e. the least escalation). One global tau, and one tau per risk class (each class's clips
on their own). R2, and R3 per seed (each seed gets its own tau). Chosen separately per LLM.

The taus are then applied once to the 600 test clips (the existing Tier B test answers; nothing is
fitted on test):
    domains/slurp/system_tau.json          chosen taus (D2 addition)
    results/E4/system_tau_calib.csv        calibration side: chosen tau and calibration metrics
    results/E4/system_tau_test.csv         test: system-tau rows beside the brief-tau rows and Tier A only
    results/E4/system_tau_comparisons.csv  paired bootstrap on test (utterances, 1,000 resamples, seed 42)
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import e4_replay as E  # noqa: E402
from aria.router_p3 import TAU_GRID  # noqa: E402
from tierb import sample_path  # noqa: E402

C_FE = 1.0
CACHE = ROOT / "cache" / "tierb"


def system_tau(s, yA, yB, typB, c_sf, c_fe=C_FE, grid=TAU_GRID):
    """argmin over tau of c_sf * wrong executions + c_fe * non-executions (ties -> lowest tau)."""
    planB = typB == "PLAN"
    best, best_cost = 0.0, None
    for t in grid:
        toA = s >= t
        wrong = np.where(toA, yA == 0, planB & (yB == 0))
        cost = c_sf * np.sum(wrong) + c_fe * np.sum(~toA & ~planB)
        if best_cost is None or cost < best_cost:
            best, best_cost = float(t), float(cost)
    return best


def sys_tau_fn(table, router, model, c_sf, policy):
    def f(r, risk):
        t = table[router][r["file"]][model][str(c_sf)]
        return np.full(len(risk), t["global"]) if policy == "global" else np.where(risk == "read", t["read"], t["write"])
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-cache", default=str(CACHE))
    ap.add_argument("--out", default=None, help="tests only: write everything here instead of results/ + domains/")
    a = ap.parse_args()
    res = Path(a.out) if a.out else ROOT / "results"
    dom = Path(a.out) if a.out else E.DOM
    lat = E.latency_base()
    # ---------------- calibration: choose the taus ----------------
    cs = json.loads(sample_path(E.CORPUS, "calib").read_text())
    cids = cs["ids"]
    fc = E.clip_table(cids, "calib")
    rc = E.score_routers(fc)
    tbc = E.load_answers({(m, "main"): Path(a.calib_cache) / f"{E.CORPUS}_calib_{m.replace(':', '-')}.jsonl"
                          for m in E.MODELS})
    missing = {E.SHORT[m]: sum(i not in tbc[(m, "main")] for i in cids) for m in E.MODELS}
    if any(missing.values()):
        raise SystemExit(f"calibration Tier B answers missing: {missing}. Run scripts/run_tierb_calib.sh first.")
    cc = E.Ctx(fc, rc, tbc, cids)
    table, calib_rows = {}, []
    for router, seeds in rc.items():
        table[router] = {}
        for r in seeds:
            table[router][r["file"]] = {}
            s = r["s"]
            for model in E.MODELS:
                yB, _, typB = cc.B[(model, "main")]
                ent = {}
                for c_sf in E.C_SF:
                    rd, wr = cc.risk == "read", cc.risk == "write"
                    ent[str(c_sf)] = {"global": system_tau(s, cc.yA, yB, typB, c_sf),
                                      "read": system_tau(s[rd], cc.yA[rd], yB[rd], typB[rd], c_sf),
                                      "write": system_tau(s[wr], cc.yA[wr], yB[wr], typB[wr], c_sf)}
                table[router][r["file"]][model] = ent
        for model in E.MODELS:
            for c_sf in E.C_SF:
                for policy in ("global", "risk"):
                    for rule, fn in (("system", sys_tau_fn(table, router, model, c_sf, policy)),
                                     ("brief", E.calib_tau(c_sf, policy))):
                        pc = cc.run(router, model, "main", fn)
                        ts = [table[router][q["file"]][model][str(c_sf)] for q in seeds] if rule == "system" else \
                             [q["tau"][c_sf] for q in seeds]
                        calib_rows.append({"split": "calib", "router": router, "llm": E.SHORT[model], "rule": rule,
                                           "policy": policy, "c_sf": c_sf,
                                           "tau_global": round(float(np.mean([t["global"] for t in ts])), 4),
                                           "tau_read": round(float(np.mean([t["read"] for t in ts])), 4),
                                           "tau_write": round(float(np.mean([t["write"] for t in ts])), 4),
                                           **E.summarise(pc, lat, router, model)})
    for model in E.MODELS:
        yB, _, typB = cc.B[(model, "main")]
        n = len(cc.yA)
        for name, pc in (("tier_a_only", E.per_clip(cc.yA, np.ones(n), np.zeros(n), yB, typB)),
                         ("tier_b_only", E.per_clip(cc.yA, np.zeros(n), np.ones(n), yB, typB))):
            calib_rows.append({"split": "calib", "router": "none", "llm": E.SHORT[model], "rule": name, "policy": name,
                               "c_sf": None, "tau_global": None, "tau_read": None, "tau_write": None,
                               **E.summarise(pc, lat, None, model)})
    dom.mkdir(parents=True, exist_ok=True)
    (dom / "system_tau.json").write_text(json.dumps({
        "what": "E4 option 2: tau chosen on the calibration Tier B sample with the system cost "
                "c_sf * wrong executions + c_fe * non-executions (brief rule unchanged in router_*.json)",
        "date": datetime.now().isoformat(timespec="seconds"), "calib_sample": sample_path(E.CORPUS, "calib").name,
        "n_calib_clips": len(cids), "c_fe": C_FE, "grid": "0..1 step 0.01, ties -> lowest tau",
        "tierb": {"prompt": "v3 frozen", "condition": "main"}, "taus": table}, indent=1))
    E.write_csv(res / "E4" / "system_tau_calib.csv", calib_rows)

    # ---------------- test: apply once ----------------
    ft, tids, _abl, rt, tbt = E.load(CACHE)
    sets, complete = E.id_sets(tids, _abl, tbt, ROOT / "results")
    assert complete
    ct = E.Ctx(ft, rt, tbt, tids)
    rows, comp, pcs = [], [], {}
    n = len(ct.yA)
    for model in E.MODELS:
        yB, _, typB = ct.B[(model, "main")]
        pcs[("none", model, "tier_a_only", None, None)] = E.per_clip(ct.yA, np.ones(n), np.zeros(n), yB, typB)
        for router, seeds in rt.items():
            for c_sf in E.C_SF:
                for policy in ("global", "risk"):
                    pcs[(router, model, "system", c_sf, policy)] = ct.run(
                        router, model, "main", sys_tau_fn(table, router, model, c_sf, policy))
                    pcs[(router, model, "brief", c_sf, policy)] = ct.run(router, model, "main", E.calib_tau(c_sf, policy))
    for (router, model, rule, c_sf, policy), pc in pcs.items():
        row = {"split": "test", "clip_set": 600, "router": router, "llm": E.SHORT[model], "rule": rule,
               "policy": policy or rule, "c_sf": c_sf, **E.summarise(pc, lat, None if router == "none" else router, model)}
        for m in ("sys_exec", "wrong_exec", "escalated", "no_exec"):
            row[f"{m}_ci_lo"], row[f"{m}_ci_hi"] = (round(x, 4) for x in E.ci(pc[m], ct.boots))
        rows.append(row)
    for model in E.MODELS:
        for router in rt:
            for policy in ("global", "risk"):
                a = pcs[(router, model, "system", 5.0, policy)]
                tag = f"{router}+{E.SHORT[model]} {policy}"
                for other, b in (("brief tau", pcs[(router, model, "brief", 5.0, policy)]),
                                 ("Tier A only", pcs[("none", model, "tier_a_only", None, None)])):
                    for m in ("sys_exec", "wrong_exec", "no_exec", "escalated"):
                        d, lo, hi, p = E.paired(a[m], b[m], ct.boots)
                        comp.append({"comparison": f"system tau vs {other}", "a": f"{tag} system tau",
                                     "b": other if other == "Tier A only" else f"{tag} brief tau", "metric": m,
                                     "a_value": round(float(a[m].mean()), 4), "b_value": round(float(b[m].mean()), 4),
                                     "delta_a_minus_b": round(d, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                                     "p": round(p, 4)})
    E.write_csv(res / "E4" / "system_tau_test.csv", rows)
    E.write_csv(res / "E4" / "system_tau_comparisons.csv", comp)
    for r in rows:
        if r["c_sf"] in (5.0, None):
            print(f"  {r['router']:4s} {r['llm']} {r['rule']:11s} {r['policy']:11s} esc {r['escalated']:.3f}  "
                  f"y_exec {r['sys_exec']:.4f} [{r['sys_exec_ci_lo']}, {r['sys_exec_ci_hi']}]  wrong {r['wrong_exec']:.4f}  "
                  f"no_exec {r['no_exec']:.4f}  lat {r['mean_latency_s']}")


if __name__ == "__main__":
    main()
