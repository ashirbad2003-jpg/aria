"""E-B: recogniser x fallback on the same 600 SLURP test-sample clips (taus from the 600 calibration-sample clips).

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/eb_factorial.py

The four cells (Tier A, routers and Tier B all follow the recogniser of their row):
                      prompt-only 7B (Paper 3's frozen prompt v3)     fine-tuned 7B (T4, fp16)
  small.en            P3        (Paper 3's system)                    P3+ft
  large-v3            J_prompt  (new: E-B answers)                    J
For each cell: Tier B alone, Tier A alone, oracle, and the routed system at Paper 3's chosen rule (R2, system tau,
one global tau, c_sf = 5) and at R3 escalation caps (calib-chosen). Differences are paired (same clips, same 1,000
utterance resamples): recogniser effect at each fallback, fallback effect at each recogniser, and the interaction
(difference of differences).
Writes results/EB/factorial.csv and results/EB/factorial_effects.csv.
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
from j4_e4_latency import cap_tau  # noqa: E402

OUT = ROOT / "results" / "EB"
E.SYSTEMS["J_prompt"] = dict(base=E.LV3, tierb={"test": ROOT / "cache/tierb/slurp_qwen2.5-7b-instruct@large-v3.jsonl",
                                                "calib": ROOT / "cache/tierb/slurp_calib_qwen2.5-7b-instruct@large-v3.jsonl"},
                             desc="large-v3 + lv3_full routers + prompt-only 7B on large-v3 text")
CELLS = {("small.en", "prompt"): "P3", ("small.en", "fine-tuned"): "P3+ft",
         ("large-v3", "prompt"): "J_prompt", ("large-v3", "fine-tuned"): "J"}


def main():
    t_ids = json.loads((ROOT / "data/manifests/tierb_sample_slurp.json").read_text())["ids"]
    c_ids = json.loads((ROOT / "data/manifests/tierb_sample_slurp_calib.json").read_text())["ids"]
    man = E.manifest(t_ids + c_ids)
    boots = E.boot_index(np.array([str(man[i]["slurp_id"]) for i in t_ids]))
    rows, pcs = [], {}
    for (asr, llm), name in CELLS.items():
        te, ca = E.Side(name, "test", t_ids, man), E.Side(name, "calib", c_ids, man)
        n = len(te.yA)
        ops = {"tier_b_only": E.per_clip(te.yA, np.zeros(n), np.ones(n), te.yB, te.typB),
               "tier_a_only": E.per_clip(te.yA, np.ones(n), np.zeros(n), te.yB, te.typB)}
        ops["tier_a_only"]["no_exec"][~te.parsed] = 1.0
        ops["tier_a_only"]["wrong_exec"][~te.parsed] = 0.0
        ops["oracle"] = E.oracle_pc(te.yA, te.yB)
        for router in ("R2", "R3"):
            ts = [{"global": E.system_tau(r["s"], ca.yA, ca.yB, ca.typB, 5.0)} for r in ca.routers[router]]
            ts = [dict(t, read=t["global"], write=t["global"]) for t in ts]
            ops[f"{router} system global c_sf 5"] = E.run(te, router, ts, "global")
            for cap in (0.50, 0.75):
                ts = [{"global": cap_tau(r["s"], ca.yA, ca.yB, cap)} for r in ca.routers[router]]
                ts = [dict(t, read=t["global"], write=t["global"]) for t in ts]
                ops[f"{router} cap {cap:.2f}"] = E.run(te, router, ts, "global")
        for op, pc in ops.items():
            pcs[(name, op)] = pc
            lo, hi = E.ci(pc["sys_exec"], boots)
            rows.append({"asr": asr, "fallback": llm, "system": name, "operating_point": op,
                         "y_plan": round(float(pc["sys_exec"].mean()), 4), "ci_lo": lo, "ci_hi": hi,
                         "wrong": round(float(pc["wrong_exec"].mean()), 4), "no_action": round(float(pc["no_exec"].mean()), 4),
                         "escalated": round(float(pc["escalated"].mean()), 4)})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "factorial.csv", index=False)
    eff = []
    for op in ("tier_b_only", "tier_a_only", "oracle", "R2 system global c_sf 5", "R3 cap 0.75"):
        v = {k: pcs[(CELLS[k], op)]["sys_exec"] for k in CELLS}
        tests = {"recogniser effect, prompt-only fallback": (v[("large-v3", "prompt")], v[("small.en", "prompt")]),
                 "recogniser effect, fine-tuned fallback": (v[("large-v3", "fine-tuned")], v[("small.en", "fine-tuned")]),
                 "fallback effect, small.en": (v[("small.en", "fine-tuned")], v[("small.en", "prompt")]),
                 "fallback effect, large-v3": (v[("large-v3", "fine-tuned")], v[("large-v3", "prompt")])}
        for label, (a, b) in tests.items():
            d, lo, hi, p = E.paired(a, b, boots)
            eff.append({"operating_point": op, "effect": label, "delta": d, "ci_lo": lo, "ci_hi": hi, "p": p})
        inter_a = v[("large-v3", "fine-tuned")] - v[("small.en", "fine-tuned")]
        inter_b = v[("large-v3", "prompt")] - v[("small.en", "prompt")]
        d, lo, hi, p = E.paired(inter_a, inter_b, boots)
        eff.append({"operating_point": op, "effect": "interaction (recogniser effect: fine-tuned minus prompt)",
                    "delta": d, "ci_lo": lo, "ci_hi": hi, "p": p})
    pd.DataFrame(eff).to_csv(OUT / "factorial_effects.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(eff).to_string(index=False))


if __name__ == "__main__":
    main()
