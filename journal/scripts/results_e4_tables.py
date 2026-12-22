"""Generate the Tier B test + E4 + traces markdown for RESULTS_FOR_PAPER.md from the CSVs (no hand copying).

    python scripts/results_e4_tables.py [RESULTS_DIR]     # -> <RESULTS_DIR>/E4/tables.md

Sources (written by scripts/e4_replay.py): tierb/test_scores.csv, E4/summary.csv, E4/comparisons.csv,
E4/cost_curve.csv, E4/replay_config.json, traces.json; and, when present (scripts/e4_system_tau.py, option 2):
E4/system_tau_calib.csv, E4/system_tau_test.csv, E4/system_tau_comparisons.csv.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHORT = {"qwen2.5:3b-instruct": "3B", "qwen2.5:7b-instruct": "7B"}


def pct(x):
    return "–" if pd.isna(x) else f"{100 * x:.1f}%"


def pci(v, lo, hi):
    return "–" if pd.isna(v) else f"{100 * v:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def system_tau_section(res):
    p = res / "E4" / "system_tau_test.csv"
    if not p.exists():
        return []
    st = pd.read_csv(p)
    sc = pd.read_csv(res / "E4" / "system_tau_calib.csv")
    cp = pd.read_csv(res / "E4" / "system_tau_comparisons.csv")
    out = ["", "### E4b: system-level tau, chosen on calibration with Tier B's answers (option 2)", "",
           "Sources: `E4/system_tau_calib.csv`, `E4/system_tau_test.csv`, `E4/system_tau_comparisons.csv`,",
           "`domains/slurp/system_tau.json`. Same router, score and route rule; only the threshold choice changes.",
           "The thresholds are chosen on a 600-clip calibration sample (R2-decile stratified, seed 42) with the frozen",
           "Tier B's answers, by argmin of c_sf x wrong executions + c_fe x non-executions (c_sf = 5, c_fe = 1; grid",
           "0.01; ties -> least escalation). They are applied once to the same 600 test clips as E4. R3 = mean of 5",
           "seeds, each with its own thresholds.", "",
           "| Router | LLM | Rule | Thresholds (global / read / write) | Escalation | System y_exec [95% CI] | Wrong executions [95% CI] | No execution | Mean latency |",
           "|---|---|---|---|---|---|---|---|---|"]
    t5 = st[(st.c_sf == 5.0) | st.c_sf.isna()]
    c5 = sc[(sc.c_sf == 5.0)]
    for llm in ("3B", "7B"):
        r = t5[(t5.llm == llm) & (t5.rule == "tier_a_only")].iloc[0]
        out.append(f"| – | {llm} | Tier A only | – | {pct(r.escalated)} | {pci(r.sys_exec, r.sys_exec_ci_lo, r.sys_exec_ci_hi)} | "
                   f"{pci(r.wrong_exec, r.wrong_exec_ci_lo, r.wrong_exec_ci_hi)} | {pct(r.no_exec)} | {r.mean_latency_s:.2f} s |")
        for router in ("R2", "R3"):
            for rule in ("brief", "system"):
                for pol in ("global", "risk"):
                    r = t5[(t5.llm == llm) & (t5.router == router) & (t5.rule == rule) & (t5.policy == pol)].iloc[0]
                    k = c5[(c5.llm == llm) & (c5.router == router) & (c5.rule == rule) & (c5.policy == pol)].iloc[0]
                    th = f"{k.tau_global:.2f}" if pol == "global" else f"– / {k.tau_read:.2f} / {k.tau_write:.2f}"
                    name = {"brief": "brief tau (Tier A only)", "system": "**system tau (with Tier B)**"}[rule]
                    out.append(f"| {router} | {llm} | {name}, {pol} | {th} | {pct(r.escalated)} | "
                               f"{pci(r.sys_exec, r.sys_exec_ci_lo, r.sys_exec_ci_hi)} | "
                               f"{pci(r.wrong_exec, r.wrong_exec_ci_lo, r.wrong_exec_ci_hi)} | {pct(r.no_exec)} | "
                               f"{r.mean_latency_s:.2f} s |")
    out += ["", "Cost sensitivity of the system tau (test; c_sf = 2 / 5 / 10):", "",
            "| Router | LLM | Thresholds | c_sf | Escalation | System y_exec | Wrong executions | No execution |",
            "|---|---|---|---|---|---|---|---|"]
    for router in ("R2", "R3"):
        for llm in ("3B", "7B"):
            for pol in ("global", "risk"):
                for c in (2.0, 5.0, 10.0):
                    r = st[(st.llm == llm) & (st.router == router) & (st.rule == "system") & (st.policy == pol) &
                           (st.c_sf == c)].iloc[0]
                    out.append(f"| {router} | {llm} | {pol} | {c:g} | {pct(r.escalated)} | {pct(r.sys_exec)} | "
                               f"{pct(r.wrong_exec)} | {pct(r.no_exec)} |")
    out += ["", "Calibration side (the 600 calibration clips the thresholds were chosen on; c_sf = 5):", "",
            "| Router | LLM | Rule | Escalation | System y_exec | Wrong executions | No execution |", "|---|---|---|---|---|---|---|"]
    for _, r in sc[(sc.c_sf == 5.0) | sc.c_sf.isna()].iterrows():
        out.append(f"| {r.router} | {r.llm} | {r.rule} {'' if r.rule == r.policy else r.policy} | {pct(r.escalated)} | "
                   f"{pct(r.sys_exec)} | {pct(r.wrong_exec)} | {pct(r.no_exec)} |")
    out += ["", "Paired comparisons on test (c_sf = 5; delta = a - b, percentage points):", "",
            "| a | b | Metric | a | b | Delta [95% CI] | p |", "|---|---|---|---|---|---|---|"]
    for _, r in cp.iterrows():
        out.append(f"| {r.a} | {r.b} | {r.metric} | {pct(r.a_value)} | {pct(r.b_value)} | "
                   f"{100 * r.delta_a_minus_b:+.1f} [{100 * r.ci_lo:+.1f}, {100 * r.ci_hi:+.1f}] | {r.p:.3f} |")
    return out


def main(res):
    res = Path(res)
    ts = pd.read_csv(res / "tierb" / "test_scores.csv")
    sm = pd.read_csv(res / "E4" / "summary.csv")
    cp = pd.read_csv(res / "E4" / "comparisons.csv")
    cc = pd.read_csv(res / "E4" / "cost_curve.csv")
    cfg = json.loads((res / "E4" / "replay_config.json").read_text())
    lat = cfg["latency"]
    out = ["### Tier B on SLURP test (frozen prompt v3, this laptop)", "",
           "Source: `tierb/test_scores.csv`, `tierb/test_per_clip.csv`. 600 test clips (router population, equal counts per",
           "R2-score decile, seed 42); the ablations use the first 200 of them. Input = the ASR transcript. Correct plan =",
           "intent and slot multiset equal gold after normalisation (the Tier A rule). REFUSE / CLARIFY / invalid = not",
           "executed. CI: 1,000 bootstrap resamples of utterances.", "",
           "| LLM | Condition | Clips | Correct plan [95% CI] | Intent correct | PLAN | REFUSE | CLARIFY | Invalid | Tier A y_exec, same clips | Only B right / only A right / both |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in ts.iterrows():
        out.append(f"| {SHORT[r.model]} | {r.condition} | {r.n} | {pci(r.correct_plan_rate, r.ci_lo, r.ci_hi)} | "
                   f"{pct(r.intent_correct_rate)} | {pct(r.plan_rate)} | {pct(r.refuse_rate)} | {pct(r.clarify_rate)} | "
                   f"{pct(r.invalid_rate)} | {pct(r.tier_a_y_exec_same_clips)} | {r.only_b_right} / {r.only_a_right} / {r.both_right} |")

    out += ["", "### E4: what escalation buys (replay on the 600-clip Tier B sample)", "",
            "Sources: `E4/summary.csv`, `E4/comparisons.csv`, `E4/cost_curve.csv`, `E4/cost_grid_risk.csv`, figure",
            "`figures/E4_cost_curve.png`. Route: Tier A if s >= tau(plan), else Tier B. Thresholds are the ones chosen on the",
            "calibration split (c_sf = 5, c_fe = 1), never on test. System y_exec = the executed plan equals gold. Wrong",
            "execution = a plan runs and differs from gold (Tier A silent failure or a wrong Tier B PLAN). No execution =",
            "Tier B answered CLARIFY / REFUSE / invalid. Mean latency = ASR {:.2f} s + parse {:.1f} ms + route + escalation rate".format(
                lat["asr_s"], 1000 * lat["parse_s"]),
            "x Tier B mean call ({}: {:.2f} s, {}: {:.2f} s; laptop, A3). R3 = mean of 5 seeds.".format(
                *[x for m in ("qwen2.5:3b-instruct", "qwen2.5:7b-instruct") for x in (SHORT[m], lat["tierb_s"][m])]), "",
            "| Router | LLM | Thresholds | Escalation | System y_exec [95% CI] | Wrong executions [95% CI] | No execution | Recovered by B | Lost by B | Mean latency |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    m = sm[(sm.clip_set == 600) & (sm.tierb_condition == "main")]
    for llm in ("3B", "7B"):
        for _, r in m[(m.llm == llm) & (m.router == "none")].iterrows():
            if r.policy == "oracle":
                continue
            name = {"tier_a_only": "Tier A only (never escalate)", "tier_b_only": "Tier B only (always escalate)"}[r.policy]
            out.append(f"| – | {llm} | {name} | {pct(r.escalated)} | {pci(r.sys_exec, r.sys_exec_ci_lo, r.sys_exec_ci_hi)} | "
                       f"{pci(r.wrong_exec, r.wrong_exec_ci_lo, r.wrong_exec_ci_hi)} | {pct(r.no_exec)} | – | – | {r.mean_latency_s:.2f} s |")
        for router in ("R2", "R3"):
            for pol in ("global", "risk"):
                r = m[(m.llm == llm) & (m.router == router) & (m.policy == pol) & (m.c_sf == 5.0)].iloc[0]
                th = f"global tau {r.tau_global:.2f}" if pol == "global" else f"risk tau {r.tau_read:.2f} / {r.tau_write:.2f}"
                out.append(f"| {router} | {llm} | {th} | {pct(r.escalated)} | {pci(r.sys_exec, r.sys_exec_ci_lo, r.sys_exec_ci_hi)} | "
                           f"{pci(r.wrong_exec, r.wrong_exec_ci_lo, r.wrong_exec_ci_hi)} | {pct(r.no_exec)} | {pct(r.recovered)} | "
                           f"{pct(r.lost)} | {r.mean_latency_s:.2f} s |")
    orc = m[m.policy == "oracle"].set_index("llm")
    out += ["", "Upper bound (either tier right, not a policy): " + ", ".join(
        f"{llm} {pci(orc.loc[llm, 'sys_exec'], orc.loc[llm, 'sys_exec_ci_lo'], orc.loc[llm, 'sys_exec_ci_hi'])}"
        for llm in ("3B", "7B")) + ".", ""]

    out += ["Cost sensitivity (calibration thresholds for c_sf = 2 / 5 / 10; 600 clips, main condition):", "",
            "| Router | LLM | Thresholds | c_sf | Escalation | System y_exec | Wrong executions | Mean latency |",
            "|---|---|---|---|---|---|---|---|"]
    for router in ("R2", "R3"):
        for llm in ("3B", "7B"):
            for pol in ("global", "risk"):
                for c in (2.0, 5.0, 10.0):
                    r = m[(m.llm == llm) & (m.router == router) & (m.policy == pol) & (m.c_sf == c)].iloc[0]
                    out.append(f"| {router} | {llm} | {pol} | {c:g} | {pct(r.escalated)} | {pct(r.sys_exec)} | "
                               f"{pct(r.wrong_exec)} | {r.mean_latency_s:.2f} s |")

    out += ["", "Ablations on the 200 ablation clips (risk tau, c_sf = 5):", "",
            "| Router | LLM | Tier B condition | Escalation | System y_exec | Wrong executions | No execution |",
            "|---|---|---|---|---|---|---|"]
    a = sm[(sm.clip_set == 200) & (sm.policy == "risk") & (sm.c_sf == 5.0)]
    for router in ("R2", "R3"):
        for llm in ("3B", "7B"):
            for cond in ("main", "noclarify", "unconstrained"):
                r = a[(a.router == router) & (a.llm == llm) & (a.tierb_condition == cond)].iloc[0]
                out.append(f"| {router} | {llm} | {cond} | {pct(r.escalated)} | {pct(r.sys_exec)} | {pct(r.wrong_exec)} | {pct(r.no_exec)} |")

    out += ["", "Paired comparisons (same bootstrap resamples of utterances; c_sf = 5; delta = a - b, in percentage points):", "",
            "| Comparison | Clips | a | b | Metric | a | b | Delta [95% CI] | p |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in cp.iterrows():
        out.append(f"| {r.comparison} | {r.clip_set} | {r.a} | {r.b} | {r.metric} | {pct(r.a_value)} | {pct(r.b_value)} | "
                   f"{100 * r.delta_a_minus_b:+.1f} [{100 * r.ci_lo:+.1f}, {100 * r.ci_hi:+.1f}] | {r.p:.3f} |")

    g = cc[(cc.clip_set == 600) & (cc.tierb_condition == "main")]
    out += ["", "Global-tau sweep on test (illustration only; a tau picked here would be tuned on test): highest system y_exec",
            "on the curve per configuration:", "", "| Router | LLM | tau | Escalation | System y_exec | Wrong executions |",
            "|---|---|---|---|---|---|"]
    for (router, llm), q in g.groupby(["router", "llm"]):
        b = q.loc[q.sys_exec.idxmax()]
        out.append(f"| {router} | {llm} | {b.tau:.2f} | {pct(b.escalated)} | {pct(b.sys_exec)} | {pct(b.wrong_exec)} |")

    out += system_tau_section(res)

    tr = json.loads((res / "traces.json").read_text(encoding="utf-8"))
    out += ["", "### Traces (`traces.json`)", "", tr["note"], "",
            "| Category | Clip | Gold | ASR transcript | Least confident word (p) | Tier A plan | s / tau | Tier | Tier B answer | Outcome |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for t in tr["traces"]:
        w = min(t["asr"]["words"], key=lambda x: x["p"]) if t["asr"]["words"] else {"w": "–", "p": float("nan")}
        ta = f"{t['tier_a']['intent']} {t['tier_a']['slots']}"
        ans = t["tier_b"]["answer"]
        tb = ans["type"] + (f" {ans['intent']} {ans['slots']}" if ans["type"] == "PLAN" else
                            (f" \"{ans['question']}\"" if ans["type"] == "CLARIFY" else ""))
        out.append(f"| {t['category']} | {t['id']} | {t['gold']['intent']} {t['gold']['slots']} | {t['asr']['text']} | "
                   f"{w['w']} ({w['p']:.2f}) | {ta} | {t['router']['s']:.2f} / {t['router']['tau']:.2f} | {t['router']['tier']} | "
                   f"{tb} | {'correct' if t['outcome']['y_exec'] else 'not executed' if t['outcome']['executed_plan'] is None else 'wrong'} |")
    dest = res / "E4" / "tables.md"
    dest.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("wrote", dest)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results")
