"""Build the journal results page: every chart value is read from a results file, nothing is typed in by hand
(run metadata that only exists in RUN_LOG.md is marked as such).

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/j_report.py   # -> results/figures/journal_report.html
"""
import html
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
P3 = Path("D:/voice rag/aria_p3/results")
OUT = R / "figures" / "journal_report.html"


def one(df, **kw):
    d = df
    for k, v in kw.items():
        d = d[d[k].isna()] if v is None else d[d[k] == v]
    assert len(d) == 1, (kw, len(d))
    return d.iloc[0]


def f(x):
    return None if pd.isna(x) else round(float(x), 4)


e4 = pd.read_csv(R / "J4E4/summary.csv")
lat = pd.read_csv(R / "J4E4/latency_summary.csv")
curve = pd.read_csv(R / "J4E4/latency_curve.csv")
bins = pd.read_csv(R / "J4E4/s_bins.csv")
gap = pd.read_csv(R / "J4E4/oracle_gap.csv")
wer = pd.read_csv(R / "asr/wer_compare.csv")
j1 = pd.read_csv(R / "J1/tierb_compare.csv")
j4 = pd.read_csv(R / "J4/tierb_lv3.csv")
q4 = pd.read_csv(R / "J4/tierb_q4_vs_t4.csv")
rt = pd.read_csv(R / "J3/routers_compare.csv")
rel = pd.read_csv(ROOT / "runs/lv3_full/results/E1/reliability.csv")
stages = pd.read_csv(R / "latency_journal.csv").set_index("stage")
p3lat = pd.read_csv(P3 / "latency.csv").set_index("stage")
li = json.loads((R / "J4E4/latency_inputs.json").read_text())
ft = json.loads((R / "ft_qwen2.5-7b-ft.json").read_text())
meta = json.loads((ROOT / "data/ft/ft_meta.json").read_text(encoding="utf-8"))
kag = json.loads((ROOT / "cache_kaggle/tierb_kaggle_summary.json").read_text())
j5 = pd.read_csv(R / "J5/test.csv")
j5s = pd.read_csv(R / "J5/route_svarah.csv")
j5e = pd.read_csv(R / "J5/route_e4.csv")
jf = pd.read_csv(R / "J3/paired_full_vs_sub.csv")
cmp4 = pd.read_csv(R / "J4E4/comparisons.csv")
cmpL = pd.read_csv(R / "J4E4/latency_comparisons.csv")


BASE = dict(router="R2", rule="system", policy="global", c_sf=5.0)  # Paper 3's chosen configuration (its E4b)


def sysrow(name):
    return one(lat if name == "J_lap" else e4, system=name, **BASE)


def bar(label, r, v="sys_exec", lo="sys_exec_ci_lo", hi="sys_exec_ci_hi", **kw):
    return {"label": label, "v": f(r[v]), "lo": f(r[lo]), "hi": f(r[hi]), **kw}


D = {}
D["steps"] = [bar("Paper 3 system", sysrow("P3"), c="p3"),
              bar("+ fine-tuned 7B", sysrow("P3+ft"), c="j"),
              bar("+ Whisper large-v3", sysrow("J"), c="j"),
              bar("Same, 4-bit model on the laptop", sysrow("J_lap"), c="j")]
D["wer"] = [{"label": lab, "a": f(one(wer, split="test", device=dev, clip_set="paired", model="small.en").wer),
             "b": f(one(wer, split="test", device=dev, clip_set="paired", model="large-v3").wer)}
            for lab, dev in (("All test clips", "all"), ("Headset mic", "headset"), ("Far-field mic", "far_field"))]


def tb(df, label, extra, **kw):
    r = one(df, **kw)
    return {"label": label, "v": f(r["correct_plan_rate"]), "lo": f(r.ci_lo), "hi": f(r.ci_hi), **extra}


qr = one(q4, name="Q4")
D["tierb"] = [tb(j1, "3B, prompt only", {"c": "p3"}, split="test", model="3B prompt"),
              tb(j1, "7B, prompt only (Paper 3)", {"c": "p3"}, split="test", model="7B prompt"),
              tb(j4, "7B fine-tuned, RunPod A40", {"c": "j"}, split="test", kind="set", name="A40 small.en"),
              tb(j4, "7B fine-tuned, Kaggle T4", {"c": "j"}, split="test", kind="set", name="T4 small.en"),
              tb(j4, "… on large-v3 text, Kaggle T4", {"c": "j"}, split="test", kind="set", name="T4 large-v3"),
              {"label": "… on large-v3 text, laptop 4-bit", "v": f(qr.y_exec), "lo": f(qr.ci_lo), "hi": f(qr.ci_hi), "c": "j"}]
D["loss"] = {"train": [[h["step"], round(h["loss"], 4)] for h in ft["log_history"] if "loss" in h],
             "dev": sorted({h["step"]: round(h["eval_loss"], 4) for h in reversed(ft["log_history"])
                            if "eval_loss" in h}.items())}
best = min(x[1] for x in D["loss"]["dev"])
D["routers"] = [{"label": m, "sub": s,
                 "a": [f(one(rt, run="Paper 3 (small.en)", kind="model", model=m)[k]) for k in ("auc", "auc_ci_lo", "auc_ci_hi")],
                 "b": [f(one(rt, run="large-v3, all clips", kind="model", model=m)[k]) for k in ("auc", "auc_ci_lo", "auc_ci_hi")]}
                for m, s in (("R0", "words only"), ("R1", "+ ASR confidence"), ("R2", "+ confidence per role"),
                             ("R3", "+ word-sequence encoder"))]
D["rel"] = [[f(r.mean_pred), f(r.frac_pos), int(r.n)] for r in rel[rel.model == "R3"].itertuples()]


def cv(name):
    d = curve[(curve.system == name) & (curve.router == "R3")]
    return [[f(r.mean_latency_s), f(r.sys_exec), f(r.escalated), f(r.tau)] for r in d.itertuples()]


D["curve"] = {"P3": cv("P3"), "J": cv("J_lap")}
D["ops"] = []
for lab, kw in (("Never call the LLM", dict(router="none", rule="tier_a_only")), ("LLM cap 25%", dict(router="R3", rule="esc_cap_0.25")),
                ("LLM cap 50%", dict(router="R3", rule="esc_cap_0.50")), ("LLM cap 75%", dict(router="R3", rule="esc_cap_0.75")),
                ("Always call the LLM", dict(router="none", rule="tier_b_only"))):
    r = one(lat, system="J_lap", **kw)
    D["ops"].append({"label": lab, "x": f(r.mean_latency_s), "y": f(r.sys_exec), "esc": f(r.escalated)})
p3op = one(lat, system="P3", **BASE)
D["p3op"] = {"label": "Paper 3 system", "x": f(p3op.mean_latency_s), "y": f(p3op.sys_exec), "esc": f(p3op.escalated)}
b = bins[(bins.system == "J") & (bins.router == "R3")]
D["bins"] = [{"d": int(r.s_decile), "a": f(r.tier_a_right), "b": f(r.tier_b_right), "n": int(r.n)} for r in b.itertuples()]
D["lat"] = [{"label": lab, "asr": li[k]["asr_s"], "llm": llm} for lab, k, llm in
            (("Paper 3, Tier A answers", "P3", 0), ("Paper 3, LLM answers", "P3", li["P3"]["tierb_s"]),
             ("Journal, Tier A answers", "J_lap", 0), ("Journal, LLM answers", "J_lap", li["J_lap"]["tierb_s"]))]
D["ood"] = [{"label": lab, "a": f(one(j5s, router="R3", op=op).executed_by_tier_a_before),
             "b": f(one(j5s, router="R3", op=op).executed_by_tier_a_after)}
            for lab, op in (("No router", "tau_0"), ("LLM cap 10%", "esc_cap_0.10"), ("LLM cap 25%", "esc_cap_0.25"),
                            ("LLM cap 50%", "esc_cap_0.50"), ("LLM cap 75%", "esc_cap_0.75"))]
nop, yes = one(j5, words="none"), one(j5, words="stop")
D["giveup"] = [{"label": f"HR commands, held out (n = {int(yes.HR_n)})", "a": f(yes.HR_no_parse_before), "b": f(yes.HR_no_parse_after)},
               {"label": f"Svarah speech (n = {int(yes.SVA_n):,})", "a": f(yes.SVA_no_parse_before), "b": f(yes.SVA_no_parse_after)}]

# ---------------------------------------------------------------- tables
E = lambda x: html.escape(str(x))  # noqa: E731
pc = lambda x: "" if x is None or pd.isna(x) else f"{100 * float(x):.2f}%"  # noqa: E731
au = lambda x: "" if pd.isna(x) else f"{float(x):.4f}"  # noqa: E731
sg = lambda x: f"{100 * float(x):+.2f}".replace("-", "−") + " pts"  # noqa: E731


def pv(p):
    return "&lt; 0.001" if float(p) == 0 else f"{float(p):.3f}"


def table(title, head, rows, src, note=""):
    h = "".join(f"<th>{E(c)}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    n = f"<p class='note'>{note}</p>" if note else ""
    return (f"<h3>{E(title)}</h3><div class='scroll'><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>{n}"
            f"<p class='src'>Source: {E(src)}</p>")


T = []
c = meta["counts"]["train"]
T.append(table("RunPod: fine-tuning the 7B model (1 Dec)", ["Item", "Value"], [
    ["GPU", f"{ft['gpu']} 48 GB, rented at $0.61 an hour"],
    ["Base model", "Qwen2.5-7B-Instruct, 4-bit QLoRA, rank " + str(ft["settings"]["lora_r"])],
    ["Training examples", f"{ft['n_train']:,} ({c['gold']:,} gold texts, {c['asr_small.en']:,} small.en transcripts, {c['hr_refuse']} refusals)"],
    ["Training time", f"{ft['minutes']} min; stopped early at step {ft['global_step']} of 1,338 (epoch {ft['epochs_done']})"],
    ["Train loss / best dev loss", f"{ft['train_loss']:.4f} / {ft['best_eval_loss']:.4f}"],
    ["Dev plans exactly right", "2,444 of 4,074 = 59.99% (mixes gold text and transcripts, so not comparable with test)"],
    ["Held-out HR commands refused", "16 of 17"]],
    "results/ft_qwen2.5-7b-ft.json, data/ft/ft_meta.json, results/RUN_LOG.md", "The final bill was not recorded."))
T.append(table("Kaggle: every run", ["Run", "Hardware", "Time", "Result"], [
    ["Speech recognition, session 1", "2 × T4", "1,125.6 s", "Failed: all benchmark clips errored"],
    ["Speech recognition, session 2", "2 × T4", "216.0 s", "Failed: PyAV version clash"],
    ["Speech recognition, session 3", "2 × T4", "41,907.3 s", "65,746 clips transcribed"],
    ["Speech recognition, session 4", "2 × T4", "2,502.9 s", "Last 6,648 clips; all 72,394 done"],
    ["Fine-tuned LLM, version 1", "2 × T4", "not recorded", "Failed: torchao version clash"],
    ["Fine-tuned LLM, version 2", "2 × T4", f"{kag['total_s']:,} s", "4 × 600 answers"],
    ["4-bit model conversion", "CPU", "1,739.9 s", "4,683,073,632-byte model file"]],
    "results/RUN_LOG.md, cache_kaggle/tierb_kaggle_summary.json", "large-v3 speed on 2 × T4: 11,776 clips an hour (60-clip benchmark)."))
st = [["Speech recognition (s per clip)", "asr", p3lat.loc["asr"]], ["Parse and features (ms)", "parse_features", p3lat.loc["parse_features"]],
      ["Router R2 (ms)", "route_R2", p3lat.loc["route_R2"]], ["Router R3 (ms)", "route_R3", p3lat.loc["route_R3"]]]
rows = [[a, f"{r['mean']:g}", f"{stages.loc[k, 'mean']:g}", f"{stages.loc[k, 'p50']:g}", f"{stages.loc[k, 'p95']:g}", int(stages.loc[k, "n"])] for a, k, r in st]
x = stages.loc["tier_b_ft7b_q4km"]
rows.append(["LLM call (s)", f"{li['P3']['tierb_s']:g}", f"{x['mean']:g}", f"{x.p50:g}", f"{x.p95:g}", int(x.n)])
T.append(table("Laptop CPU: time per stage", ["Stage", "Paper 3 mean", "Journal mean", "Journal median", "Journal p95", "Journal n"], rows,
               "results/latency_journal.csv; Paper 3: latency.csv, tierb/latency_dev_v3.csv",
               "Paper 3's LLM time is from 20 calls; the journal's is from 600."))
rows = []
for lab, dev in (("All", "all"), ("Headset", "headset"), ("Far field", "far_field")):
    a, bb, d = (one(wer, split="test", device=dev, clip_set="paired", model=m) for m in ("small.en", "large-v3", "large-v3 minus small.en"))
    rows.append([lab, f"{int(a.n_clips):,}", pc(a.wer), pc(bb.wer), f"{sg(d.wer)} [{100 * d.ci_lo:.2f}, {100 * d.ci_hi:.2f}]".replace("[-", "[−").replace(", -", ", −"), pv(d.p_value)])
T.append(table("Word error rate, SLURP test", ["Microphone", "Clips", "small.en", "large-v3", "Change [95% CI]", "p"], rows, "results/asr/wer_compare.csv"))
rows = []
for run in ("Paper 3 (small.en)", "large-v3, Paper 3 clips", "large-v3, all clips"):
    t = rt[(rt.run == run) & (rt.kind == "tierA") & (rt.model == "all test clips")].iloc[0]
    rows.append([run, pc(t.y_intent), pc(t.y_exec), pc(t.no_parse)] + [au(one(rt, run=run, kind="model", model=m).auc) for m in ("R0", "R1", "R2", "R3")])
T.append(table("Tier A parser and router quality, 13,078 test clips", ["Speech recogniser", "Right intent", "Correct plan", "Gave up", "R0 AUC", "R1", "R2", "R3"],
               rows, "results/J3/routers_compare.csv",
               "The two large-v3 rows differ only in how many clips trained the routers. Retraining on all 72k clips took R3 from "
               f"{au(one(jf, unit='utterance', model='R3').auc_sub)} to {au(one(jf, unit='utterance', model='R3').auc_full)} (p &lt; 0.001)."))
r = p3op
rows = [["Paper 3 system", f"{pc(r.sys_exec)} [{100 * r.sys_exec_ci_lo:.2f}, {100 * r.sys_exec_ci_hi:.2f}]", pc(r.escalated), pc(r.wrong_exec), f"{r.mean_latency_s:.3f} s"]]
for rname in ("R2", "R3"):
    for lab, kw in (("Paper 3's threshold rule", dict(rule="system", policy="global", c_sf=5.0)), ("LLM cap 75%", dict(rule="esc_cap_0.75")),
                    ("LLM cap 50%", dict(rule="esc_cap_0.50")), ("LLM cap 25%", dict(rule="esc_cap_0.25")), ("LLM cap 10%", dict(rule="esc_cap_0.10"))):
        r = one(lat, system="J_lap", router=rname, **kw)
        rows.append([f"{rname}, {lab}", f"{pc(r.sys_exec)} [{100 * r.sys_exec_ci_lo:.2f}, {100 * r.sys_exec_ci_hi:.2f}]", pc(r.escalated), pc(r.wrong_exec), f"{r.mean_latency_s:.3f} s"])
for lab, rule in (("Always call the LLM", "tier_b_only"), ("Never call the LLM", "tier_a_only")):
    r = one(lat, system="J_lap", router="none", rule=rule)
    rows.append([lab, f"{pc(r.sys_exec)} [{100 * r.sys_exec_ci_lo:.2f}, {100 * r.sys_exec_ci_hi:.2f}]", pc(r.escalated), pc(r.wrong_exec), f"{r.mean_latency_s:.3f} s"])
T.append(table("Full system on the laptop, 600 test clips", ["Operating point", "Correct [95% CI]", "Sent to LLM", "Wrong action", "Time per command"], rows, "results/J4E4/latency_summary.csv"))
rows = []
for a, bname, lab in (("P3+ft", "P3", "Fine-tuned 7B vs Paper 3"), ("J", "P3+ft", "Add Whisper large-v3"), ("J", "P3", "Journal vs Paper 3")):
    r = one(cmp4, a=a, b=bname, metric="sys_exec", **BASE)
    rows.append([lab, pc(r.b_value), pc(r.a_value), f"{sg(r.delta_a_minus_b)} [{100 * r.ci_lo:.2f}, {100 * r.ci_hi:.2f}]", pv(r.p)])
for a, bname, lab in (("J_lap", "J", "Laptop 4-bit vs Kaggle fp16"),):
    r = one(cmpL, a=a, b=bname, router="none", rule="tier_b_only")
    rows.append([lab, pc(r.b_sys_exec), pc(r.a_sys_exec), f"{sg(r.delta)} [{100 * r.ci_lo:.2f}, {100 * r.ci_hi:.2f}]", pv(r.p)])
T.append(table("Paired tests on the same 600 clips", ["Comparison", "Before", "After", "Difference [95% CI]", "p"], rows,
               "results/J4E4/comparisons.csv, latency_comparisons.csv",
               "All at Paper 3's threshold rule (R2, one threshold), where the fine-tuned systems send every command to the LLM."))
T.append(table("Out-of-domain check in Tier A", ["Data", "n", "Gave up before", "Gave up after"],
               [["Held-out HR commands", int(yes.HR_n), pc(yes.HR_no_parse_before), pc(yes.HR_no_parse_after)],
                ["Svarah general speech", f"{int(yes.SVA_n):,}", pc(yes.SVA_no_parse_before), pc(yes.SVA_no_parse_after)]], "results/J5/test.csv",
               f"On {int(yes.slurp_n):,} real SLURP commands it stops {int(yes.slurp_fired_wrong_plan_stopped)} wrong plans and loses "
               f"{int(yes.slurp_fired_correct_plan_lost)} correct ones (Tier A alone: {pc(yes.slurp_y_exec_before)} to {pc(yes.slurp_y_exec_after)})."))

gj = one(gap, system="J", router="R3")
cap = one(lat, system="J_lap", router="R3", rule="esc_cap_0.75")
bo = one(lat, system="J_lap", router="none", rule="tier_b_only")
capcmp = one(cmpL, a="J_lap R3 esc_cap_0.75")
V = {
    "P3_SYS": pc(sysrow("P3").sys_exec), "J_SYS": pc(sysrow("J").sys_exec), "JL_SYS": pc(sysrow("J_lap").sys_exec),
    "P3FT_SYS": pc(sysrow("P3+ft").sys_exec),
    "WER_A": pc(D["wer"][0]["a"]), "WER_B": pc(D["wer"][0]["b"]), "TB_A": pc(D["tierb"][1]["v"]), "TB_B": pc(D["tierb"][4]["v"]),
    "R3_A": au(D["routers"][3]["a"][0]), "R3_B": au(D["routers"][3]["b"][0]), "T_A": f"{D['p3op']['x']:.2f} s",
    "T_B": f"{sysrow('J_lap').mean_latency_s:.2f} s",
    "ASR_S": f"{li['J_lap']['asr_s']:.2f} s", "PARSE_MS": f"{stages.loc['parse_features', 'mean']:.2f} ms", "R3_MS": f"{stages.loc['route_R3', 'mean']:.2f} ms",
    "LLM_S": f"{li['J_lap']['tierb_s']:.2f} s", "TIERA": pc(one(lat, system="J_lap", router="none", rule="tier_a_only").sys_exec),
    "TIERB": pc(bo.sys_exec), "ORACLE": pc(gj.oracle), "BEST_DEV": f"{best:.4f}",
    "CAP_SYS": pc(cap.sys_exec), "CAP_ESC": pc(cap.escalated), "CAP_T": f"{cap.mean_latency_s:.2f} s", "BO_T": f"{bo.mean_latency_s:.2f} s",
    "CAP_D": sg(capcmp.delta), "CAP_P": f"{capcmp.p:.3f}", "CAP_LO": f"{-100 * capcmp.ci_lo:.2f}", "P3_A": pc(one(e4, system="P3", router="none", rule="tier_a_only").sys_exec), "FT_MIN": f"{ft['minutes']}",
    "OOD_B": pc(D["ood"][4]["a"]), "OOD_A": pc(D["ood"][4]["b"]), "AONLY": int(gj.a_only), "BONLY": int(gj.b_only),
}
nl = one(jf, unit="utterance", model="R3nolp").auc_full
V["R3NOLP"] = au(nl)


def main():
    t = (ROOT / "scripts/j_report_template.html").read_text(encoding="utf-8")
    for k, v in V.items():
        t = t.replace("{{" + k + "}}", str(v))
    t = t.replace("/*DATA*/null", json.dumps(D)).replace("<!--TABLES-->", "\n".join(T))
    left = [p.split("}}")[0] for p in t.split("{{")[1:]]
    assert not left, left
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(t, encoding="utf-8")
    print("wrote", OUT, len(t))
    print(json.dumps(V, indent=1))


if __name__ == "__main__":
    main()
