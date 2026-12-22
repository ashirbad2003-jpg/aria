"""Plan D: Tier B test scores, E4 (what escalation buys) and traces, on the SLURP Tier B sample.

    python scripts/e4_replay.py score    # -> results/tierb/test_scores.csv, test_per_clip.csv
    python scripts/e4_replay.py replay   # -> results/E4/cost_curve.csv, cost_grid_risk.csv, summary.csv, comparisons.csv
    python scripts/e4_replay.py traces   # -> results/traces.json
    python scripts/e4_replay.py all
    options: --cache DIR (Tier B caches; default cache/tierb)  --out DIR (default results)

Inputs (nothing is fitted here; test is only evaluated):
  data/manifests/tierb_sample_slurp.json   600 test clips, equal counts per R2 decile (seed 42); first 200 = ablations
  cache/features/slurp.parquet             Tier A plan outcome (y_exec, y_intent), features, ASR text
  cache/seq/slurp.npz                      word sequences X for R3
  domains/slurp/router_R2.json, router_R3_s42..46.json   D2 bundles (isotonic + tau from calibration only)
  cache/tierb/slurp_<model>[_<condition>].jsonl          Tier B answers (lab PC, via import_lab_results.py)
  results/latency.csv, results/tierb/latency_dev_v3.csv  laptop timings (decision 20)

Routing (brief L3): Tier A if s >= tau(plan), else Tier B. SLURP plans have one intent, so
tau(plan) = tau of the risk class of Tier A's intent. Every sampled clip has a Tier A and a
Tier B answer, so any tau is replayed offline without new LLM calls.

System outcome per clip: routed to A -> Tier A's y_exec; routed to B -> Tier B's y_exec
(CLARIFY / REFUSE / INVALID = not executed, counted separately). "Wrong execution" = a plan
that runs and differs from gold (a Tier A silent failure or a wrong Tier B PLAN).
Mean latency per command = ASR + parse/features + route (laptop means) + Tier B mean call
time x escalation rate (Tier A execution is not timed: no database on SLURP).

The sample has equal counts per decile of the test population's R2 score (proportional
allocation), so unweighted means estimate the routed test population.
R3 = mean over its 5 seed bundles, each with its own isotonic map and tau.
Bootstrap: 1,000 resamples of utterances (slurp_id), seed 42; paired differences use the
same resamples; p = two-sided bootstrap p-value.

Missing Tier B answers (e.g. the smoke kit) -> refused unless --out is outside results/,
so partial numbers never reach the paper.
"""
import argparse
import csv
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from aria.router_p3 import RouterBundle  # noqa: E402
from tierb import plan_outcome  # noqa: E402

CORPUS = "slurp"
DOM = ROOT / "domains" / CORPUS
MODELS = ["qwen2.5:3b-instruct", "qwen2.5:7b-instruct"]
SHORT = {"qwen2.5:3b-instruct": "3B", "qwen2.5:7b-instruct": "7B"}
CONDITIONS = ["main", "noclarify", "unconstrained"]
ROUTERS = {"R2": ["router_R2.json"], "R3": [f"router_R3_s{s}.json" for s in range(42, 47)]}
TAUS = np.round(np.arange(0.0, 1.0001, 0.05), 2)
C_SF = [2.0, 5.0, 10.0]
MAIN_CSF = 5.0
SYSTEM_LLM = "qwen2.5:7b-instruct"     # chosen on dev (A2, decision 16); used for traces
TRACE_ROUTER = "R2"                     # one bundle, per-feature contributions can be shown
SEED = 42
N_BOOT = 1000
METRICS = ["sys_exec", "wrong_exec", "no_exec", "escalated", "silent_failure", "false_escalation",
           "recovered", "lost", "clarify", "refuse", "invalid"]


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
def cache_path(cache_dir, model, cond):
    return Path(cache_dir) / f"{CORPUS}_{model.replace(':', '-')}{'' if cond == 'main' else '_' + cond}.jsonl"


def clip_table(ids, split):
    """Features, gold and risk class for the sampled clips of one split, in sample order."""
    feat = pd.read_parquet(ROOT / "cache" / "features" / f"{CORPUS}.parquet").set_index("id").loc[ids].reset_index()
    assert (feat.split == split).all() and (feat.no_parse == 0).all() and (feat.gate_pass == 1).all()
    man = {r["id"]: r for r in map(json.loads, open(ROOT / "data" / "manifests" / f"{CORPUS}.jsonl", encoding="utf-8"))
           if r["id"] in set(ids)}
    feat["cluster"] = [str(man[i]["slurp_id"]) for i in feat.id]
    feat["gold_entities"] = [man[i]["gold_entities"] for i in feat.id]
    feat["gold_text"] = [man[i]["gold_text"] for i in feat.id]
    risk = json.loads((DOM / "risk.json").read_text())["classes"]
    feat["risk"] = feat.pred_intent.map(risk).fillna("write")
    return feat


def score_routers(feat):
    """Scores of every D2 bundle (R2; R3's 5 seeds) on the clips, with each bundle's calibration taus."""
    z = np.load(ROOT / "cache" / "seq" / f"{CORPUS}.npz")
    X, off, sid = z["X"], z["offsets"], z["ids"]
    pos = {c: i for i, c in enumerate(sid)}
    seqs = [X[off[pos[c]]:off[pos[c] + 1]] for c in feat.id]
    routers = {}
    for name, files in ROUTERS.items():
        per = []
        for f in files:
            b = RouterBundle(DOM / f)
            raw = b.raw(feat[b.features].to_numpy(), seqs if b.b.get("weights_file") else None)
            per.append({"file": f, "bundle": b, "raw": raw, "s": b.calibrated(raw),
                        "tau": {c: b.tau(c) for c in C_SF}})
        routers[name] = per
    return routers


def load_answers(paths):
    """{key: path} -> {key: {id: answer}} (a missing file gives an empty dict)."""
    tb = {}
    for key, p in paths.items():
        ans = {}
        if p.exists():
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    d = json.loads(line)
                    ans[d["id"]] = d
        tb[key] = ans
    return tb


def load(cache_dir):
    sample = json.loads((ROOT / "data" / "manifests" / f"tierb_sample_{CORPUS}.json").read_text())
    ids, abl = sample["ids"], sample["ablation_ids"]
    feat = clip_table(ids, "test")
    routers = score_routers(feat)
    tb = load_answers({(m, cond): cache_path(cache_dir, m, cond) for m in MODELS for cond in CONDITIONS})
    return feat, ids, abl, routers, tb


def id_sets(ids, abl, tb, out_dir):
    """The clip sets each Tier B condition was run on; refuse incomplete runs for results/."""
    want = {"main": ids, "noclarify": abl, "unconstrained": abl}
    missing = {(m, c): [i for i in want[c] if i not in tb[(m, c)]] for m in MODELS for c in CONDITIONS}
    n_miss = sum(len(v) for v in missing.values())
    if n_miss:
        for (m, c), v in missing.items():
            print(f"  {SHORT[m]} {c}: {len(want[c]) - len(v)}/{len(want[c])} answers")
        inside = Path(out_dir).resolve() == (ROOT / "results").resolve() or \
            (ROOT / "results").resolve() in Path(out_dir).resolve().parents
        if inside:
            raise SystemExit(f"INCOMPLETE Tier B answers ({n_miss} missing): not writing to {out_dir}. "
                             "Import the lab results first (scripts/import_lab_results.py).")
        print(f"INCOMPLETE Tier B answers ({n_miss} missing): smoke mode, only clips answered in every job are used.")
        have = [i for i in ids if all(i in tb[(m, "main")] for m in MODELS)]
        have_abl = [i for i in abl if all(i in tb[(m, c)] for m in MODELS for c in CONDITIONS)]
        return {"600": have, "200": have_abl}, False
    return {"600": ids, "200": abl}, True


def latency_base():
    lat = pd.read_csv(ROOT / "results" / "latency.csv").set_index("stage")
    base = {"asr_s": float(lat.loc["asr", "mean"]), "parse_s": float(lat.loc["parse_features", "mean"]) / 1000,
            "route_s": {"R2": float(lat.loc["route_R2", "mean"]) / 1000,
                        "R3": float(lat.loc["route_R3", "mean"]) / 1000}}
    tbl = pd.read_csv(ROOT / "results" / "tierb" / "latency_dev_v3.csv")
    base["tierb_s"] = {m: float(tbl[tbl.model == m].iloc[-1]["mean_s"]) for m in MODELS}
    return base


# ----------------------------------------------------------------------
# Per-clip outcomes
# ----------------------------------------------------------------------
def tierb_arrays(feat, ans, idx):
    y, yi, typ = [], [], []
    for i in idx:
        r = feat.iloc[i]
        a = ans[r.id]
        o = plan_outcome(a, r.gold_intent, r.gold_entities)
        y.append(o["y_exec"])
        yi.append(o["y_intent"])
        typ.append(a.get("type"))
    return np.array(y, int), np.array(yi, int), np.array(typ, dtype=object)


def per_clip(yA, s, tau_clip, yB, typB):
    toA = s >= tau_clip
    esc = ~toA
    planB = typB == "PLAN"
    out = {"sys_exec": np.where(toA, yA, yB), "wrong_exec": np.where(toA, yA == 0, planB & (yB == 0)),
           "no_exec": esc & ~planB, "escalated": esc, "silent_failure": toA & (yA == 0),
           "false_escalation": esc & (yA == 1), "recovered": esc & (yA == 0) & (yB == 1),
           "lost": esc & (yA == 1) & (yB == 0), "clarify": esc & (typB == "CLARIFY"),
           "refuse": esc & (typB == "REFUSE"), "invalid": esc & (typB == "INVALID")}
    return {k: v.astype(float) for k, v in out.items()}


def routed(router_seeds, idx, risk, yA, yB, typB, tau_of):
    """Per-clip outcomes averaged over the router's seeds (R3: 5 bundles)."""
    runs = []
    for r in router_seeds:
        runs.append(per_clip(yA, r["s"][idx], tau_of(r, risk), yB, typB))
    return {k: np.mean([q[k] for q in runs], axis=0) for k in METRICS}


def global_tau(t):
    return lambda r, risk: np.full(len(risk), float(t))


def risk_tau(t_read, t_write):
    return lambda r, risk: np.where(risk == "read", float(t_read), float(t_write))


def calib_tau(c_sf, policy):
    def f(r, risk):
        t = r["tau"][c_sf]
        return np.full(len(risk), t["global"]) if policy == "global" else \
            np.where(risk == "read", t["read"], t["write"])
    return f


def boot_index(clusters, seed=SEED, n=N_BOOT):
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))]) for _ in range(n)]


def ci(v, boots):
    b = np.array([v[ix].mean() for ix in boots])
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def paired(v1, v2, boots):
    d = np.array([v1[ix].mean() - v2[ix].mean() for ix in boots])
    p = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
    return float(v1.mean() - v2.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), p


class Ctx:
    """Everything the replay needs for one clip set (600 main or 200 ablation)."""

    def __init__(self, feat, routers, tb, ids):
        pos = {c: i for i, c in enumerate(feat.id)}
        self.idx = np.array([pos[i] for i in ids], int)
        self.ids = ids
        self.risk = feat.risk.to_numpy()[self.idx]
        self.yA = feat.y_exec.to_numpy(int)[self.idx]
        self.yA_int = feat.y_intent.to_numpy(int)[self.idx]
        self.routers = routers
        self.B = {k: tierb_arrays(feat, v, self.idx) for k, v in tb.items() if all(i in v for i in ids)}
        self.boots = boot_index(feat.cluster.to_numpy()[self.idx])

    def run(self, router, model, cond, tau_of):
        yB, _, typB = self.B[(model, cond)]
        return routed(self.routers[router], self.idx, self.risk, self.yA, yB, typB, tau_of)


def summarise(pc, lat, router, model):
    row = {k: round(float(pc[k].mean()), 4) for k in METRICS}
    row["mean_latency_s"] = round(lat["asr_s"] + lat["parse_s"] + (lat["route_s"][router] if router else 0.0)
                                  + float(pc["escalated"].mean()) * lat["tierb_s"][model], 3)
    return row


# ----------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------
def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, f"({len(rows)} rows)")


def cmd_score(feat, sets, routers, tb, out, lat):
    rows, clips = [], []
    for model in MODELS:
        for cond, set_name in [("main", "600"), ("main", "200"), ("noclarify", "200"), ("unconstrained", "200")]:
            ids = sets[set_name]
            c = Ctx(feat, routers, {(model, cond): tb[(model, cond)]}, ids)
            yB, yBi, typ = c.B[(model, cond)]
            lo, hi = ci(yB.astype(float), c.boots)
            lab = [tb[(model, cond)][i].get("latency_s") for i in ids]  # per-call time on the machine that ran the job
            lab = [x for x in lab if x is not None]
            rows.append({"model": model, "condition": cond, "clip_set": set_name, "n": len(ids),
                         "correct_plan_rate": round(yB.mean(), 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                         "intent_correct_rate": round(yBi.mean(), 4),
                         **{f"{t.lower()}_rate": round(float(np.mean(typ == t)), 4)
                            for t in ("PLAN", "REFUSE", "CLARIFY", "INVALID")},
                         "tier_a_y_exec_same_clips": round(c.yA.mean(), 4),
                         "only_b_right": int(np.sum((yB == 1) & (c.yA == 0))),
                         "only_a_right": int(np.sum((yB == 0) & (c.yA == 1))),
                         "both_right": int(np.sum((yB == 1) & (c.yA == 1))),
                         "neither": int(np.sum((yB == 0) & (c.yA == 0))),
                         "mean_call_latency_s": round(float(np.mean(lab)), 3) if lab else None})
            if set_name == "600" or cond != "main":
                for k, i in enumerate(ids):
                    a = tb[(model, cond)][i]
                    clips.append({"id": i, "model": model, "condition": cond, "type": a.get("type"),
                                  "intent": a.get("intent"), "slots": json.dumps(a.get("slots") or {}, ensure_ascii=False),
                                  "question": a.get("question"), "y_exec": int(yB[k]), "y_intent": int(yBi[k]),
                                  "gold_intent": feat.gold_intent.iloc[c.idx[k]],
                                  "tier_a_intent": feat.pred_intent.iloc[c.idx[k]], "tier_a_y_exec": int(c.yA[k])})
    write_csv(Path(out) / "tierb" / "test_scores.csv", rows)
    write_csv(Path(out) / "tierb" / "test_per_clip.csv", clips)
    for r in rows:
        print(f"  {SHORT[r['model']]} {r['condition']:13s} n={r['n']:3d}  correct {r['correct_plan_rate']:.4f} "
              f"[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]  intent {r['intent_correct_rate']:.4f}  PLAN {r['plan_rate']:.3f} "
              f"REFUSE {r['refuse_rate']:.3f} CLARIFY {r['clarify_rate']:.3f} INVALID {r['invalid_rate']:.3f}  "
              f"(Tier A {r['tier_a_y_exec_same_clips']:.4f})")


def cmd_replay(feat, sets, routers, tb, out, lat):
    ctx = {"600": Ctx(feat, routers, tb, sets["600"]), "200": Ctx(feat, routers, tb, sets["200"])}
    jobs = [("600", "main"), ("200", "main"), ("200", "noclarify"), ("200", "unconstrained")]
    curve, grid, summary, comp = [], [], [], []
    for set_name, cond in jobs:
        c = ctx[set_name]
        for router in ROUTERS:
            for model in MODELS:
                key = {"clip_set": set_name, "tierb_condition": cond, "router": router, "llm": SHORT[model]}
                for t in TAUS:
                    pc = c.run(router, model, cond, global_tau(t))
                    curve.append({**key, "policy": "global", "tau": t, **summarise(pc, lat, router, model)})
                if set_name == "600":
                    for tr in TAUS:
                        for tw in TAUS:
                            pc = c.run(router, model, cond, risk_tau(tr, tw))
                            grid.append({**key, "tau_read": tr, "tau_write": tw, **summarise(pc, lat, router, model)})
                for c_sf in C_SF:
                    for policy in ("global", "risk"):
                        pc = c.run(router, model, cond, calib_tau(c_sf, policy))
                        t = [r["tau"][c_sf] for r in routers[router]]
                        taus = {"tau_global": np.mean([q["global"] for q in t]), "tau_read": np.mean([q["read"] for q in t]),
                                "tau_write": np.mean([q["write"] for q in t])}
                        row = {**key, "policy": policy, "c_sf": c_sf,
                               **{k: round(float(v), 4) for k, v in taus.items()}, **summarise(pc, lat, router, model)}
                        for m in ("sys_exec", "wrong_exec", "escalated"):
                            row[f"{m}_ci_lo"], row[f"{m}_ci_hi"] = (round(x, 4) for x in ci(pc[m], c.boots))
                        summary.append(row)
            # references (no router): Tier A only, Tier B only, oracle
            for model in MODELS:
                if router != "R2":
                    continue
                yB, _, typB = c.B[(model, cond)]
                n = len(c.yA)
                key = {"clip_set": set_name, "tierb_condition": cond, "router": "none", "llm": SHORT[model]}
                refs = {"tier_a_only": per_clip(c.yA, np.ones(n), np.zeros(n), yB, typB),
                        "tier_b_only": per_clip(c.yA, np.zeros(n), np.ones(n), yB, typB)}
                refs["oracle"] = dict(refs["tier_b_only"], sys_exec=np.maximum(c.yA, yB).astype(float))
                for name, pc in refs.items():
                    row = {**key, "policy": name, "c_sf": None, "tau_global": None, "tau_read": None, "tau_write": None,
                           **summarise(pc, lat, None, model)}
                    for m in ("sys_exec", "wrong_exec", "escalated"):
                        row[f"{m}_ci_lo"], row[f"{m}_ci_hi"] = (round(x, 4) for x in ci(pc[m], c.boots))
                    if name == "oracle":    # an upper bound on y_exec only (either tier right), not a policy
                        row.update({k: None for k in METRICS if k != "sys_exec"}, mean_latency_s=None,
                                   wrong_exec_ci_lo=None, wrong_exec_ci_hi=None, escalated_ci_lo=None,
                                   escalated_ci_hi=None)
                    summary.append(row)

    # paired comparisons at the main operating point (c_sf = 5)
    def op(c, router, model, cond, policy, c_sf=MAIN_CSF):
        return c.run(router, model, cond, calib_tau(c_sf, policy))

    def add(what, c, set_name, a, b, label_a, label_b):
        for m in ("sys_exec", "wrong_exec", "escalated"):
            d, lo, hi, p = paired(a[m], b[m], c.boots)
            comp.append({"comparison": what, "clip_set": set_name, "a": label_a, "b": label_b, "metric": m,
                         "a_value": round(float(a[m].mean()), 4), "b_value": round(float(b[m].mean()), 4),
                         "delta_a_minus_b": round(d, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "p": round(p, 4)})

    c = ctx["600"]
    for router in ROUTERS:
        for model in MODELS:
            tag = f"{router}+{SHORT[model]}"
            add("risk vs global tau", c, "600", op(c, router, model, "main", "risk"),
                op(c, router, model, "main", "global"), f"{tag} risk", f"{tag} global")
            yB, _, typB = c.B[(model, "main")]
            n = len(c.yA)
            add("system vs Tier A only", c, "600", op(c, router, model, "main", "risk"),
                per_clip(c.yA, np.ones(n), np.zeros(n), yB, typB), f"{tag} risk", "Tier A only")
        add("7B vs 3B", c, "600", op(c, router, MODELS[1], "main", "risk"), op(c, router, MODELS[0], "main", "risk"),
            f"{router}+7B risk", f"{router}+3B risk")
    for model in MODELS:
        add("R3 vs R2", c, "600", op(c, "R3", model, "main", "risk"), op(c, "R2", model, "main", "risk"),
            f"R3+{SHORT[model]} risk", f"R2+{SHORT[model]} risk")
    c = ctx["200"]
    for router in ROUTERS:
        for model in MODELS:
            tag = f"{router}+{SHORT[model]}"
            add("with vs without CLARIFY", c, "200", op(c, router, model, "main", "risk"),
                op(c, router, model, "noclarify", "risk"), f"{tag} main", f"{tag} noclarify")
            add("schema vs unconstrained", c, "200", op(c, router, model, "main", "risk"),
                op(c, router, model, "unconstrained", "risk"), f"{tag} main", f"{tag} unconstrained")

    d = Path(out) / "E4"
    write_csv(d / "cost_curve.csv", curve)
    write_csv(d / "cost_grid_risk.csv", grid)
    write_csv(d / "summary.csv", summary)
    write_csv(d / "comparisons.csv", comp)
    (d / "replay_config.json").write_text(json.dumps({
        "date": datetime.now().isoformat(timespec="seconds"), "clip_sets": {k: len(v) for k, v in sets.items()},
        "routers": ROUTERS, "llms": MODELS, "taus": TAUS.tolist(), "c_sf": C_SF, "c_fe": 1.0, "main_c_sf": MAIN_CSF,
        "latency": lat, "bootstrap": {"n": N_BOOT, "unit": "slurp_id", "seed": SEED}}, indent=1))
    for r in summary:
        if r["c_sf"] in (MAIN_CSF, None) and r["clip_set"] == "600":
            print(f"  {r['router']:4s} {r['llm']} {r['policy']:11s} y_exec {r['sys_exec']} "
                  f"[{r['sys_exec_ci_lo']}, {r['sys_exec_ci_hi']}]  wrong {r['wrong_exec']}  esc {r['escalated']}  "
                  f"lat {r['mean_latency_s']}")


def cmd_traces(feat, sets, routers, tb, out, lat):
    from aria.tier_a import TierA
    c = Ctx(feat, routers, tb, sets["600"])
    b = routers[TRACE_ROUTER][0]
    t = b["tau"][MAIN_CSF]
    s = b["s"][c.idx]
    tau_clip = np.where(c.risk == "read", t["read"], t["write"])
    toA = s >= tau_clip
    yB, _, typB = c.B[(SYSTEM_LLM, "main")]
    r3 = np.mean([r["s"][c.idx] for r in routers["R3"]], axis=0)
    cats = [("tier_a_success", toA & (c.yA == 1) & (c.risk == "read")),
            ("tier_a_success", toA & (c.yA == 1) & (c.risk == "write")),
            ("clarify", ~toA & (typB == "CLARIFY")),
            ("tier_b_recovery", ~toA & (c.yA == 0) & (yB == 1)),
            ("silent_failure_caught_intent_right", ~toA & (c.yA == 0) & (c.yA_int == 1)),
            ("silent_failure_caught_intent_wrong", ~toA & (c.yA == 0) & (c.yA_int == 0))]
    rng = random.Random(SEED)
    chosen, used = [], set()
    for k, (cat, m) in enumerate(cats):
        pool = sorted(c.ids[j] for j in np.where(m)[0] if c.ids[j] not in used)
        if not pool and cat == "tier_a_success":        # no clip of this risk class: any Tier A success
            pool = sorted(c.ids[j] for j in np.where(toA & (c.yA == 1))[0] if c.ids[j] not in used)
        if not pool:
            print(f"  no eligible clip for {cat}")
            continue
        cid = rng.choice(pool)
        used.add(cid)
        chosen.append((cat, cid))
    asr = {}
    want = {cid for _, cid in chosen}
    for line in open(ROOT / "cache" / "asr" / f"{CORPUS}.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if d["id"] in want:
            asr[d["id"]] = d
    tier = TierA.load(DOM)
    bb = b["bundle"].b
    recs = []
    for cat, cid in chosen:
        j = c.ids.index(cid)
        i = c.idx[j]
        r = feat.iloc[i]
        p = tier.parse(r.asr_text)
        assert p.intent == r.pred_intent, (cid, p.intent, r.pred_intent)
        x = r[bb["feature_order"]].to_numpy(float)
        zc = (x - np.array(bb["scaler_mean"])) / np.array(bb["scaler_scale"]) * np.array(bb["weights"])
        ans = tb[(SYSTEM_LLM, "main")][cid]
        tier_used = "A" if toA[j] else "B"
        executed = ({"intent": r.pred_intent, "slots": json.loads(r.pred_slots) if isinstance(r.pred_slots, str)
                     else r.pred_slots} if tier_used == "A" else
                    ({"intent": ans.get("intent"), "slots": ans.get("slots")} if ans.get("type") == "PLAN" else None))
        recs.append({
            "category": cat, "id": cid, "device": r.device, "scenario": r.scenario,
            "gold": {"text": r.gold_text, "intent": r.gold_intent, "slots": r.gold_entities},
            "asr": {"text": asr[cid]["text"], "words": asr[cid]["words"], "avg_lp": asr[cid]["avg_lp"],
                    "min_lp": asr[cid]["min_lp"], "p_ns": asr[cid]["p_ns"], "dur_s": asr[cid]["dur_s"]},
            "tier_a": {"tokens": p.tokens, "roles": p.roles, "intent": p.intent, "slots": p.slots,
                       "missing": p.missing, "y_intent": int(r.y_intent), "y_exec": int(r.y_exec)},
            "features": {k: float(r[k]) for k in bb["feature_order"]},
            "extras": {"speak_rate": float(r.speak_rate), "mean_word_dur": float(r.mean_word_dur)},
            "router": {"model": TRACE_ROUTER, "raw": float(b["raw"][i]), "s": float(s[j]), "risk_class": r.risk,
                       "tau": float(tau_clip[j]), "c_sf": MAIN_CSF, "tier": tier_used,
                       "logit_contributions": {k: round(float(v), 4) for k, v in zip(bb["feature_order"], zc)},
                       "bias": bb["bias"], "r3_s_5seed_mean": float(r3[j])},
            "tier_b": {"model": SYSTEM_LLM, "answer": {k: ans.get(k) for k in ("type", "intent", "slots", "question")},
                       "y_exec": int(yB[j]), "used": tier_used == "B"},
            "outcome": {"executed_plan": executed, "y_exec": int(r.y_exec if tier_used == "A" else yB[j]),
                        "note": "CLARIFY/REFUSE = not executed" if tier_used == "B" and ans.get("type") != "PLAN" else ""},
            "latency_model_s": round(lat["asr_s"] + lat["parse_s"] + lat["route_s"][TRACE_ROUTER]
                                     + (lat["tierb_s"][SYSTEM_LLM] if tier_used == "B" else 0.0), 3)})
    doc = {"note": ("6 real SLURP test clips from the Tier B sample, chosen by rule with seed 42 (one random clip per "
                    "category, categories in a fixed order, no clip reused). Router R2 at the calibration risk tau "
                    "(c_sf = 5); LLM = the dev-chosen qwen2.5:7b-instruct, prompt v3. latency_model_s = laptop mean "
                    "stage times (results/latency.csv, results/tierb/latency_dev_v3.csv), not a per-clip measurement."),
           "date": datetime.now().isoformat(timespec="seconds"), "traces": recs}
    dest = Path(out) / "traces.json"
    dest.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", dest, [(x["category"], x["id"]) for x in recs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "replay", "traces", "all"])
    ap.add_argument("--cache", default=str(ROOT / "cache" / "tierb"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    a = ap.parse_args()
    feat, ids, abl, routers, tb = load(a.cache)
    sets, complete = id_sets(ids, abl, tb, a.out)
    print(f"clip sets: 600 -> {len(sets['600'])}, 200 -> {len(sets['200'])}; complete={complete}")
    lat = latency_base()
    cmds = {"score": [cmd_score], "replay": [cmd_replay], "traces": [cmd_traces],
            "all": [cmd_score, cmd_replay, cmd_traces]}[a.cmd]
    for f in cmds:
        f(feat, sets, routers, tb, a.out, lat)


if __name__ == "__main__":
    main()
