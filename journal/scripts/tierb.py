"""Phase 7: Tier B (local LLM, schema-constrained) on a corpus.

    python scripts/tierb.py latency slurp --models qwen2.5:3b-instruct qwen2.5:7b-instruct
    python scripts/tierb.py sample  slurp --router R2 [--n 600]
    python scripts/tierb.py run     slurp --model qwen2.5:3b-instruct [--condition main|noclarify|unconstrained]
    python scripts/tierb.py sample  slurp --split calib    # E4 system tau: 600 calibration clips (option 2, 29 Sep)
    python scripts/tierb.py run     slurp --split calib --model ...   # -> cache/tierb/slurp_calib_<model>.jsonl
    python scripts/tierb.py score   slurp --model qwen2.5:3b-instruct

Plan schema and prompt come from D1 (`aria.tier_b_local.build_plan_schema`,
`build_prompt`); the prompt shows one TRAIN example per intent (seeded choice).
Input to Tier B is the ASR transcript (what the system actually has).
temperature 0, seed 42.

sample: a fixed stratified random sample of test clips (router population),
stratified over deciles of the router's raw score (seed 42). Saved to
data/manifests/tierb_sample_<corpus>.json with the first 200 ids marked for
the ablations.

run: every sampled clip gets an answer, cached one line per clip in
cache/tierb/<corpus>_<model>[_<condition>].jsonl (resumable).

score: y_exec of the Tier B plan against gold (same rule as Tier A); CLARIFY,
REFUSE and invalid outputs count as not executed and are reported separately.
Writes results/tierb/<corpus>_<model>.csv (per clip) and a summary line.
"""
import argparse
import csv
import json
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aria.tier_b_local import SchemaTierB, build_plan_schema, build_prompt  # noqa: E402

SEED = 42


def examples(corpus):
    rows = [json.loads(l) for l in open(ROOT / "data" / "manifests" / f"{corpus}.jsonl", encoding="utf-8")
            if '"split": "train"' in l]
    by = {}
    for r in rows:
        by.setdefault(r["gold_intent"], []).append(r["gold_text"])
    rng = random.Random(SEED)
    return {i: rng.choice(sorted(set(v))) for i, v in sorted(by.items())}


def worked_examples(corpus, n=8):
    """n TRAIN utterances with at least one slot, from n different scenarios (seed 42),
    written as the PLAN answer Tier B should give (gold intent + gold slots)."""
    rows = [json.loads(l) for l in open(ROOT / "data" / "manifests" / f"{corpus}.jsonl", encoding="utf-8")
            if '"split": "train"' in l]
    by_scen = {}
    for r in rows:
        if r.get("gold_entities"):
            by_scen.setdefault(r.get("scenario") or r["gold_intent"], []).append(r)
    rng = random.Random(SEED)
    scen = rng.sample(sorted(by_scen), min(n, len(by_scen)))
    out = []
    for sc in scen:
        r = rng.choice(sorted(by_scen[sc], key=lambda x: x["id"]))
        slots = {}
        for t, v in r["gold_entities"]:
            slots.setdefault(t, v)
        out.append({"text": r["gold_text"], "answer": {"type": "PLAN", "intent": r["gold_intent"], "slots": slots}})
    return out


def worked_examples_noslots(corpus, n=2):
    """n TRAIN utterances whose gold plan has no slots (seed 42), for prompt v3."""
    rows = [json.loads(l) for l in open(ROOT / "data" / "manifests" / f"{corpus}.jsonl", encoding="utf-8")
            if '"split": "train"' in l]
    pool = sorted({(r["gold_text"], r["gold_intent"]) for r in rows if not r.get("gold_entities")})
    rng = random.Random(SEED + 1)
    return [{"text": t, "answer": {"type": "PLAN", "intent": i, "slots": {}}} for t, i in rng.sample(pool, n)]


def required_slots(corpus):
    sch = json.loads((ROOT / "domains" / corpus / "schema.json").read_text(encoding="utf-8"))
    return {i: v.get("required", []) for i, v in sch["intents"].items()}


PROMPT_VERSION = {"slurp": "v3"}   # FROZEN 2026-09-26 after SLURP dev tuning (A1); see domains/slurp/tierb_prompt.json


def make_tierb(corpus, model, condition="main", version=None):
    version = version or PROMPT_VERSION.get(corpus, "v1")
    ps = build_plan_schema(ROOT / "domains" / corpus, allow_clarify=(condition != "noclarify"),
                           per_intent=(version == "v3"))
    worked = None
    if version == "v2":
        worked = worked_examples(corpus)
    elif version == "v3":   # + two train commands whose gold plan has no slots
        worked = worked_examples(corpus) + worked_examples_noslots(corpus)
    prompt = build_prompt(ps, examples(corpus), version=version, worked=worked,
                          required=required_slots(corpus))
    return SchemaTierB(ps, prompt, model=model, constrained=(condition != "unconstrained"), seed=SEED), ps


def plan_outcome(ans, gold_intent, gold_entities):
    """y_exec of a Tier B answer: PLAN with the gold intent and the gold slot multiset
    (normalised values). REFUSE / CLARIFY / invalid -> not executed."""
    from aria.tier_a import slot_multiset
    if ans.get("type") != "PLAN":
        return {"y_intent": 0, "y_exec": 0}
    y_int = int(ans.get("intent") == gold_intent)
    pred = list((ans.get("slots") or {}).items())
    return {"y_intent": y_int, "y_exec": int(y_int and slot_multiset(pred) == slot_multiset(gold_entities))}


def cmd_devtune(a):
    """Prompt development on DEV clips only (router population, seed 42)."""
    import pandas as pd
    df = pd.read_parquet(ROOT / "cache" / "features" / f"{a.corpus}.parquet")
    dev = df[(df.split == "dev") & (df.no_parse == 0) & (df.gate_pass == 1)].reset_index(drop=True)
    ids = random.Random(SEED).sample(sorted(dev.id), a.n)
    man = {r["id"]: r for r in map(json.loads, open(ROOT / "data" / "manifests" / f"{a.corpus}.jsonl",
                                                      encoding="utf-8")) if r["id"] in set(ids)}
    text = dict(zip(dev.id, dev.asr_text))
    tb, _ = make_tierb(a.corpus, a.model, version=a.version)
    cache = ROOT / "cache" / "tierb_dev" / f"{a.corpus}_{a.model.replace(':', '-')}_{a.version}.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    got = {}
    if cache.exists():
        for l in open(cache, encoding="utf-8"):
            d = json.loads(l)
            got[d["id"]] = d
    with open(cache, "a", encoding="utf-8") as fh:
        for cid in ids:
            if cid in got:
                continue
            r = tb.plan(text[cid])
            if r["type"] == "ERROR":
                raise SystemExit(f"endpoint error: {r['reason']}")
            rec = {"id": cid, "model": a.model, "version": a.version, **r}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            got[cid] = rec
    res = [dict(plan_outcome(got[c], man[c]["gold_intent"], man[c]["gold_entities"]), type=got[c]["type"],
                latency=got[c]["latency_s"]) for c in ids]
    n = len(res)
    row = {"corpus": a.corpus, "model": a.model, "prompt": a.version, "n_dev_clips": n,
           "correct_plan_rate": round(sum(r["y_exec"] for r in res) / n, 4),
           "intent_correct_rate": round(sum(r["y_intent"] for r in res) / n, 4),
           **{f"{t.lower()}_rate": round(sum(r["type"] == t for r in res) / n, 4)
              for t in ("PLAN", "REFUSE", "CLARIFY", "INVALID")},
           "mean_latency_s_not_for_paper": round(statistics.mean(r["latency"] for r in res), 2),
           "prompt_chars": len(tb.system), "date": datetime.now().isoformat(timespec="seconds")}
    dest = ROOT / "results" / "tierb" / "prompt_dev.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    new = not dest.exists()
    with open(dest, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(row, flush=True)


def test_population(corpus, split="test"):
    """Router population of a split: clips that pass the speech gate and that Tier A parsed."""
    import pandas as pd
    df = pd.read_parquet(ROOT / "cache" / "features" / f"{corpus}.parquet")
    return df[(df.split == split) & (df.no_parse == 0) & (df.gate_pass == 1)].reset_index(drop=True)


def sample_path(corpus, split="test"):
    """test keeps its original file name; the calibration sample (E4 system tau) gets its own."""
    return ROOT / "data" / "manifests" / (f"tierb_sample_{corpus}.json" if split == "test"
                                           else f"tierb_sample_{corpus}_{split}.json")


def cmd_latency(a):
    """20 timed calls per model (+1 warm-up). A3: --split dev with the frozen prompt."""
    import pandas as pd
    from scripts.power_state import power_state
    if a.split == "dev":
        df = pd.read_parquet(ROOT / "cache" / "features" / f"{a.corpus}.parquet")
        te = df[(df.split == "dev") & (df.no_parse == 0) & (df.gate_pass == 1)].reset_index(drop=True)
    else:
        te = test_population(a.corpus)
    rng = random.Random(SEED)
    ids = rng.sample(list(te.id), 21)
    text = dict(zip(te.id, te.asr_text))
    rows = []
    for model in a.models:
        tb, _ = make_tierb(a.corpus, model)
        power_before = power_state()
        warm = tb.plan(text[ids[0]])        # loads the model; not counted
        secs, outs = [], []
        for cid in ids[1:]:
            r = tb.plan(text[cid])
            secs.append(r["latency_s"])
            outs.append(r)
        power_after = power_state()        # read right after the timed calls (CPU still hot)
        row = {"date": datetime.now().isoformat(timespec="seconds"), "corpus": a.corpus, "model": model,
               "split": a.split, "prompt_version": PROMPT_VERSION.get(a.corpus, "v1"),
               "n_calls": len(secs), "warmup_s": warm["latency_s"],
               "mean_s": round(statistics.mean(secs), 3), "p50_s": round(float(np.percentile(secs, 50)), 3),
               "p95_s": round(float(np.percentile(secs, 95)), 3), "max_s": round(max(secs), 3),
               "mean_prompt_tokens": round(statistics.mean(o.get("prompt_eval_count") or 0 for o in outs), 1),
               "mean_output_tokens": round(statistics.mean(o.get("eval_count") or 0 for o in outs), 1),
               "types": json.dumps({t: sum(o["type"] == t for o in outs) for t in
                                    ("PLAN", "REFUSE", "CLARIFY", "INVALID", "ERROR")}),
               "power_before": json.dumps(power_before), "power_after": json.dumps(power_after)}
        rows.append(row)
        print(row, flush=True)
    # v1 test timing (Phase 7) kept in latency_phase7.csv; A3 (frozen prompt, dev) in its own file
    name = "latency_phase7.csv" if a.split == "test" else f"latency_{a.split}_{PROMPT_VERSION.get(a.corpus, 'v1')}.csv"
    dest = ROOT / "results" / "tierb" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    new = not dest.exists()
    with open(dest, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def cmd_sample(a):
    from aria.router_p3 import RouterBundle
    te = test_population(a.corpus, a.split)
    b = RouterBundle(ROOT / "domains" / a.corpus / f"router_{a.router}.json")
    seqs = None
    if b.b.get("weights_file"):                     # R3 needs the word sequences
        z = np.load(ROOT / "cache" / "seq" / f"{a.corpus}.npz")
        X, off, ids = z["X"], z["offsets"], z["ids"]
        pos = {c: i for i, c in enumerate(ids)}
        seqs = [X[off[pos[c]]:off[pos[c] + 1]] for c in te.id]
    raw = b.raw(te[b.features].to_numpy(), seqs)
    dec = np.minimum((np.argsort(np.argsort(raw, kind="stable"), kind="stable") * 10) // len(raw), 9)
    rng = random.Random(SEED)
    per = a.n // 10
    chosen = []
    for d in range(10):
        pool = sorted(te.id[dec == d])
        chosen += rng.sample(pool, min(per, len(pool)))
    rng.shuffle(chosen)
    out = {"corpus": a.corpus, "split": a.split, "router": a.router, "seed": SEED, "n": len(chosen),
           "ids": chosen, "ablation_ids": chosen[:200]}
    path = sample_path(a.corpus, a.split)
    if path.exists():
        raise SystemExit(f"{path} exists: a sample is drawn once and never redrawn")
    path.write_text(json.dumps(out, indent=1))
    sel = te.set_index("id").loc[chosen]
    print(f"{len(chosen)} clips (10 deciles x {per}); Tier A y_exec in sample {sel.y_exec.mean():.4f} "
          f"vs population {te.y_exec.mean():.4f} -> {path}")


def cmd_run(a):
    sample = json.loads(sample_path(a.corpus, a.split).read_text())
    ids = sample["ids"] if a.condition == "main" else sample["ablation_ids"]
    te = test_population(a.corpus, a.split).set_index("id")
    if a.asr != "small.en":
        # E-B (journal, 20 Dec): the same frozen prompt-only Tier B on another recogniser's transcripts of the
        # same sample clips (completes recogniser x fallback); only the input text changes.
        txt = {}
        for l in open(ROOT / "cache" / f"asr_{a.asr}" / f"{a.corpus}.jsonl", encoding="utf-8"):
            d = json.loads(l)
            txt[d["id"]] = d["text"]
        missing = [i for i in ids if i not in txt]
        if missing:
            raise SystemExit(f"{len(missing)} sample clips have no {a.asr} transcript")
        te = te.copy()
        te["asr_text"] = [txt.get(i, "") for i in te.index]
    tag = a.model.replace(":", "-") + ("" if a.condition == "main" else f"_{a.condition}") + \
        ("" if a.asr == "small.en" else f"@{a.asr}")
    split_tag = "" if a.split == "test" else f"{a.split}_"      # test files keep their original names
    cache = ROOT / "cache" / "tierb" / f"{a.corpus}_{split_tag}{tag}.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if cache.exists():
        for l in open(cache, encoding="utf-8"):
            try:
                done.add(json.loads(l)["id"])
            except json.JSONDecodeError:
                pass
    todo = [i for i in ids if i not in done]
    tb, _ = make_tierb(a.corpus, a.model, a.condition)
    print(f"{len(todo)} of {len(ids)} to do -> {cache}", flush=True)
    t0 = time.time()
    with open(cache, "a", encoding="utf-8") as fh:
        for k, cid in enumerate(todo, 1):
            r = tb.plan(te.loc[cid, "asr_text"])
            if r["type"] == "ERROR":   # endpoint problem: stop, keep what we have (resume later)
                print(f"endpoint error at {cid}: {r['reason']}", flush=True)
                break
            fh.write(json.dumps({"id": cid, "model": a.model, "condition": a.condition, "asr": a.asr, **r},
                                ensure_ascii=False) + "\n")
            fh.flush()
            if k % 50 == 0:
                el = time.time() - t0
                print(f"  {k}/{len(todo)}  {el / k:.1f} s/call  eta {(len(todo) - k) * el / k / 60:.0f} min",
                      flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["latency", "sample", "run", "devtune"])
    ap.add_argument("corpus")
    ap.add_argument("--models", nargs="+", default=["qwen2.5:3b-instruct"])
    ap.add_argument("--model", default="qwen2.5:3b-instruct")
    ap.add_argument("--router", default="R2")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--condition", default="main", choices=["main", "noclarify", "unconstrained"])
    ap.add_argument("--version", default="v1")
    ap.add_argument("--split", default="test", choices=["test", "dev", "calib"])
    ap.add_argument("--asr", default="small.en", help="run: transcripts of this recogniser (E-B: large-v3)")
    a = ap.parse_args()
    if a.cmd == "devtune" and a.n == 600:
        a.n = 60
    {"latency": cmd_latency, "sample": cmd_sample, "run": cmd_run, "devtune": cmd_devtune}[a.cmd](a)
