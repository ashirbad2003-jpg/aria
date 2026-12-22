"""Journal configuration: laptop CPU latency per stage, Paper 3's protocol (scripts/latency.py) with the journal models.

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/j_latency.py asr --n 20      # estimate first
    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/j_latency.py asr             # 500 clips (resumes)
    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/j_latency.py route           # parse + features + R2/R3
    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/j_latency.py tierb --n 600   # fine-tuned 7B via Ollama
    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/j_latency.py summary         # -> results/latency_journal.csv

Clips: the same 500 SLURP test clips as Paper 3's latency run (random.Random(42).sample of the test manifest rows).
asr    faster-whisper large-v3 (D:/voice rag/models/faster-whisper-large-v3), int8, beam 5, word timestamps, ONE worker
       x 4 threads (Paper 3's setting); warm-up clip not counted. Transcript compared with the Kaggle GPU cache
       (cache/asr_large-v3). One line per clip in cache/latency_journal/asr.jsonl (resumable).
route  Tier A parse + 11 features + X (spaCy cache cleared) and R2 / R3 scoring with runs/lv3_full's lexicon and routers,
       on the transcripts of the asr step.
tierb  the fine-tuned 7B as a Q4_K_M GGUF in Ollama (model tag aria-ft-7b, made from Kaggle's merge), one call at a time,
       temperature 0, num_predict 96, raw prompt = the Qwen chat template rendered exactly as in ft_infer.py
       (checked against chat_template_check.json from Kaggle). Inputs: the 600 test-sample large-v3 transcripts (the E4
       clips). Answers are parsed with Paper 3's _extract_json/_validate_plan, so they can be compared with the T4 fp16
       answers (cache_kaggle/tierb/slurp_qwen2.5-7b-ft@large-v3.jsonl). One line per clip in cache/latency_journal/tierb.jsonl.
The machine state (AC, power mode, CPU performance %) is recorded before and after each step.
"""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from power_state import power_state  # noqa: E402

LV3 = ROOT / "runs" / "lv3_full"
CACHE = ROOT / "cache" / "latency_journal"
WHISPER = Path("D:/voice rag/models/faster-whisper-large-v3")
OLLAMA_TAG = "aria-ft-7b"
N, SEED = 500, 42


def stats(xs):
    xs = np.asarray(xs, float)
    return {"n": len(xs), "mean": round(float(xs.mean()), 4), "p50": round(float(np.percentile(xs, 50)), 4),
            "p95": round(float(np.percentile(xs, 95)), 4)}


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if Path(p).exists() else []


def clips():
    rows = [json.loads(l) for l in open(ROOT / "data" / "manifests" / "slurp.jsonl", encoding="utf-8")
            if '"split": "test"' in l]
    return random.Random(SEED).sample(rows, N)


def append(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def cmd_asr(a):
    from aria.asr_whisper import WhisperASR
    out = CACHE / "asr.jsonl"
    done = {d["id"] for d in load_jsonl(out)}
    todo = [r for r in clips()[: a.n or N] if r["id"] not in done]
    print(f"asr: {len(todo)} to do ({len(done)} cached)", flush=True)
    if not todo:
        return
    before = power_state()
    t0 = time.perf_counter()
    asr = WhisperASR(str(WHISPER), device="cpu", compute_type="int8", cpu_threads=4)
    load_s = time.perf_counter() - t0
    asr.transcribe(todo[0]["audio_path"], beam_size=5)          # warm-up, not counted
    for k, r in enumerate(todo, 1):
        t0 = time.perf_counter()
        t = asr.transcribe(r["audio_path"], beam_size=5)
        secs = time.perf_counter() - t0
        append(out, {"id": r["id"], "secs": round(secs, 4), "load_s": round(load_s, 2), **t.as_record(),
                     "power_before": before})
        if k % 10 == 0 or k == len(todo):
            print(f"  {k}/{len(todo)}  last {secs:.2f} s", flush=True)
    print("power after", power_state())


def cmd_route(a):
    from aria import tier_a
    from aria.features import clip_features
    from aria.router_p3 import RouterBundle
    recs = load_jsonl(CACHE / "asr.jsonl")
    tier = tier_a.TierA.load(LV3 / "domains" / "slurp")
    tier_a._analyse.cache_clear()
    tier.parse("warm up the parser")
    tier_a._analyse.cache_clear()
    t_pf, feats, seqs = [], [], []
    for r in recs:
        t0 = time.perf_counter()
        p = tier.parse(r["text"])
        f, X, _ = clip_features(r, p)
        t_pf.append((time.perf_counter() - t0) * 1000)
        feats.append((f, p))
        seqs.append(X)
    rows = [{"stage": "parse_features", "unit": "ms/clip", **stats(t_pf),
             "config": "Tier A (runs/lv3_full lexicon, spaCy cache cleared) + 11 features + X"}]
    risk = json.loads((LV3 / "domains" / "slurp" / "risk.json").read_text())["classes"]
    for name in ("R2", "R3"):
        b = RouterBundle(LV3 / "domains" / "slurp" / f"router_{name}.json")
        tau = b.tau()
        b.raw(np.array([[feats[0][0][k] for k in b.features]]), [seqs[0]] if name == "R3" else None)
        ts = []
        for (f, p), X in zip(feats, seqs):
            t0 = time.perf_counter()
            raw = b.raw(np.array([[f[k] for k in b.features]]), [X] if name == "R3" else None)
            s = b.calibrated(raw)[0]
            _ = (not p.no_parse) and s >= tau[risk.get(p.intent, "write")]
            ts.append((time.perf_counter() - t0) * 1000)
        rows.append({"stage": f"route_{name}", "unit": "ms/clip", **stats(ts),
                     "config": f"runs/lv3_full router_{name}.json, isotonic + risk tau"})
    (CACHE / "route.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r)


def chat_prompt(system, text):
    """Qwen2.5 chat template with a system message, no tools, generation prompt added (as apply_chat_template)."""
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n"
            f"<|im_start|>assistant\n")


def cmd_tierb(a):
    import requests
    from aria.tier_b_local import _extract_json, _validate_plan
    from tierb import make_tierb
    system = json.loads((ROOT / "data" / "ft" / "ft_meta.json").read_text(encoding="utf-8"))["system_prompt"]
    chk = json.loads(Path(a.template_check).read_text(encoding="utf-8"))
    for s in chk["rendered"]:
        assert chat_prompt(system, s["text"]) == s["prompt"], f"chat template mismatch for {s['text']!r}"
    print(f"chat template: {len(chk['rendered'])}/{len(chk['rendered'])} renderings identical to Kaggle's tokenizer")
    _, ps = make_tierb("slurp", "ft", "main")
    ids = json.loads((ROOT / "data" / "manifests" / "tierb_sample_slurp.json").read_text())["ids"][: a.n]
    text = {d["id"]: d["text"] for d in load_jsonl(ROOT / "cache" / "asr_large-v3" / "slurp.jsonl")}
    out = CACHE / "tierb.jsonl"
    done = {d["id"] for d in load_jsonl(out)}
    todo = [i for i in ids if i not in done]
    print(f"tierb: {len(todo)} to do ({len(done)} cached)", flush=True)
    if not todo:
        return
    url = "http://127.0.0.1:11434/api/generate"
    opts = {"temperature": 0, "num_predict": 96, "seed": SEED}
    before = power_state()
    t0 = time.perf_counter()
    w = requests.post(url, json={"model": OLLAMA_TAG, "prompt": chat_prompt(system, "warm up"), "raw": True,
                                 "stream": False, "options": opts, "keep_alive": "30m"}, timeout=600).json()
    warm = time.perf_counter() - t0
    print(f"warm-up {warm:.1f} s", flush=True)
    for k, cid in enumerate(todo, 1):
        t0 = time.perf_counter()
        r = requests.post(url, json={"model": OLLAMA_TAG, "prompt": chat_prompt(system, text[cid]), "raw": True,
                                     "stream": False, "options": opts, "keep_alive": "30m"}, timeout=600).json()
        secs = time.perf_counter() - t0
        raw = r.get("response", "").strip()
        obj = _extract_json(raw)
        ans, why = _validate_plan(obj, ps) if obj is not None else (None, "no JSON in response")
        append(out, {"id": cid, "model": OLLAMA_TAG, "asr": "large-v3", **(ans if ans is not None else {"type": "INVALID"}),
                     "reason": why, "raw": raw, "latency_s": round(secs, 4),
                     "prompt_tokens": r.get("prompt_eval_count"), "output_tokens": r.get("eval_count"),
                     "warmup_s": round(warm, 2), "power_before": before})
        if k % 10 == 0 or k == len(todo):
            print(f"  {k}/{len(todo)}  last {secs:.2f} s", flush=True)
    print("power after", power_state())


def cmd_summary(a):
    rows = []
    asr = load_jsonl(CACHE / "asr.jsonl")
    if asr:
        ref = {d["id"]: d["text"] for d in load_jsonl(ROOT / "cache" / "asr_large-v3" / "slurp.jsonl")}
        same = sum(r["text"] == ref.get(r["id"]) for r in asr)
        rows.append({"stage": "asr", "unit": "s/clip", **stats([r["secs"] for r in asr]),
                     "config": "large-v3 int8 beam5 word_ts, 1 worker x 4 threads, laptop CPU",
                     "note": f"transcript identical to the Kaggle GPU large-v3 cache for {same}/{len(asr)} clips; "
                             f"model load {asr[0]['load_s']} s"})
    if (CACHE / "route.json").exists():
        for r in json.loads((CACHE / "route.json").read_text()):
            rows.append({**r, "note": ""})
    tb = load_jsonl(CACHE / "tierb.jsonl")
    if tb:
        t4 = {d["id"]: d for d in load_jsonl(ROOT / "cache_kaggle" / "tierb" / "slurp_qwen2.5-7b-ft@large-v3.jsonl")}
        key = lambda d: (d.get("type"), d.get("intent"), json.dumps(sorted((d.get("slots") or {}).items())))  # noqa: E731
        same = sum(key(r) == key(t4[r["id"]]) for r in tb if r["id"] in t4)
        rows.append({"stage": "tier_b_ft7b_q4km", "unit": "s/call", **stats([r["latency_s"] for r in tb]),
                     "config": "fine-tuned 7B, Q4_K_M GGUF in Ollama, raw chat prompt, temp 0, num_predict 96, laptop CPU",
                     "note": f"same answer as the T4 fp16 run on {same}/{len(tb)} clips; mean prompt tokens "
                             f"{np.mean([r['prompt_tokens'] or 0 for r in tb]):.1f}, mean output tokens "
                             f"{np.mean([r['output_tokens'] or 0 for r in tb]):.1f}; warm-up {tb[0]['warmup_s']} s"})
    dest = ROOT / "results" / "latency_journal.csv"
    with open(dest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["stage", "unit", "n", "mean", "p50", "p95", "config", "note"])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print("wrote", dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["asr", "route", "tierb", "summary"])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--template-check", default=str(ROOT / "models_ft" / "gguf" / "chat_template_check.json"))
    a = ap.parse_args()
    if a.cmd == "tierb" and not a.n:
        a.n = 600
    {"asr": cmd_asr, "route": cmd_route, "tierb": cmd_tierb, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
