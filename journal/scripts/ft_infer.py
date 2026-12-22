"""J1 + J2: run the fine-tuned Tier B on the Paper 3 evaluation sets, resumable, same cache format as Paper 3.

    python scripts/ft_infer.py --base "D:/voice rag/models/Qwen2.5-7B-Instruct" --adapter models_ft/qwen2.5-7b-ft/adapter \
        --tag qwen2.5-7b-ft [--sets dev hr calib test] [--asr small.en|large-v3] [--batch 16]

Sets (inputs = recogniser transcripts, exactly what Tier B sees):
  dev    data/ft/slurp_dev.jsonl (gold texts + small.en dev transcripts): tuning check only
  hr     the 17 held-out HR commands (J2): does REFUSE generalise?
  calib  the 600-clip calibration sample of Paper 3 (E4b system tau)
  test   the 600-clip test sample of Paper 3 (E4), scored only after everything is fixed
--asr picks the transcripts for calib/test: small.en (Paper 3 cache, a paired comparison with Paper 3's Tier B) or
large-v3 (cache/asr_large-v3, J3). Greedy decoding; the answer is parsed and checked with Paper 3's validator
(_validate_plan against the D1 plan schema); anything that fails is INVALID, as in Paper 3.
Output: cache/tierb/slurp[_calib]_<tag>[@<asr>].jsonl (test/calib: the files scripts/e4_replay.py reads),
cache/tierb_ft/<tag>_{dev,hr}.jsonl. latency_s = batch time / batch size (GPU batching): NOT the paper's latency.
--device-map auto spreads the model over all visible GPUs (Kaggle 2 x T4: a 7B in fp16 does not fit one T4).
--out-root writes the caches under another folder (e.g. cache_kaggle) so they never mix with the A40 run.
Each record also stores the GPU name and dtype ("hw", "dtype").
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if Path(p).exists() else []


def inputs(set_name, asr):
    """[(id, text, gold or None)]"""
    if set_name == "dev":
        return [(r["id"], r["messages"][1]["content"], json.loads(r["messages"][2]["content"]))
                for r in load_jsonl(ROOT / "data" / "ft" / "slurp_dev.jsonl")]
    if set_name == "hr":
        return [(r["id"], r["messages"][1]["content"], {"type": "REFUSE"})
                for r in load_jsonl(ROOT / "data" / "ft" / "hr_refuse_heldout.jsonl")]
    cache = ROOT / "cache" / ("asr" if asr == "small.en" else f"asr_{asr}") / "slurp.jsonl"
    if set_name in ("test_all", "calib_all"):
        # E-A (journal, 20 Dec): every clip of the split that passes the speech gate (text non-empty, p_ns < 0.8),
        # i.e. every clip that can reach Tier B; gate-failing clips are asked again and never reach Tier B.
        split = set_name.split("_")[0]
        man = [json.loads(l) for l in open(ROOT / "data" / "manifests" / "slurp.jsonl", encoding="utf-8")]
        ids = [r["id"] for r in man if r["split"] == split]
        recs = {d["id"]: d for d in load_jsonl(cache)}
        missing = [i for i in ids if i not in recs]
        if missing:
            raise SystemExit(f"{set_name}: {len(missing)} of {len(ids)} clips have no {asr} transcript in {cache}")
        return [(i, recs[i]["text"], None) for i in ids if recs[i]["text"].strip() and recs[i]["p_ns"] < 0.8]
    sample = ROOT / "data" / "manifests" / ("tierb_sample_slurp.json" if set_name == "test" else "tierb_sample_slurp_calib.json")
    ids = json.loads(sample.read_text())["ids"]
    text = {d["id"]: d["text"] for d in load_jsonl(cache)}
    missing = [i for i in ids if i not in text]
    if missing:
        raise SystemExit(f"{set_name}: {len(missing)} of {len(ids)} clips have no {asr} transcript in {cache}")
    return [(i, text[i], None) for i in ids]


def out_path(set_name, tag, asr, root=None):
    t = tag + ("" if asr == "small.en" else f"@{asr}")
    base = Path(root) if root else ROOT / "cache"
    if set_name in ("dev", "hr"):
        return base / "tierb_ft" / f"{t}_{set_name}.jsonl"
    if set_name in ("test_all", "calib_all"):
        return base / "tierb" / f"slurp_{set_name}_{t}.jsonl"
    return base / "tierb" / f"slurp_{'calib_' if set_name == 'calib' else ''}{t}.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sets", nargs="+", default=["dev", "hr", "calib", "test"])
    ap.add_argument("--asr", default="small.en")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N items per set")
    ap.add_argument("--four-bit", action="store_true", help="GPU: load the base in 4-bit (if memory is short)")
    ap.add_argument("--device-map", default="0", help="0 = all on GPU 0 (as on the A40); auto = spread over all GPUs")
    ap.add_argument("--out-root", default="", help="write caches under this folder instead of cache/")
    ap.add_argument("--sort-length", action="store_true",
                    help="E-A: batch items of similar length together (less padding, faster); batch composition "
                         "then differs from the 1,200-clip run, which the laptop compares as a reproducibility check")
    a = ap.parse_args()
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from aria.tier_b_local import _extract_json, _validate_plan, build_plan_schema
    # D1 plan schema, exactly what make_tierb("slurp", "ft", "main") returns as its second value (prompt v3:
    # per-intent branches, CLARIFY allowed), built directly so no TRAIN manifest rows are needed (E-A kit, 20 Dec)
    ps = build_plan_schema(ROOT / "domains" / "slurp", allow_clarify=True, per_intent=True)
    system = json.loads((ROOT / "data" / "ft" / "ft_meta.json").read_text(encoding="utf-8"))["system_prompt"]
    cuda = torch.cuda.is_available()
    # bf16 only on compute capability >= 8 (A40 = 8.6, as in the 1 Dec run); T4 = 7.5 -> fp16 (its bf16 is emulated)
    bf16 = cuda and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    dtype = (torch.bfloat16 if bf16 else torch.float16) if cuda else torch.float32
    import transformers
    kw = {"dtype": dtype} if int(transformers.__version__.split(".")[0]) >= 5 else {"torch_dtype": dtype}
    if cuda:
        kw["device_map"] = "auto" if a.device_map == "auto" else {"": int(a.device_map)}
        if a.four_bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=dtype)
    tok = AutoTokenizer.from_pretrained(a.adapter)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(a.base, **kw), a.adapter).eval()
    dev = next(model.parameters()).device
    hw = torch.cuda.get_device_name(0) + (f" x{torch.cuda.device_count()}" if a.device_map == "auto" else "") if cuda else "cpu"
    print(f"model on {hw}, dtype {dtype}, device_map {kw.get('device_map')}", flush=True)
    for set_name in a.sets:
        items = inputs(set_name, a.asr)[: a.limit or None]
        out = out_path(set_name, a.tag, a.asr, a.out_root)
        out.parent.mkdir(parents=True, exist_ok=True)
        done = {d["id"] for d in load_jsonl(out)}
        todo = [x for x in items if x[0] not in done]
        if a.sort_length:
            todo.sort(key=lambda x: (len(x[1]), x[0]))
        print(f"{set_name}: {len(todo)} of {len(items)} to do -> {out}", flush=True)
        with open(out, "a", encoding="utf-8") as fh:
            for k in range(0, len(todo), a.batch):
                chunk = todo[k:k + a.batch]
                prompts = [tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": t}],
                                                   add_generation_prompt=True, tokenize=False) for _, t, _ in chunk]
                enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
                t0 = time.perf_counter()
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
                secs = time.perf_counter() - t0
                for (cid, text, gold), g in zip(chunk, gen[:, enc["input_ids"].shape[1]:]):
                    raw = tok.decode(g, skip_special_tokens=True).strip()
                    obj = _extract_json(raw)
                    ans, why = _validate_plan(obj, ps) if obj is not None else (None, "no JSON in response")
                    rec = {"id": cid, "model": a.tag, "condition": "main", "asr": a.asr,
                           **(ans if ans is not None else {"type": "INVALID"}), "reason": why, "raw": raw,
                           "latency_s": round(secs / len(chunk), 4), "hw": hw, "dtype": str(dtype).replace("torch.", "")}
                    if gold is not None:
                        rec["gold"] = gold
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                print(f"  {min(k + a.batch, len(todo))}/{len(todo)}  {secs / len(chunk):.2f} s/item", flush=True)
        if set_name in ("dev", "hr"):
            from tierb import plan_outcome
            rows = load_jsonl(out)
            if set_name == "hr":
                print(f"  hr held-out: REFUSE {sum(r['type'] == 'REFUSE' for r in rows)}/{len(rows)}", flush=True)
            else:
                ok = [plan_outcome(r, r["gold"].get("intent"), list((r["gold"].get("slots") or {}).items()))["y_exec"]
                      for r in rows]
                print(f"  dev exact plan {sum(ok)}/{len(ok)} = {sum(ok) / max(len(ok), 1):.4f}", flush=True)


if __name__ == "__main__":
    main()
