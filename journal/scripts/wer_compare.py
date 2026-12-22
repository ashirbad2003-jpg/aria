"""J3: WER of Whisper large-v3 (Kaggle, float16) vs small.en (Paper 3, int8 CPU) on SLURP, paired on the same clips.

    python scripts/wer_compare.py

Same normalisation and corpus-level WER as scripts/wer.py (aria.normalise.normalise on both sides, jiwer,
total edits / total reference words; clips with an empty normalised reference skipped and counted).
Paired set = clips transcribed by both models (the Paper 3 subset). large-v3 is also reported on all its clips.
Groups: split x device (headset / far_field / all).
Bootstrap: 1,000 resamples of utterances (slurp_id clusters), seed 42, for each model's WER and the paired difference.
Writes results/asr/wer_compare.csv.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import jiwer
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aria.normalise import normalise  # noqa: E402

SEED, N_BOOT = 42, 1000
OUT = ROOT / "results" / "asr" / "wer_compare.csv"


def texts(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        try:
            d = json.loads(line)
            out[d["id"]] = d["text"]
        except (json.JSONDecodeError, KeyError):
            pass
    return out


def edits(refs, hyps):
    """Per-utterance edit counts (S + D + I) and reference lengths, from one jiwer alignment."""
    o = jiwer.process_words(refs, hyps)
    e = []
    for chunks in o.alignments:
        n = 0
        for c in chunks:
            if c.type in ("substitute", "delete"):
                n += c.ref_end_idx - c.ref_start_idx
            elif c.type == "insert":
                n += c.hyp_end_idx - c.hyp_start_idx
        e.append(n)
    return np.array(e, float), np.array([len(r.split()) for r in refs], float), o


def boots_for(clusters):
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(SEED)
    return [np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))]) for _ in range(N_BOOT)]


def main():
    man = {r["id"]: r for r in map(json.loads, open(ROOT / "data" / "manifests" / "slurp.jsonl", encoding="utf-8"))}
    small = texts(ROOT / "cache" / "asr" / "slurp.jsonl")
    large = texts(ROOT / "cache" / "asr_large-v3" / "slurp.jsonl")
    paired_ids = sorted(set(small) & set(large) & set(man))
    groups = defaultdict(list)
    for cid in sorted(set(large) & set(man)):
        m = man[cid]
        for split in (m["split"], "all"):
            for dev in ([m["device"]] if m.get("device") else []) + ["all"]:
                groups[(split, dev)].append(cid)
    paired = set(paired_ids)
    rows = []
    for (split, dev), ids in sorted(groups.items()):
        ids_p = [i for i in ids if i in paired]
        for clip_set, use in (("paired", ids_p), ("all_large", ids)):
            keep = [i for i in use if normalise(man[i]["gold_text"])]
            skipped = len(use) - len(keep)
            if not keep:
                continue
            refs = [normalise(man[i]["gold_text"]) for i in keep]
            clusters = np.array([str(man[i]["slurp_id"]) for i in keep])
            boots = boots_for(clusters)
            res = {}
            for model, hyp in (("large-v3", large), ("small.en", small)):
                if clip_set == "all_large" and model == "small.en":
                    continue
                e, n, o = edits(refs, [normalise(hyp[i]) for i in keep])
                b = np.array([e[ix].sum() / n[ix].sum() for ix in boots])
                res[model] = (e, n)
                rows.append({"split": split, "device": dev, "clip_set": clip_set, "model": model, "n_clips": len(keep),
                             "skipped_empty_ref": skipped, "ref_words": int(n.sum()), "wer": round(o.wer, 4),
                             "ci_lo": round(float(np.percentile(b, 2.5)), 4),
                             "ci_hi": round(float(np.percentile(b, 97.5)), 4),
                             "sub_rate": round(o.substitutions / n.sum(), 4), "del_rate": round(o.deletions / n.sum(), 4),
                             "ins_rate": round(o.insertions / n.sum(), 4)})
            if clip_set == "paired":
                (el, n), (es, _) = res["large-v3"], res["small.en"]
                d = np.array([(el[ix].sum() - es[ix].sum()) / n[ix].sum() for ix in boots])
                p = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
                rows.append({"split": split, "device": dev, "clip_set": "paired", "model": "large-v3 minus small.en",
                             "n_clips": len(keep), "skipped_empty_ref": skipped, "ref_words": int(n.sum()),
                             "wer": round(float((el.sum() - es.sum()) / n.sum()), 4),
                             "ci_lo": round(float(np.percentile(d, 2.5)), 4), "ci_hi": round(float(np.percentile(d, 97.5)), 4),
                             "p_value": round(p, 4)})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"paired clips: {len(paired_ids)} | large-v3 clips: {len(large)} | small.en clips: {len(small)}")
    for r in rows:
        if r["device"] == "all" or r["split"] in ("test", "all"):
            print({k: r[k] for k in ("split", "device", "clip_set", "model", "n_clips", "wer", "ci_lo", "ci_hi")
                   if k in r}, r.get("p_value", ""))


if __name__ == "__main__":
    main()
