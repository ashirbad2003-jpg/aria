"""E-C: WER of Whisper large-v3 (Kaggle, float16) vs small.en (Paper 3, int8 CPU) on Timers, STOP and Svarah,
paired on the same clips. Same method as scripts/wer_compare.py (SLURP):

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/ec_wer_paired.py

- aria.normalise.normalise on reference and hypothesis, jiwer, corpus WER = total edits / total reference words;
  clips with an empty normalised reference skipped and counted.
- small.en: D:/voice rag/aria_p3/cache/asr/<corpus>.jsonl (frozen, read only).
  large-v3: cache_kaggle/journal_out/asr_large-v3/<corpus>.jsonl.
- Bootstrap: 1,000 resamples, seed 42, of speakers where the manifest has speaker ids (Timers), otherwise of clips
  (STOP and Svarah have no speaker id in the manifests); the cluster unit is written in each row.
Writes results/EC/wer_paired.csv.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from aria.normalise import normalise  # noqa: E402
from wer_compare import boots_for, edits, texts  # noqa: E402

P3_ASR = Path("D:/voice rag/aria_p3/cache/asr")
LV_ASR = ROOT / "cache_kaggle" / "journal_out" / "asr_large-v3"
OUT = ROOT / "results" / "EC" / "wer_paired.csv"


def main():
    rows = []
    for corpus in ("timers", "stop", "svarah"):
        small, large = texts(P3_ASR / f"{corpus}.jsonl"), texts(LV_ASR / f"{corpus}.jsonl")
        man = {}
        for line in open(ROOT / "data" / "manifests" / f"{corpus}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["id"] in small or r["id"] in large:
                man[r["id"]] = r
        paired = sorted(set(small) & set(large) & set(man))
        groups = defaultdict(list)
        for cid in paired:
            for split in (man[cid]["split"], "all"):
                groups[split].append(cid)
        print(f"{corpus}: small.en {len(small)} clips, large-v3 {len(large)}, paired {len(paired)}")
        for split, ids in sorted(groups.items()):
            keep = [i for i in ids if normalise(man[i]["gold_text"])]
            skipped = len(ids) - len(keep)
            refs = [normalise(man[i]["gold_text"]) for i in keep]
            spk = [man[i].get("speaker_id") for i in keep]
            unit = "speaker" if all(spk) else "clip"
            boots = boots_for(np.array([str(s) for s in spk] if unit == "speaker" else keep))
            res = {}
            for model, hyp in (("small.en", small), ("large-v3", large)):
                e, n, o = edits(refs, [normalise(hyp[i]) for i in keep])
                b = np.array([e[ix].sum() / n[ix].sum() for ix in boots])
                res[model] = e
                rows.append({"corpus": corpus, "split": split, "model": model, "n_clips": len(keep),
                             "skipped_empty_ref": skipped, "ref_words": int(n.sum()), "wer": round(o.wer, 4),
                             "ci_lo": round(float(np.percentile(b, 2.5)), 4),
                             "ci_hi": round(float(np.percentile(b, 97.5)), 4),
                             "sub_rate": round(o.substitutions / n.sum(), 4), "del_rate": round(o.deletions / n.sum(), 4),
                             "ins_rate": round(o.insertions / n.sum(), 4),
                             "empty_hyp_clips": sum(1 for i in keep if not normalise(hyp[i])),
                             "bootstrap_unit": unit})
            el, es = res["large-v3"], res["small.en"]
            n = np.array([len(r.split()) for r in refs], float)
            d = np.array([(el[ix].sum() - es[ix].sum()) / n[ix].sum() for ix in boots])
            p = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
            rows.append({"corpus": corpus, "split": split, "model": "large-v3 minus small.en", "n_clips": len(keep),
                         "skipped_empty_ref": skipped, "ref_words": int(n.sum()),
                         "wer": round(float((el.sum() - es.sum()) / n.sum()), 4),
                         "ci_lo": round(float(np.percentile(d, 2.5)), 4), "ci_hi": round(float(np.percentile(d, 97.5)), 4),
                         "p_value": round(p, 4), "bootstrap_unit": unit})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: r.get(k) for k in ("corpus", "split", "model", "n_clips", "wer", "ci_lo", "ci_hi", "p_value",
                                     "bootstrap_unit") if k in r})


if __name__ == "__main__":
    main()
