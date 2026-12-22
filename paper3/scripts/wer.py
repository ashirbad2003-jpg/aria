"""Phase 3.4: WER per corpus x split (and x device where recorded).

    python scripts/wer.py

Reads cache/asr/<corpus>.jsonl and the manifests. Reference and hypothesis are
both passed through aria.normalise.normalise before jiwer. Corpus-level WER =
total edits / total reference words. Clips with an empty normalised reference
are skipped and counted. Writes results/asr/wer.csv.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import jiwer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aria.normalise import normalise  # noqa: E402

OUT = ROOT / "results" / "asr" / "wer.csv"


def main():
    rows_out = []
    for cache in sorted((ROOT / "cache" / "asr").glob("*.jsonl")):
        corpus = cache.stem
        if corpus.startswith("_") or corpus.endswith("_errors"):
            continue
        man = {r["id"]: r for r in map(json.loads, open(ROOT / "data" / "manifests" / f"{corpus}.jsonl",
                                                          encoding="utf-8"))}
        hyp = {}
        for l in open(cache, encoding="utf-8"):
            try:
                d = json.loads(l)
                hyp[d["id"]] = d["text"]
            except json.JSONDecodeError:
                pass
        groups = defaultdict(list)
        for cid, h in hyp.items():
            m = man.get(cid)
            if m is None:
                continue
            split = m["split"]            # our split: train / calib / dev / test
            groups[(split, "all")].append((m["gold_text"], h))
            groups[("all", "all")].append((m["gold_text"], h))
            if m.get("device"):
                groups[(split, m["device"])].append((m["gold_text"], h))
                groups[("all", m["device"])].append((m["gold_text"], h))
        for (split, device), pairs in sorted(groups.items()):
            refs, hyps, empty = [], [], 0
            for r, h in pairs:
                rn = normalise(r)
                if not rn:
                    empty += 1
                    continue
                refs.append(rn)
                hyps.append(normalise(h))
            o = jiwer.process_words(refs, hyps)
            n_ref = sum(len(r.split()) for r in refs)
            rows_out.append({
                "corpus": corpus, "split": split, "device": device, "n_clips": len(refs),
                "skipped_empty_ref": empty, "ref_words": n_ref, "wer": round(o.wer, 4),
                "sub_rate": round(o.substitutions / n_ref, 4),
                "del_rate": round(o.deletions / n_ref, 4),
                "ins_rate": round(o.insertions / n_ref, 4),
                "empty_hyp_clips": sum(1 for h in hyps if not h),
                "sentence_error_rate": round(sum(1 for r, h in zip(refs, hyps) if r != h) / len(refs), 4),
            })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    for r in rows_out:
        print(r)


if __name__ == "__main__":
    main()
