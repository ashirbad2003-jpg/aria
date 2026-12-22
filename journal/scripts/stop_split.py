"""STOP router split (approved by Ashirbad, 2026-09-26): STOP has only test audio,
so the 5,003 transcribed STOP test clips are split BY UTTERANCE (utt_key: both
recordings of an utterance stay together), seed 42, into
    train 60% (router fit) / calib 20% (isotonic, tau) / test 20% (evaluation).
Tier A for STOP is induced from STOP's official train TEXT, so none of these clips
was seen by Tier A. The Phase 4 checkpoint uses the non-evaluation 80%.

    python scripts/stop_split.py
Writes data/manifests/stop_router_split.json {id: train|calib|test}.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
FRACTIONS = (("train", 0.6), ("calib", 0.2), ("test", 0.2))


def main():
    plan = json.loads((ROOT / "data" / "manifests" / "asr_plan.json").read_text())
    ids = set(next(s for s in plan if s["corpus"] == "stop")["ids"])
    groups = defaultdict(list)
    for l in open(ROOT / "data" / "manifests" / "stop.jsonl", encoding="utf-8"):
        if '"split": "test"' not in l:
            continue
        r = json.loads(l)
        if r["id"] in ids:
            groups[r["utt_key"]].append(r["id"])
    keys = sorted(groups)
    random.Random(SEED).shuffle(keys)
    total = sum(len(v) for v in groups.values())
    out, done, bounds = {}, 0, []
    acc = 0.0
    for name, f in FRACTIONS:
        acc += f
        bounds.append((name, acc * total))
    for k in keys:
        name = next(n for n, b in bounds if done < b)
        for cid in groups[k]:
            out[cid] = name
        done += len(groups[k])
    path = ROOT / "data" / "manifests" / "stop_router_split.json"
    path.write_text(json.dumps(out, indent=0))
    for name, _ in FRACTIONS:
        clips = [c for c, s in out.items() if s == name]
        utts = sum(1 for k in keys if out[groups[k][0]] == name)
        print(f"{name}: {len(clips)} clips, {utts} utterances")


if __name__ == "__main__":
    main()
