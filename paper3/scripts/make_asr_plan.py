"""Phase 3 plan: which clips get ASR, in which order.

    python scripts/make_asr_plan.py

Writes data/manifests/asr_plan.json: an ordered list of stages, each
{stage, corpus, split, target_clips, ids}. SLURP samples are drawn by
*sentence* (slurp_id), stratified by scenario with proportional allocation,
and every recording of a sampled sentence is kept, so device mix and the
one-sentence-one-split rule are preserved. Seed 42.

Order (Ashirbad, 2026-09-25):
  1 SLURP dev ~2,000 clips   2 SLURP test all   3 SLURP train ~12,000
  4 SLURP calib ~4,000       5 Timers all       6 STOP test <= 5,000
  7 Svarah all
Stages 6-7 are filled in once their manifests exist (re-run this script;
existing stages keep their ids because sampling is seeded).
"""
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "data" / "manifests"
OUT = MAN / "asr_plan.json"
SEED = 42


def load(corpus):
    p = MAN / f"{corpus}.jsonl"
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else None


def sample_sentences(rows, target, key="slurp_id", stratum="scenario", seed=SEED):
    """Proportional-by-clips allocation over strata; within a stratum, take
    shuffled sentences until the stratum's clip quota is reached."""
    by_stratum = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_stratum[r[stratum]][r[key]].append(r["id"])
    total = len(rows)
    rng = random.Random(seed)
    ids = []
    for s in sorted(by_stratum):
        sents = by_stratum[s]
        n_clips = sum(len(v) for v in sents.values())
        quota = round(target * n_clips / total)
        order = sorted(sents)
        rng.shuffle(order)
        got = 0
        for sid in order:
            if got >= quota:
                break
            ids.extend(sents[sid])
            got += len(sents[sid])
    return ids


def main():
    slurp = load("slurp")
    by_split = defaultdict(list)
    for r in slurp:
        by_split[r["split"]].append(r)

    stages = [
        {"stage": 1, "corpus": "slurp", "split": "dev", "target_clips": 2000,
         "ids": sample_sentences(by_split["dev"], 2000)},
        {"stage": 2, "corpus": "slurp", "split": "test", "target_clips": len(by_split["test"]),
         "ids": [r["id"] for r in by_split["test"]]},
        {"stage": 3, "corpus": "slurp", "split": "train", "target_clips": 12000,
         "ids": sample_sentences(by_split["train"], 12000)},
        {"stage": 4, "corpus": "slurp", "split": "calib", "target_clips": 4000,
         "ids": sample_sentences(by_split["calib"], 4000)},
    ]
    timers = load("timers")
    stages.append({"stage": 5, "corpus": "timers", "split": "all", "target_clips": len(timers),
                   "ids": [r["id"] for r in timers]})

    stop = load("stop")
    if stop is not None:
        # by utterance (both recordings of a sampled utterance), stratified by domain
        test = [r for r in stop if r["split"] == "test" and r["audio_path"]]
        stages.append({"stage": 6, "corpus": "stop", "split": "test", "target_clips": 5000,
                       "ids": sample_sentences(test, 5000, key="utt_key", stratum="scenario")})
    else:
        stages.append({"stage": 6, "corpus": "stop", "split": "test", "target_clips": 5000, "ids": None})

    svarah = load("svarah")
    stages.append({"stage": 7, "corpus": "svarah", "split": "all",
                   "target_clips": len(svarah) if svarah else None,
                   "ids": [r["id"] for r in svarah] if svarah else None})

    tmp = OUT.with_suffix(".tmp")  # atomic: the ASR runner re-reads this file
    tmp.write_text(json.dumps(stages), encoding="utf-8")
    tmp.replace(OUT)
    for s in stages:
        n = len(s["ids"]) if s["ids"] is not None else "pending"
        extra = ""
        if s["corpus"] == "slurp" and s["ids"]:
            idset = set(s["ids"])
            rs = [r for r in slurp if r["id"] in idset]
            hs = sum(r["device"] == "headset" for r in rs)
            extra = (f" sentences={len({r['slurp_id'] for r in rs})} headset={hs} "
                     f"far={len(rs) - hs} scenarios={len({r['scenario'] for r in rs})} "
                     f"audio_h={sum(r['dur_s'] for r in rs) / 3600:.2f}")
        print(f"stage {s['stage']}: {s['corpus']}/{s['split']} clips={n}{extra}")


if __name__ == "__main__":
    main()
