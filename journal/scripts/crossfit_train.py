"""Cross-fitted (out-of-fold) Tier A outcomes and features for the TRAIN split.

    python scripts/crossfit_train.py slurp [--folds 5]

Why: Tier A's lexicon, gazetteer and required-slot table are induced from the
train split, so Tier A parses train sentences in-sample (SLURP router
population: y_exec 0.448 on train vs 0.331 calib / 0.371 test). A router
trained on those rows learns from optimistic outcomes. Here the train
utterances are split into K folds by utterance (SLURP: slurp_id; Timers: speaker,
so folds are speaker-disjoint like its test split); for each fold a Tier A is
rebuilt from the other K-1 folds with the SAME settings chosen on dev
(stat, k, min count, alpha0, slotness, required fraction, Timers grammar), and
the held-out fold's ASR transcripts are parsed with it. Calib/test/dev are
untouched (they keep the full-train Tier A).

Writes cache/features/<corpus>_trainoof.parquet and cache/seq/<corpus>_trainoof.npz
with the same columns as scripts/build_features.py.
"""
import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aria.asr_whisper import GATE_NO_SPEECH  # noqa: E402
from aria.features import ALL11, EXTRAS, clip_features  # noqa: E402
from aria.tier_a import (TierA, build_gazetteer, build_schema, mine_triggers,  # noqa: E402
                         outcome, prepare, timers_defaults, timers_vocab)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    corpus = a.corpus
    t0 = time.time()
    dom = ROOT / "domains" / corpus
    lex_full = json.loads((dom / "lexicon.json").read_text(encoding="utf-8"))
    sch_full = json.loads((dom / "schema.json").read_text(encoding="utf-8"))
    stat, k = lex_full.get("stat", "z"), lex_full["k"]
    min_count, alpha0, slotness = lex_full["min_count"], lex_full["alpha0"], lex_full["slotness"]
    req_frac = sch_full["required_frac"]

    rows = [json.loads(l) for l in open(ROOT / "data" / "manifests" / f"{corpus}.jsonl", encoding="utf-8")]
    train = [r for r in rows if r["split"] == "train"]
    gkey = "slurp_id" if corpus == "slurp" else "speaker_id"
    groups = sorted({str(r[gkey]) for r in train})
    rng = random.Random(a.seed)
    rng.shuffle(groups)
    fold_of = {g: i % a.folds for i, g in enumerate(groups)}

    asr = {}
    for l in open(ROOT / "cache" / "asr" / f"{corpus}.jsonl", encoding="utf-8"):
        try:
            d = json.loads(l)
            asr[d["id"]] = d
        except json.JSONDecodeError:
            pass

    out_rows, seqs = [], []
    for f in range(a.folds):
        fit_rows = [r for r in train if fold_of[str(r[gkey])] != f]
        # one row per utterance for induction, as in tier_a_build.py
        seen, fit_utt = set(), []
        for r in fit_rows:
            key = r.get("slurp_id", r["id"])
            if key not in seen:
                seen.add(key)
                fit_utt.append(r)
        prep, _ = prepare(fit_utt)
        lex = mine_triggers(prep, k, min_count, alpha0, stat)
        gaz = build_gazetteer(prep, slotness)
        schema = build_schema(prep, req_frac)
        extra = {}
        if corpus == "timers":
            extra = {"filler": "timers",
                     "timers": {"vocab": timers_vocab(prep), "defaults": timers_defaults(prep)}}
        tier = TierA(lex, gaz, schema, **extra)
        held = [r for r in train if fold_of[str(r[gkey])] == f and r["id"] in asr]
        for m in held:
            a_ = asr[m["id"]]
            p = tier.parse(a_["text"])
            o = outcome(p, m["gold_intent"], m.get("gold_entities") or [])
            feats, X, info = clip_features(a_, p)
            out_rows.append({
                "id": m["id"], "corpus": corpus, "split": "train", "speaker_id": m.get("speaker_id"),
                "device": m.get("device"), "scenario": m.get("scenario"),
                "gold_intent": m["gold_intent"], "pred_intent": p.intent, **o,
                "gate_pass": int(bool(a_["text"].strip()) and a_["p_ns"] < GATE_NO_SPEECH),
                **{c: feats[c] for c in ALL11}, **{c: feats[c] for c in EXTRAS}, **info,
                "asr_text": a_["text"], "pred_slots": json.dumps(p.slots),
                "lexicon_version": f"{lex_full['version']}-oof{f}", "fold": f,
            })
            seqs.append(X)
        print(f"fold {f}: induced from {len(fit_utt)} utterances, parsed {len(held)} clips "
              f"({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(out_rows)
    df.to_parquet(ROOT / "cache" / "features" / f"{corpus}_trainoof.parquet", index=False)
    off = np.zeros(len(seqs) + 1, np.int64)
    off[1:] = np.cumsum([len(x) for x in seqs])
    np.savez_compressed(ROOT / "cache" / "seq" / f"{corpus}_trainoof.npz", ids=df["id"].to_numpy(dtype=str),
                        X=np.concatenate(seqs), offsets=off)
    pop = df[(df.no_parse == 0) & (df.gate_pass == 1)]
    print(f"{corpus} train OOF: {len(df)} clips; y_exec {df.y_exec.mean():.4f} (population "
          f"{pop.y_exec.mean():.4f}, n={len(pop)}), y_intent {df.y_intent.mean():.4f}, "
          f"no_parse {df.no_parse.mean():.4f}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
