"""Phase 5: labels and routing features for every clip with an ASR result.

    python scripts/build_features.py slurp [timers stop ...]

Per clip: Tier A parses the ASR transcript (D1 from domains/<corpus>/), the
parse is scored against gold (y_exec, y_intent, no_parse), and the 11 routing
features, 2 extras and the per-word sequence X (n x 6) are computed.

Writes
  cache/features/<corpus>.parquet   one row per clip
  cache/seq/<corpus>.npz            ids, X (all words stacked), offsets (row i = X[off[i]:off[i+1]])
  results/checks/feature_summary.csv    mean/std/min/max per feature per corpus x split
  results/checks/alignment.csv          alignment failure rates per corpus x split
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aria.asr_whisper import GATE_NO_SPEECH  # noqa: E402
from aria.features import ALL11, EXTRAS, clip_features  # noqa: E402
from aria.tier_a import TierA, outcome  # noqa: E402


def build(corpus):
    t0 = time.time()
    dom = ROOT / "domains" / corpus
    tier = TierA.load(dom)
    lex_version = json.loads((dom / "lexicon.json").read_text(encoding="utf-8"))["version"]
    man = {r["id"]: r for r in map(json.loads, open(ROOT / "data" / "manifests" / f"{corpus}.jsonl",
                                                      encoding="utf-8"))}
    recs = []
    for l in open(ROOT / "cache" / "asr" / f"{corpus}.jsonl", encoding="utf-8"):
        try:
            recs.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    # STOP: router split of its transcribed test clips (scripts/stop_split.py)
    split_map = {}
    sp = ROOT / "data" / "manifests" / f"{corpus}_router_split.json"
    if sp.exists():
        split_map = json.loads(sp.read_text())
    rows, seqs = [], []
    for a in recs:
        m = man.get(a["id"])
        if m is None:
            continue
        if split_map:
            m = {**m, "split": split_map.get(a["id"], m["split"])}
        p = tier.parse(a["text"])
        o = outcome(p, m["gold_intent"], m.get("gold_entities") or [])
        f, X, info = clip_features(a, p)
        rows.append({
            "id": a["id"], "corpus": corpus, "split": m["split"], "speaker_id": m.get("speaker_id"),
            "device": m.get("device"), "scenario": m.get("scenario"),
            "gold_intent": m["gold_intent"], "pred_intent": p.intent,
            **o, "gate_pass": int(bool(a["text"].strip()) and a["p_ns"] < GATE_NO_SPEECH),
            **{k: f[k] for k in ALL11}, **{k: f[k] for k in EXTRAS},
            **info, "asr_text": a["text"], "pred_slots": json.dumps(p.slots),
            "lexicon_version": lex_version,
        })
        seqs.append(X)
    df = pd.DataFrame(rows)
    (ROOT / "cache" / "features").mkdir(parents=True, exist_ok=True)
    (ROOT / "cache" / "seq").mkdir(parents=True, exist_ok=True)
    df.to_parquet(ROOT / "cache" / "features" / f"{corpus}.parquet", index=False)
    offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(x) for x in seqs])
    Xall = np.concatenate(seqs) if seqs else np.zeros((0, 6), np.float32)
    np.savez_compressed(ROOT / "cache" / "seq" / f"{corpus}.npz", ids=df["id"].to_numpy(dtype=str),
                        X=Xall, offsets=offsets)
    print(f"{corpus}: {len(df)} clips, {len(Xall)} words, {time.time() - t0:.0f}s", flush=True)
    return df


def summaries(dfs):
    feats = ALL11 + EXTRAS + ["y_exec", "y_intent", "no_parse", "gate_pass"]
    summ, align = [], []
    for corpus, df in dfs.items():
        for split, g in list(df.groupby("split")) + [("ALL", df)]:
            for k in feats:
                v = g[k].astype(float)
                summ.append({"corpus": corpus, "split": split, "feature": k, "n": len(v),
                             "mean": round(v.mean(), 4), "std": round(v.std(), 4),
                             "min": round(v.min(), 4), "max": round(v.max(), 4)})
            align.append({"corpus": corpus, "split": split, "clips": len(g),
                          "clips_with_failed_alignment": int(g["align_failed"].sum()),
                          "clip_failure_rate": round(g["align_failed"].mean(), 4),
                          "tokens": int(g["n_tokens"].sum()),
                          "failed_tokens": int(g["align_failed_tokens"].sum()),
                          "approx_tokens": int(g["align_approx_tokens"].sum()),
                          "approx_token_rate": round(g["align_approx_tokens"].sum()
                                                     / max(g["n_tokens"].sum(), 1), 5),
                          "token_failure_rate": round(g["align_failed_tokens"].sum()
                                                      / max(g["n_tokens"].sum(), 1), 5)})
    return summ, align


def _merge_csv(path, new_rows, corpora):
    old = []
    if path.exists():
        with open(path, newline="") as fh:
            old = [r for r in csv.DictReader(fh) if r["corpus"] not in corpora]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(new_rows[0]))
        w.writeheader()
        w.writerows(old + new_rows)


def main():
    corpora = sys.argv[1:] or ["slurp"]
    dfs = {c: build(c) for c in corpora}
    summ, align = summaries(dfs)
    _merge_csv(ROOT / "results" / "checks" / "feature_summary.csv", summ, corpora)
    _merge_csv(ROOT / "results" / "checks" / "alignment.csv", align, corpora)
    for r in align:
        print(r)


if __name__ == "__main__":
    main()
