"""E5b: accent. Svarah (Indian-accented English) vs SLURP headset (test).

    python scripts/e5_accent.py

Svarah has transcripts only (no intents), so this checks the recogniser side:
  * WER overall and by the speaker's primary language (jiwer, normalised text);
  * distributions of the global acoustic features avg_lp, min_lp, p_ns
    (summary + 20-bin histograms + two-sample KS statistic vs SLURP headset);
  * does confidence still flag recognition errors? Per clip, error = normalised
    hypothesis != normalised reference; AUC of each feature for predicting
    "no error" (higher confidence -> correct), in each corpus.
Writes results/E5/accent_features.csv, accent_hist.csv, accent_wer_by_language.csv,
accent_confidence_auc.csv.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jiwer  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from aria.normalise import normalise  # noqa: E402

FEATS = ["avg_lp", "min_lp", "p_ns"]
OUT = ROOT / "results" / "E5"


def load(corpus, keep):
    man = {r["id"]: r for r in map(json.loads, open(ROOT / "data" / "manifests" / f"{corpus}.jsonl",
                                                         encoding="utf-8")) if keep(r)}
    recs = []
    for l in open(ROOT / "cache" / "asr" / f"{corpus}.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d["id"] in man:
            m = man[d["id"]]
            ref, hyp = normalise(m["gold_text"]), normalise(d["text"])
            mt = m.get("meta") or {}
            recs.append({**{k: d[k] for k in FEATS}, "ref": ref, "hyp": hyp, "correct": int(ref == hyp),
                         "lang": mt.get("primary_language"),
                         "speaker_proxy": "|".join(str(mt.get(k)) for k in (
                             "gender", "age-group", "primary_language", "native_place_state",
                             "native_place_district", "highest_qualification", "job_category",
                             "occupation_domain"))})
    return recs


def write(name, rows):
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    groups = {"svarah": load("svarah", lambda r: True),
              "slurp_test_headset": load("slurp", lambda r: r["split"] == "test" and r["device"] == "headset"),
              "slurp_test_far_field": load("slurp", lambda r: r["split"] == "test" and r["device"] == "far_field")}
    feat_rows, hist_rows, auc_rows = [], [], []
    for g, recs in groups.items():
        refs = [r["ref"] for r in recs if r["ref"]]
        hyps = [r["hyp"] for r in recs if r["ref"]]
        wer = jiwer.process_words(refs, hyps).wer
        y = np.array([r["correct"] for r in recs])
        for f in FEATS:
            v = np.array([r[f] for r in recs], float)
            row = {"group": g, "feature": f, "n": len(v), "wer": round(wer, 4),
                   "mean": round(v.mean(), 4), "std": round(v.std(), 4),
                   "p05": round(np.percentile(v, 5), 4), "p50": round(np.percentile(v, 50), 4),
                   "p95": round(np.percentile(v, 95), 4)}
            if g != "slurp_test_headset":
                ref = np.array([r[f] for r in groups["slurp_test_headset"]], float)
                ks = ks_2samp(v, ref)
                row.update({"ks_vs_slurp_headset": round(ks.statistic, 4), "ks_p": float(ks.pvalue)})
            feat_rows.append(row)
            lo, hi = {"avg_lp": (-2.0, 0.0), "min_lp": (-9.3, 0.0), "p_ns": (0.0, 1.0)}[f]
            cnt, edges = np.histogram(np.clip(v, lo, hi), bins=20, range=(lo, hi))
            for c, a, b in zip(cnt, edges[:-1], edges[1:]):
                hist_rows.append({"group": g, "feature": f, "bin_lo": round(a, 4), "bin_hi": round(b, 4),
                                  "count": int(c), "share": round(c / len(v), 5)})
            sign = -1 if f == "p_ns" else 1   # higher p_ns = less confident
            auc_rows.append({"group": g, "feature": f, "n": len(y), "share_clips_correct": round(y.mean(), 4),
                             "auc_predicting_correct": round(roc_auc_score(y, sign * v), 4)})
    # Per first language (B6). Svarah has no speaker id; the 8 demographic fields
    # give 115 distinct profiles vs 117 speakers on the dataset card, so a profile
    # is used as a SPEAKER PROXY (labelled as such). 95% CIs: 1,000 resamples of
    # speaker proxies within the group (seed 42), WER = total edits / total ref words.
    rng = np.random.default_rng(42)
    by_lang = defaultdict(lambda: defaultdict(list))
    for r in groups["svarah"]:
        by_lang[r["lang"]][r["speaker_proxy"]].append(r)
    lang_rows = []
    for lang, spk in sorted(by_lang.items(), key=lambda kv: str(kv[0])):
        per_spk = []
        for rs in spk.values():
            e = w = 0
            for r in rs:
                if r["ref"]:
                    o = jiwer.process_words(r["ref"], r["hyp"] if r["hyp"] else "")
                    e += o.substitutions + o.deletions + o.insertions
                    w += len(r["ref"].split())
            per_spk.append((e, w))
        E, W = np.array([x[0] for x in per_spk]), np.array([x[1] for x in per_spk])
        boots = []
        for _ in range(1000):
            ix = rng.integers(0, len(per_spk), len(per_spk))
            boots.append(E[ix].sum() / max(W[ix].sum(), 1))
        rs_all = [r for rs in spk.values() for r in rs]
        lang_rows.append({"primary_language": lang, "speakers_proxy": len(spk), "clips": len(rs_all),
                          "wer": round(E.sum() / W.sum(), 4),
                          "wer_ci_lo": round(float(np.percentile(boots, 2.5)), 4),
                          "wer_ci_hi": round(float(np.percentile(boots, 97.5)), 4),
                          "indicative_only": len(spk) < 5,
                          "empty_asr_outputs": sum(1 for r in rs_all if not r["hyp"]),
                          "mean_avg_lp": round(float(np.mean([r["avg_lp"] for r in rs_all])), 4),
                          "mean_min_lp": round(float(np.mean([r["min_lp"] for r in rs_all])), 4)})
    write("accent_features.csv", feat_rows)
    write("accent_hist.csv", hist_rows)
    write("accent_confidence_auc.csv", auc_rows)
    write("accent_wer_by_language.csv", lang_rows)
    for r in feat_rows:
        print({k: r[k] for k in r if k in ("group", "feature", "wer", "mean", "p50", "ks_vs_slurp_headset")})
    for r in auc_rows:
        print(r)
    print("WER by language (min/max):", min(lang_rows, key=lambda r: r["wer"]), max(lang_rows, key=lambda r: r["wer"]))


if __name__ == "__main__":
    main()
