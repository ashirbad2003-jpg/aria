"""Phase 8: per-stage latency on 500 SLURP test clips, one command at a time.

    python scripts/latency.py            # run on a quiet machine (no ASR pass, no LLM loaded)

Stages (mean, p50, p95):
  asr          WhisperASR.transcribe, small.en int8 beam 5, ONE worker x 4 threads
               (the per-worker thread count of the Phase 3 pass, so transcripts match it)
  parse_feat   Tier A parse + routing features (spaCy cache cleared first: no reuse)
  route_R2     logistic router score + isotonic + tau lookup
  route_R3     1D-CNN router score + isotonic + tau lookup
  tier_b       seconds per call, taken from the Tier B run cache (not re-timed here)
The machine state (AC, power mode, CPU performance %) is recorded before and after.
Writes results/latency.csv.
"""
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.power_state import power_state  # noqa: E402

N = 500
SEED = 42


def stats(xs):
    xs = np.asarray(xs, float)
    return {"n": len(xs), "mean": round(float(xs.mean()), 4), "p50": round(float(np.percentile(xs, 50)), 4),
            "p95": round(float(np.percentile(xs, 95)), 4)}


def main():
    from aria import tier_a
    from aria.asr_whisper import WhisperASR
    from aria.features import clip_features
    from aria.router_p3 import RouterBundle
    rows = [json.loads(l) for l in open(ROOT / "data" / "manifests" / "slurp.jsonl", encoding="utf-8")
            if '"split": "test"' in l]
    clips = random.Random(SEED).sample(rows, N)
    before = power_state()
    out = []

    asr = WhisperASR("small.en", device="cpu", compute_type="int8", cpu_threads=4)
    asr.transcribe(clips[0]["audio_path"])           # warm-up, not counted
    cached = {}
    for l in open(ROOT / "cache" / "asr" / "slurp.jsonl", encoding="utf-8"):
        d = json.loads(l)
        cached[d["id"]] = d["text"]
    t_asr, recs, same = [], [], 0
    for r in clips:
        t0 = time.perf_counter()
        t = asr.transcribe(r["audio_path"], beam_size=5)
        t_asr.append(time.perf_counter() - t0)
        recs.append({"id": r["id"], **t.as_record()})
        same += int(t.text == cached.get(r["id"]))
    out.append({"stage": "asr", "unit": "s/clip", **stats(t_asr),
                "config": "small.en int8 beam5 word_ts, 1 worker x 4 threads",
                "note": f"transcript identical to the Phase 3 cache for {same}/{N} clips"})

    tier = tier_a.TierA.load(ROOT / "domains" / "slurp")
    tier_a._analyse.cache_clear()
    tier.parse("warm up the parser")                  # loads spaCy
    tier_a._analyse.cache_clear()
    t_pf, feats, seqs = [], [], []
    for a in recs:
        t0 = time.perf_counter()
        p = tier.parse(a["text"])
        f, X, _ = clip_features(a, p)
        t_pf.append((time.perf_counter() - t0) * 1000)
        feats.append((f, p))
        seqs.append(X)
    out.append({"stage": "parse_features", "unit": "ms/clip", **stats(t_pf),
                "config": "Tier A (spaCy en_core_web_sm, cache cleared) + 11 features + X", "note": ""})

    risk = json.loads((ROOT / "domains" / "slurp" / "risk.json").read_text())["classes"]
    for name in ("R2", "R3"):
        b = RouterBundle(ROOT / "domains" / "slurp" / f"router_{name}.json")
        tau = b.tau()
        b.raw(np.array([[feats[0][0][k] for k in b.features]]), [seqs[0]] if name == "R3" else None)
        ts = []
        for (f, p), X in zip(feats, seqs):
            t0 = time.perf_counter()
            raw = b.raw(np.array([[f[k] for k in b.features]]), [X] if name == "R3" else None)
            s = b.calibrated(raw)[0]
            _ = (not p.no_parse) and s >= tau[risk.get(p.intent, "write")]
            ts.append((time.perf_counter() - t0) * 1000)
        out.append({"stage": f"route_{name}", "unit": "ms/clip", **stats(ts),
                    "config": f"bundle router_{name}.json, isotonic + risk tau", "note": ""})

    tb = sorted((ROOT / "cache" / "tierb").glob("slurp_*.jsonl")) if (ROOT / "cache" / "tierb").exists() else []
    for p in tb:
        lat = [json.loads(l)["latency_s"] for l in open(p, encoding="utf-8")]
        out.append({"stage": f"tier_b[{p.stem}]", "unit": "s/call", **stats(lat),
                    "config": "from the Tier B run cache (Phase 7)", "note": ""})

    after = power_state()
    for r in out:
        r.update({"power_before": json.dumps(before), "power_after": json.dumps(after)})
    dest = ROOT / "results" / "latency.csv"
    with open(dest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r["stage"], r["unit"], r["mean"], r["p50"], r["p95"], r["note"])


if __name__ == "__main__":
    main()
