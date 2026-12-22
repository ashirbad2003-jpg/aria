"""Phase 1.3: seconds per clip for faster-whisper on CPU (int8, beam 5,
word timestamps on, VAD off), for each model size, on the same N clips.

    python scripts/time_asr.py <manifest.jsonl> [--n 20] [--models base.en small.en]

One warm-up clip is decoded first and not counted. The power state is
recorded with the timings. Appends one row per model to results/asr/timing_phase1.csv.
"""
import argparse
import csv
import json
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aria.asr_whisper import WhisperASR  # noqa: E402
from scripts.power_state import power_state  # noqa: E402

OUT = ROOT / "results" / "asr" / "timing_phase1.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--models", nargs="+", default=["base.en", "small.en"])
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.manifest, encoding="utf-8")]
    rows = [r for r in rows if Path(r["audio_path"]).exists()]
    rng = random.Random(a.seed)
    pick = rng.sample(rows, a.n + 1)
    warm, clips = pick[0], pick[1:]
    power = power_state()
    print(f"power: {power}; {len(clips)} clips from {a.manifest}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    new = not OUT.exists()
    with open(OUT, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["date", "manifest", "model", "compute_type", "beam", "n_clips",
                        "load_s", "mean_s_per_clip", "p50_s", "p95_s", "audio_s_total",
                        "real_time_factor", "on_ac", "ac_power_mode", "seed"])
        for m in a.models:
            t0 = time.perf_counter()
            asr = WhisperASR(model_size=m, device="cpu", compute_type="int8")
            load = time.perf_counter() - t0
            asr.transcribe(warm["audio_path"])
            secs, audio = [], 0.0
            for r in clips:
                t0 = time.perf_counter()
                t = asr.transcribe(r["audio_path"])
                secs.append(time.perf_counter() - t0)
                audio += t.duration_s
            row = [datetime.now().isoformat(timespec="seconds"), Path(a.manifest).name, m, "int8", 5,
                   len(clips), round(load, 2), round(statistics.mean(secs), 3),
                   round(float(np.percentile(secs, 50)), 3), round(float(np.percentile(secs, 95)), 3),
                   round(audio, 1), round(sum(secs) / audio, 3), power["on_ac"],
                   power["ac_power_mode"], a.seed]
            w.writerow(row)
            fh.flush()
            print(f"{m}: load {load:.1f}s, {statistics.mean(secs):.3f} s/clip "
                  f"(p95 {np.percentile(secs, 95):.3f}), RTF {sum(secs) / audio:.3f}", flush=True)


if __name__ == "__main__":
    main()
