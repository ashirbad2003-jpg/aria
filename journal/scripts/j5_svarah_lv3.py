"""J5: large-v3 transcripts of 300 Svarah clips (out-of-domain proxy) on the laptop CPU, for the routing check.

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/j5_svarah_lv3.py

Clips: random.Random(42).sample of 300 from the Svarah TEST half of scripts/j5_ood.py (gate applied on small.en).
Settings as scripts/j_latency.py asr: large-v3, int8, beam 5, word timestamps, 1 worker x 4 threads.
Appends to cache/j5/svarah_lv3.jsonl (resumable).
"""
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
SEED, N, GATE = 42, 300, 0.8


def sample_ids():
    recs = [json.loads(l) for l in open(ROOT / "cache/asr/svarah.jsonl", encoding="utf-8")]
    recs = [r for r in recs if r["text"].strip() and r["p_ns"] < GATE]
    groups = sorted({r["id"].split("_")[0] for r in recs})
    random.Random(SEED).shuffle(groups)                      # the same split as j5_ood.svarah
    keep = set(groups[len(groups) // 2:])
    return random.Random(SEED).sample(sorted(r["id"] for r in recs if r["id"].split("_")[0] in keep), N)


def main():
    from aria.asr_whisper import WhisperASR
    from power_state import power_state
    man = {r["id"]: r for r in map(json.loads, open(ROOT / "data/manifests/svarah.jsonl", encoding="utf-8"))}
    out = ROOT / "cache/j5/svarah_lv3.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if out.exists() else set()
    todo = [i for i in sample_ids() if i not in done]
    print(f"{len(todo)} to do ({len(done)} cached); power {power_state()}", flush=True)
    asr = WhisperASR("D:/voice rag/models/faster-whisper-large-v3", device="cpu", compute_type="int8", cpu_threads=4)
    for k, i in enumerate(todo, 1):
        t0 = time.perf_counter()
        t = asr.transcribe(man[i]["audio_path"], beam_size=5)
        rec = {"id": i, **t.as_record(), "secs": round(time.perf_counter() - t0, 3)}
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if k % 20 == 0:
            print(f"  {k}/{len(todo)} last {rec['secs']} s", flush=True)


if __name__ == "__main__":
    main()
