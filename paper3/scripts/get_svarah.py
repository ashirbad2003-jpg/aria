"""Download Svarah (ai4bharat/Svarah, gated, CC BY 4.0) to D: and build its manifest.

    python scripts/get_svarah.py

HF_HOME is set to D:\\voice rag\\hf_home for this process so nothing lands on
C:. Ashirbad logs in himself (`hf auth login`); if his token was written to
the default location on C:, HF_TOKEN_PATH points there. The token is never
printed or copied.

Audio is stored inside the parquet files; each clip is written out once to
D:\\voice rag\\datasets\\svarah\\audio\\ so the ASR runner can read it by path.
Manifest: data/manifests/svarah.jsonl (gold_intent = null, split = "test").
"""
import io
import json
import os
import sys
from pathlib import Path

DATA = Path(r"D:\voice rag\datasets\svarah")
os.environ["HF_HOME"] = r"D:\voice rag\hf_home"
_default_token = Path.home() / ".cache" / "huggingface" / "token"
if not (Path(os.environ["HF_HOME"]) / "token").exists() and _default_token.exists():
    os.environ["HF_TOKEN_PATH"] = str(_default_token)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def download():
    from huggingface_hub import snapshot_download
    return Path(snapshot_download("ai4bharat/Svarah", repo_type="dataset",
                                  local_dir=DATA / "hf", allow_patterns=["data/*", "README.md"]))


def extract(snap):
    import pyarrow.parquet as pq
    import soundfile as sf
    audio_dir = DATA / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rows, n = [], 0
    files = sorted((snap / "data").glob("*.parquet"))
    schema = pq.read_schema(files[0])
    print("columns:", schema.names, flush=True)
    for f in files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=64):
            for rec in batch.to_pylist():
                audio = rec.get("audio_filepath") or rec.get("audio")
                blob = audio.get("bytes") if isinstance(audio, dict) else None
                src = (audio.get("path") if isinstance(audio, dict) else None) or f"clip_{n}.wav"
                cid = Path(src).stem
                ext = Path(src).suffix or ".wav"
                dst = audio_dir / f"{cid}{ext}"
                if not dst.exists():
                    dst.write_bytes(blob)
                info = sf.info(str(dst))
                meta = {k: v for k, v in rec.items()
                        if k not in ("audio", "audio_filepath") and not isinstance(v, (bytes, dict, list))}
                rows.append({
                    "id": cid, "corpus": "svarah", "split": "test",
                    "audio_path": str(dst),
                    "gold_text": rec.get("text") or rec.get("transcript") or rec.get("sentence"),
                    "gold_intent": None, "gold_slots": {},
                    "speaker_id": rec.get("speaker_id") or rec.get("speaker"),
                    "device": None, "scenario": None,
                    "dur_s": round(info.duration, 3), "samplerate": info.samplerate,
                    "meta": meta,
                })
                n += 1
    out = ROOT / "data" / "manifests" / "svarah.jsonl"
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {out}: {len(rows)} clips, {sum(r['dur_s'] for r in rows) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    snap = download()
    extract(snap)
