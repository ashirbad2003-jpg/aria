"""No-USB route: download the models at the lab from Hugging Face, then verify them against today's checksums.

    python lab/get_models.py --models-dir C:/aria_lab/models [--llm auto|7b|3b|both|none] [--turbo] [--no-whisper]

--llm auto (default) reads the GPU memory with nvidia-smi: >= 20 GB -> Qwen2.5-7B-Instruct (14.2 GiB), else
Qwen2.5-3B-Instruct (5.8 GiB). Whisper large-v3 (2.9 GiB) is always fetched; --turbo adds large-v3-turbo (1.5 GiB).
Uses plain HTTP (HF_HUB_DISABLE_XET=1: the xet backend stalled on the 7B on 5 Oct), resumable: re-run the same command.
Each model is checked against lab/checksums.json (SHA-256 published by Hugging Face, verified on the laptop 5 Oct).
Licences: 7B Apache-2.0; 3B Qwen research licence (non-commercial research); Whisper models MIT.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_models import KIT_CHECKSUMS, REPOS, verify  # noqa: E402


def gpu_gb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return max(int(x) for x in out.split()) / 1024
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--llm", default="auto", choices=["auto", "7b", "3b", "both", "none"])
    ap.add_argument("--turbo", action="store_true")
    ap.add_argument("--no-whisper", action="store_true", help="skip Whisper large-v3 (fine-tune-only machines)")
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    md = Path(a.models_dir)
    md.mkdir(parents=True, exist_ok=True)
    g = gpu_gb()
    llm = {"7b": ["Qwen2.5-7B-Instruct"], "3b": ["Qwen2.5-3B-Instruct"], "both": ["Qwen2.5-7B-Instruct", "Qwen2.5-3B-Instruct"],
           "auto": ["Qwen2.5-7B-Instruct" if (g or 0) >= 20 else "Qwen2.5-3B-Instruct"], "none": []}[a.llm]
    names = ([] if a.no_whisper else ["faster-whisper-large-v3"]) + (["faster-whisper-large-v3-turbo"] if a.turbo else []) + llm
    print(f"GPU memory: {g if g is None else round(g, 1)} GB -> downloading {names}", flush=True)
    for n in names:
        t0 = time.time()
        print(f"== {n}", flush=True)
        snapshot_download(REPOS[n], local_dir=str(md / n), max_workers=4)
        print(f"   done in {(time.time() - t0) / 60:.1f} min", flush=True)
    bad = verify(md, names, json.loads(KIT_CHECKSUMS.read_text()))
    print("ALL MODEL FILES VERIFIED" if bad == 0 else f"{bad} PROBLEM(S): run the same command again")


if __name__ == "__main__":
    main()
