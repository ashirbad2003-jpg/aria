"""E-D: memory footprint of the deployed journal configuration on the laptop (16 GB RAM, CPU only).

    .venv/Scripts/python.exe scripts/ed_memory.py        (run when nothing else heavy is running: E-B finished)

Measures, with psutil:
  1. system RAM in use before anything is loaded;
  2. Whisper large-v3 (int8, CPU, the deployed settings) loaded in this process: process RSS after loading and the
     peak RSS while transcribing 5 SLURP test clips;
  3. the fine-tuned 7B (Ollama tag aria-ft-7b, Q4_K_M) loaded by one call with the deployed raw prompt:
     the size Ollama reports (/api/ps) and the RSS of the Ollama runner process(es);
  4. system RAM in use with both loaded (the state of the running demo).
Ollama's other loaded models are unloaded first (keep_alive 0) so only aria-ft-7b counts.
Writes results/ED/memory.csv. Measured numbers only.
"""
import csv
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WHISPER = "D:/voice rag/models/faster-whisper-large-v3"
OLLAMA = "http://localhost:11434"
GB = 1024 ** 3


def post(path, body):
    req = urllib.request.Request(OLLAMA + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())


def get(path):
    with urllib.request.urlopen(OLLAMA + path, timeout=60) as r:
        return json.loads(r.read().decode())


def ollama_rss():
    tot = 0
    for p in psutil.process_iter(["name"]):
        try:
            if any(k in (p.info["name"] or "").lower() for k in ("ollama", "llama-server")):
                tot += p.memory_info().rss
        except psutil.Error:
            pass
    return tot


def main():
    rows = []
    for m in get("/api/ps").get("models", []):                 # unload whatever Ollama holds
        post("/api/generate", {"model": m["name"], "keep_alive": 0})
    time.sleep(3)
    vm = psutil.virtual_memory()
    rows.append({"what": "system RAM in use, nothing loaded", "gb": round((vm.total - vm.available) / GB, 3),
                 "total_gb": round(vm.total / GB, 3)})
    me = psutil.Process()
    rss0 = me.memory_info().rss
    from aria.asr_whisper import WhisperASR
    asr = WhisperASR(model_size=WHISPER, device="cpu", compute_type="int8", cpu_threads=4)
    rows.append({"what": "Whisper large-v3 int8 loaded: process RSS growth", "gb": round((me.memory_info().rss - rss0) / GB, 3)})
    clips = [json.loads(l) for l in open(ROOT / "data/manifests/slurp.jsonl", encoding="utf-8") if '"split": "test"' in l][:5]
    peak = [me.memory_info().rss]
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            peak.append(me.memory_info().rss)
            time.sleep(0.05)
    th = threading.Thread(target=watch)
    th.start()
    for c in clips:
        asr.transcribe(c["audio_path"], beam_size=5)
    stop.set()
    th.join()
    rows.append({"what": "Whisper large-v3 int8: peak process RSS while transcribing 5 clips", "gb": round(max(peak) / GB, 3)})
    meta = json.loads((ROOT / "data/ft/ft_meta.json").read_text(encoding="utf-8"))
    prompt = (f"<|im_start|>system\n{meta['system_prompt']}<|im_end|>\n<|im_start|>user\nwake me up at seven am<|im_end|>\n"
              f"<|im_start|>assistant\n")
    o0 = ollama_rss()
    post("/api/generate", {"model": "aria-ft-7b", "prompt": prompt, "raw": True, "stream": False,
                           "options": {"temperature": 0, "num_predict": 96}, "keep_alive": "10m"})
    ps = [m for m in get("/api/ps").get("models", []) if m["name"].startswith("aria-ft-7b")]
    rows.append({"what": "aria-ft-7b (Q4_K_M) size reported by Ollama /api/ps",
                 "gb": round(ps[0]["size"] / GB, 3) if ps else None, "note": json.dumps({"size_vram": ps[0].get("size_vram")}) if ps else "not loaded"})
    rows.append({"what": "Ollama processes RSS growth after loading aria-ft-7b", "gb": round((ollama_rss() - o0) / GB, 3)})
    vm = psutil.virtual_memory()
    rows.append({"what": "system RAM in use, Whisper large-v3 + aria-ft-7b loaded", "gb": round((vm.total - vm.available) / GB, 3),
                 "total_gb": round(vm.total / GB, 3)})
    out = ROOT / "results/ED/memory.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = ["what", "gb", "total_gb", "note"]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
