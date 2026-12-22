"""Lab day, step 2: check the GPU set-up and measure speed, then print the commands to run (10-15 min).

    python scripts/lab_bench.py --models-dir "C:/aria_lab/models" [--audio-to "C:/aria_lab/datasets"] [--skip-ft] [--skip-asr]

1. Environment: torch + CUDA, GPU name and memory, bf16, bitsandbytes, CTranslate2 GPU, free disk.
2. ASR: 60 SLURP test clips with large-v3 (1 and 2 workers) -> clips/hour and projected hours per stage.
3. Fine-tune: 10 training steps on the chosen LLM -> seconds/step and projected time per epoch.
Writes results/lab_bench.json and prints the recommended commands. Measured numbers only; nothing is guessed.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd):
    print("\n$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd), flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    print(p.stdout[-3000:], p.stderr[-3000:] if p.returncode else "", flush=True)
    return p, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="D:/voice rag/models")
    ap.add_argument("--audio-to", default=None)
    ap.add_argument("--skip-ft", action="store_true")
    ap.add_argument("--skip-asr", action="store_true")
    a = ap.parse_args()
    md = Path(a.models_dir)
    rep = {"python": sys.version.split()[0]}
    import torch
    rep["torch"] = torch.__version__
    rep["cuda_available"] = torch.cuda.is_available()
    if not rep["cuda_available"]:
        print(json.dumps(rep, indent=1))
        raise SystemExit("No CUDA GPU visible to PyTorch: check the NVIDIA driver and that the CUDA build of torch "
                         "was installed (lab/setup_lab.ps1).")
    pr = torch.cuda.get_device_properties(0)
    rep.update(gpu=pr.name, vram_gb=round(pr.total_memory / 2**30, 1), n_gpus=torch.cuda.device_count(),
               bf16=torch.cuda.is_bf16_supported(), disk_free_gb=round(shutil.disk_usage(ROOT).free / 2**30, 1))
    try:
        import bitsandbytes  # noqa: F401
        rep["bitsandbytes"] = bitsandbytes.__version__
    except Exception as exc:
        rep["bitsandbytes"] = f"NOT OK: {exc}"
    try:
        import ctranslate2
        rep["ctranslate2_cuda_devices"] = ctranslate2.get_cuda_device_count()
    except Exception as exc:
        rep["ctranslate2_cuda_devices"] = f"NOT OK: {exc}"
    v = rep["vram_gb"]
    llm = "Qwen2.5-7B-Instruct" if v >= 20 else "Qwen2.5-3B-Instruct"
    batch, accum = (16, 2) if v >= 20 else ((8, 4) if v >= 12 else (4, 8))
    rep["choice"] = {"llm": llm, "batch": batch, "grad_accum": accum,
                     "why": "7B needs >= 20 GB for 4-bit QLoRA at batch 16; below that the 3B (smaller batches if < 12 GB)"}
    print(json.dumps(rep, indent=1), flush=True)

    audio = ["--audio-to", a.audio_to] if a.audio_to else []
    if not a.skip_asr:
        rep["asr_bench"] = {}
        for w in (1, 2):
            p, _ = run([PY, "scripts/run_asr_gpu.py", "--model", str(md / "faster-whisper-large-v3"), "--workers", str(w),
                        "--limit", "60"] + audio)
            try:
                rep["asr_bench"][w] = json.loads(p.stdout[p.stdout.index("{"):])
            except ValueError:
                rep["asr_bench"][w] = {"error": (p.stderr or p.stdout)[-800:]}
    if not a.skip_ft:
        p, el = run([PY, "scripts/ft_train.py", "--model", str(md / llm), "--name", "bench", "--max-steps", "10",
                     "--batch", str(batch), "--grad-accum", str(accum), "--eval-steps", "1000"])
        res = ROOT / "results" / "ft_bench.json"
        if res.exists():
            info = json.loads(res.read_text())
            steps = info["global_step"] or 1
            per_step = [h for h in info["log_history"] if "train_runtime" in h]
            s_step = per_step[0]["train_runtime"] / steps if per_step else None
            n_epoch = info["n_train"] / (batch * accum)
            rep["ft_bench"] = {"seconds_per_step": round(s_step, 2) if s_step else None,
                               "steps_per_epoch": round(n_epoch), "minutes_per_epoch": round(s_step * n_epoch / 60, 1) if s_step else None}
            shutil.rmtree(ROOT / "models_ft" / "bench", ignore_errors=True)
        else:
            rep["ft_bench"] = {"error": (p.stderr or p.stdout)[-800:]}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "lab_bench.json").write_text(json.dumps(rep, indent=1, default=str))
    print("\n=== summary\n" + json.dumps({k: rep.get(k) for k in ("gpu", "vram_gb", "choice", "ft_bench")}, indent=1, default=str))
    tag = "qwen2.5-7b-ft" if llm.startswith("Qwen2.5-7B") else "qwen2.5-3b-ft"
    print(f"""
Next (see lab/RUNBOOK.md):
  fine-tune : {PY} scripts/ft_train.py --model "{md / llm}" --name {tag} --batch {batch} --grad-accum {accum} --max-minutes <budget>
  inference : {PY} scripts/ft_infer.py --base "{md / llm}" --adapter models_ft/{tag}/adapter --tag {tag}
  ASR       : {PY} scripts/run_asr_gpu.py --model "{md / 'faster-whisper-large-v3'}" --workers <1 or 2, the faster> {' '.join(audio)}""")


if __name__ == "__main__":
    main()
