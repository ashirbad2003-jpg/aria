"""Write results/env.json: Python, package versions, CPU, RAM, free disk, Ollama.

    .venv\\Scripts\\python.exe scripts\\write_env.py
"""
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "env.json"

PACKAGES = ["faster-whisper", "ctranslate2", "spacy", "en_core_web_sm", "pandas",
            "numpy", "scikit-learn", "matplotlib", "soundfile", "librosa", "torch",
            "tqdm", "requests", "jiwer", "pyarrow"]

OLLAMA = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:
        return f"error: {exc}"


def _cpu_ram():
    ps = ("$c=Get-CimInstance Win32_Processor; $m=Get-CimInstance Win32_ComputerSystem; "
          "\"$($c.Name)|$($c.NumberOfCores)|$($c.NumberOfLogicalProcessors)|$($m.TotalPhysicalMemory)\"")
    out = _run(["powershell", "-NoProfile", "-Command", ps])
    try:
        name, cores, threads, ram = out.split("|")
        return {"name": name.strip(), "cores": int(cores), "threads": int(threads),
                "ram_gb": round(int(ram) / 2**30, 1)}
    except ValueError:
        return {"raw": out}


def main():
    pkgs = {}
    for p in PACKAGES:
        try:
            pkgs[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pkgs[p] = None

    import torch
    disk = {}
    for drive in ["C:\\", "D:\\"]:
        try:
            u = shutil.disk_usage(drive)
            disk[drive] = {"free_gb": round(u.free / 2**30, 1), "total_gb": round(u.total / 2**30, 1)}
        except OSError:
            pass

    ollama = {"path": str(OLLAMA), "installed": OLLAMA.exists()}
    if OLLAMA.exists():
        ollama["version"] = _run([str(OLLAMA), "--version"])
        ollama["models"] = _run([str(OLLAMA), "list"]).splitlines()

    env = {
        "written": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cpu": _cpu_ram(),
        "gpu_cuda_available": torch.cuda.is_available(),
        "torch_threads": torch.get_num_threads(),
        "packages": pkgs,
        "disk": disk,
        "ollama": ollama,
        "seed": 42,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(env, indent=2), encoding="utf-8")
    print(json.dumps(env, indent=2))


if __name__ == "__main__":
    main()
