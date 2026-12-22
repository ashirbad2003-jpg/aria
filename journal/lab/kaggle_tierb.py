"""Journal E4 input on Kaggle (free GPU, 2 x T4): the fine-tuned Tier B (Qwen2.5-7B + QLoRA adapter of 1 Dec)
on the Paper 3 Tier B samples (600 calib + 600 test clips), with Whisper large-v3 transcripts.

Run from lab/kaggle_tierb.ipynb (Kaggle: GPU T4 x2, Internet on, input = the private dataset with
aria_tierb_kit.zip). One session is enough (about 2,400 generations).

Steps:
 1. unpack the kit into /tmp/aria_kit (the adapter and SLURP text stay out of /kaggle/working, the saved output);
 2. pip-install the library versions of the RunPod run (transformers 5.18.0, peft 0.21.2, accelerate 1.15.0;
    Kaggle's own torch); record every version;
 3. download Qwen/Qwen2.5-7B-Instruct and check each weight shard's SHA-256 against the laptop copy
    (lab/model_checksums.json): a different base model stops the run;
 4. smoke test: 8 items, printed;
 5. the run, written to /kaggle/working/cache_kaggle/tierb (resumable; earlier outputs given as input are merged):
      a. large-v3 test, b. large-v3 calib   -> the journal E4 inputs
      c. small.en test, d. small.en calib   -> control: the same clips as the A40 run of 1 Dec, so the laptop can
         measure how far the Kaggle setup (T4, fp16, two GPUs) changes the answers before using a. and b.
 6. /kaggle/working/tierb_kaggle_summary.json: counts, answer types, timings, versions, GPU.
Measured numbers only. Greedy decoding, batch 16, max 96 new tokens, as on 1 Dec. Only the device differs.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

WORK = Path(os.environ.get("ARIA_WORK", "/kaggle/working"))
INPUT = Path(os.environ.get("ARIA_INPUT", "/kaggle/input"))
KIT = Path("/tmp/aria_kit/aria_journal")
BASE = Path("/tmp/models/Qwen2.5-7B-Instruct")
OUT = WORK / "cache_kaggle"
TAG = "qwen2.5-7b-ft"
PIP = ["transformers==5.18.0", "peft==0.21.2", "accelerate==1.15.0"]
RUNS = [("large-v3", "test"), ("large-v3", "calib"), ("small.en", "test"), ("small.en", "calib")]
T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:.0f}s] {msg}", flush=True)


def sh(cmd, check=True):
    log("$ " + " ".join(map(str, cmd)))
    rc = subprocess.run(list(map(str, cmd))).returncode
    if check and rc:
        raise SystemExit(f"command failed ({rc}): send the output above to Claude")
    return rc


def unpack():
    if (KIT / "scripts" / "ft_infer.py").exists():
        return
    zips = glob.glob(str(INPUT / "**" / "aria_tierb_kit*.zip"), recursive=True)
    if zips:
        zipfile.ZipFile(zips[0]).extractall(KIT.parent)
        log(f"kit extracted from {zips[0]}")
        return
    dirs = [Path(p).parents[1] for p in glob.glob(str(INPUT / "**" / "aria_journal" / "scripts" / "ft_infer.py"),
                                                  recursive=True)]
    if not dirs:
        raise SystemExit("kit not found: add the private dataset with aria_tierb_kit.zip as notebook input")
    shutil.copytree(dirs[0], KIT)
    log(f"kit copied from {dirs[0]}")


def merge_previous():
    """Earlier outputs of this notebook (added as input) -> OUT, so a second session only does what is left."""
    for src in glob.glob(str(INPUT / "**" / "cache_kaggle" / "tierb" / "*.jsonl"), recursive=True):
        dst = OUT / "tierb" / Path(src).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        rows, seen = [], set()
        for path in [dst, Path(src)]:
            if not path.exists():
                continue
            for line in open(path, encoding="utf-8"):
                try:
                    cid = json.loads(line)["id"]
                except (json.JSONDecodeError, KeyError):
                    continue
                if cid not in seen:
                    seen.add(cid)
                    rows.append(line if line.endswith("\n") else line + "\n")
        dst.write_text("".join(rows), encoding="utf-8")
        log(f"merged {src}: {len(rows)} records in {dst.name}")


def versions():
    out = {}
    for mod in ("torch", "transformers", "peft", "accelerate", "huggingface_hub", "numpy"):
        r = subprocess.run([sys.executable, "-c", f"import {mod}; print({mod}.__version__)"],
                           capture_output=True, text=True)
        out[mod] = r.stdout.strip() or ("ERROR " + r.stderr.strip()[-200:])
    r = subprocess.run([sys.executable, "-c", "import torch; print(torch.version.cuda, torch.cuda.device_count(), "
                        "[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"],
                       capture_output=True, text=True)
    out["cuda_gpus"] = r.stdout.strip() or r.stderr.strip()[-300:]
    out["python"] = sys.version.split()[0]
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def get_base():
    want = json.loads((KIT / "lab" / "model_checksums.json").read_text())["Qwen2.5-7B-Instruct"]
    if not all((BASE / f).exists() for f in want):
        from huggingface_hub import snapshot_download
        log("downloading Qwen/Qwen2.5-7B-Instruct (about 15 GB)")
        snapshot_download("Qwen/Qwen2.5-7B-Instruct", local_dir=str(BASE),
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"])
    bad = {}
    for f, h in want.items():
        got = sha256(BASE / f)
        if got != h:
            bad[f] = got
    if bad:
        raise SystemExit(f"base model differs from the laptop copy: {bad}")
    log(f"base model OK: {len(want)} shards match the laptop SHA-256")


def count(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []
    types = {}
    for r in rows:
        types[r.get("type")] = types.get(r.get("type"), 0) + 1
    lat = [r["latency_s"] for r in rows if "latency_s" in r]
    return {"n": len(rows), "types": types, "mean_latency_s_batched": round(sum(lat) / len(lat), 4) if lat else None,
            "hw": sorted({r.get("hw") for r in rows}), "dtype": sorted({r.get("dtype") for r in rows})}


def infer(asr, sets, extra=()):
    cmd = [sys.executable, "-u", KIT / "scripts" / "ft_infer.py", "--base", BASE,
           "--adapter", KIT / "models_ft" / TAG / "adapter", "--tag", TAG, "--asr", asr, "--sets", *sets,
           "--batch", "16", "--device-map", "auto", *extra]
    return sh(cmd, check=False)


def main():
    summary = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": {}}
    unpack()
    OUT.mkdir(parents=True, exist_ok=True)
    merge_previous()
    sh([sys.executable, "-m", "pip", "install", "-q", *PIP])
    # Kaggle's image ships torchao 0.10.0; peft 0.21.2 refuses any torchao below 0.16 when one is
    # installed (Version 1 failed on this). torchao is not used here, so remove it.
    sh([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    summary["versions"] = versions()
    log(f"versions: {summary['versions']}")
    t = time.time()
    get_base()
    summary["base_download_and_check_s"] = round(time.time() - t, 1)

    log("smoke test: 8 large-v3 test items")
    smoke = Path("/tmp/aria_smoke")
    shutil.rmtree(smoke, ignore_errors=True)
    rc = infer("large-v3", ["test"], ["--limit", "8", "--out-root", smoke])
    f = smoke / "tierb" / f"slurp_{TAG}@large-v3.jsonl"
    if rc or not f.exists():
        raise SystemExit("smoke test failed: send the output above to Claude")
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        print("  ", r["id"], r["type"], r.get("intent"), r.get("slots"), "|", r["reason"], flush=True)
    summary["smoke"] = count(f)

    for asr, set_name in RUNS:
        t = time.time()
        rc = infer(asr, [set_name], ["--out-root", OUT])
        suffix = "" if asr == "small.en" else f"@{asr}"
        f = OUT / "tierb" / f"slurp_{'calib_' if set_name == 'calib' else ''}{TAG}{suffix}.jsonl"
        summary["runs"][f"{asr}/{set_name}"] = {"exit": rc, "secs": round(time.time() - t, 1), "file": f.name, **count(f)}
        log(f"{asr}/{set_name}: {summary['runs'][f'{asr}/{set_name}']}")
        (WORK / "tierb_kaggle_summary.json").write_text(json.dumps(summary, indent=1))
    summary["total_s"] = round(time.time() - T0, 1)
    (WORK / "tierb_kaggle_summary.json").write_text(json.dumps(summary, indent=1))
    log("ALL DONE")


if __name__ == "__main__":
    main()
