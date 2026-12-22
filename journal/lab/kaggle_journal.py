"""Journal runs E-A and E-C on Kaggle (2 x T4), one session, run from lab/kaggle_journal.ipynb.

Inputs (private Kaggle datasets): aria_ec_kit.zip (code, manifests, transcripts, adapter) and aria_ec_audio.zip
(Timers, STOP, Svarah, MUSAN/RIR files as lossless FLAC). Kaggle may keep a zip or unpack it; both are handled.
Settings: Accelerator GPU T4 x2, Internet on. Output: /kaggle/working/journal_out (+ journal_summary.json).

E-A  fine-tuned Tier B (Qwen2.5-7B + the 1 Dec QLoRA adapter, fp16 over both T4s, greedy, batch 16, max 96 new
     tokens: the J4 settings) on the large-v3 transcripts of EVERY SLURP test and calibration clip that passes the
     speech gate. Items are batched by length (--sort-length); the 1,200 sample clips are inside these sets, so the
     laptop compares them with the J4 answers as a reproducibility check.
     -> journal_out/cache_kaggle/tierb/slurp_{test,calib}_all_qwen2.5-7b-ft@large-v3.jsonl
E-C  Whisper large-v3 (fp16, beam 5, word timestamps, no VAD: the J3 settings) on
     (a) Timers and Such 2,151, STOP 5,003, Svarah 6,656 clips  -> journal_out/asr_large-v3/{timers,stop,svarah}.jsonl
     (b) the Paper 3 noise plan: 1,000 SLURP test clips x (SNR 20/10/5/0 dB, one RIR), mixed IN MEMORY exactly as
         Paper 3's e5_snr.py (SLURP audio downloaded from Zenodo into /tmp, never into the output)
                                                                 -> journal_out/asr_e5_large-v3/<condition>.jsonl
The two parts are independent: a failure in one is logged and the other still runs. Everything resumes: add this
notebook's earlier output as an input and run again; finished items are skipped.
Measured numbers only.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

WORK = Path(os.environ.get("ARIA_WORK", "/kaggle/working"))
INPUT = Path(os.environ.get("ARIA_INPUT", "/kaggle/input"))
KIT = Path("/tmp/aria_kit/aria_journal")
DATA = Path("/tmp/datasets")
MODELS = Path("/tmp/models")
BASE = MODELS / "Qwen2.5-7B-Instruct"
WHISPER = MODELS / "faster-whisper-large-v3"
OUT = WORK / "journal_out"
TAG = "qwen2.5-7b-ft"
PIP_LLM = ["transformers==5.18.0", "peft==0.21.2", "accelerate==1.15.0"]
PIP_ASR = ["faster-whisper==1.2.1", "ctranslate2==4.8.2", "av==18.1.1", "huggingface_hub", "soundfile", "scipy"]
WIN_DATA = "D:\\voice rag\\datasets"
PARTS = os.environ.get("ARIA_PARTS", "E-A,E-C").split(",")   # 20 Dec: version 2 runs E-A only
T0 = time.time()
SUMMARY = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "parts": {}}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:.0f}s] {msg}", flush=True)


def save():
    SUMMARY["elapsed_s"] = round(time.time() - T0, 1)
    (WORK / "journal_summary.json").write_text(json.dumps(SUMMARY, indent=1))


def sh(cmd, env=None, check=True, capture=False):
    log("$ " + " ".join(map(str, cmd)))
    if capture:
        p = subprocess.run(list(map(str, cmd)), env=env, text=True, capture_output=True)
        print((p.stdout or "")[-3000:], (p.stderr or "")[-3000:] if p.returncode else "", flush=True)
        rc, out = p.returncode, (p.stdout or "") + (p.stderr or "")
    else:
        rc, out = subprocess.run(list(map(str, cmd)), env=env).returncode, ""
    if check and rc:
        raise RuntimeError(f"command failed ({rc}): {' '.join(map(str, cmd))[:200]}")
    return rc, out


def gpu_count():
    out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    return max(1, sum(1 for line in out.splitlines() if line.startswith("GPU ")))


# ------------------------------------------------------------------ inputs
def unpack_kit():
    if (KIT / "scripts" / "ft_infer.py").exists():
        return
    zips = glob.glob(str(INPUT / "**" / "aria_ec_kit*.zip"), recursive=True)
    if zips:
        zipfile.ZipFile(zips[0]).extractall(KIT.parent)
        log(f"kit extracted from {zips[0]}")
        return
    dirs = [Path(p).parents[1] for p in glob.glob(str(INPUT / "**" / "aria_journal" / "lab" / "kaggle_journal.py"),
                                                  recursive=True)]
    if not dirs:
        raise SystemExit("kit not found: add the private dataset with aria_ec_kit.zip as an input")
    shutil.copytree(dirs[0], KIT)
    log(f"kit copied from {dirs[0]}")


def place_audio():
    """Timers/STOP/Svarah/MUSAN/RIR under /tmp/datasets (extracted, or symlinked from an unpacked input)."""
    DATA.mkdir(parents=True, exist_ok=True)
    if (DATA / "timers_and_such").exists():
        return
    zips = glob.glob(str(INPUT / "**" / "aria_ec_audio*.zip"), recursive=True)
    if zips:
        log(f"extracting {zips[0]}")
        zipfile.ZipFile(zips[0]).extractall(DATA.parent)       # the zip holds datasets/...
        return
    found = [Path(p).parent for p in glob.glob(str(INPUT / "**" / "timers_and_such"), recursive=True)]
    if not found:
        raise SystemExit("audio not found: add the private dataset with aria_ec_audio.zip as an input")
    for sub in found[0].iterdir():
        if not (DATA / sub.name).exists():
            (DATA / sub.name).symlink_to(sub, target_is_directory=sub.is_dir())
    log(f"audio linked from {found[0]}")


def merge_previous():
    """Outputs of an earlier version of this notebook (added as input) -> OUT, de-duplicated by clip id."""
    for src in glob.glob(str(INPUT / "**" / "journal_out" / "**" / "*.jsonl"), recursive=True):
        rel = Path(src).as_posix().split("/journal_out/", 1)[1]
        dst = OUT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        rows, seen = [], set()
        for path in [dst, Path(src)]:
            if not path.exists():
                continue
            for line in open(path, encoding="utf-8"):
                try:
                    key = json.loads(line)["id"]
                except (json.JSONDecodeError, KeyError):
                    continue                               # a line cut off when a session was killed
                if "_errors" not in dst.name and key in seen:
                    continue
                seen.add(key)
                rows.append(line if line.endswith("\n") else line + "\n")
        dst.write_text("".join(rows), encoding="utf-8")
        log(f"merged {rel}: {len(rows)} lines")


def count(path):
    if not Path(path).exists():
        return {"n": 0}
    rows = []
    for line in open(path, encoding="utf-8"):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    types = {}
    for r in rows:
        if "type" in r:
            types[r["type"]] = types.get(r["type"], 0) + 1
    secs = [r.get("latency_s", r.get("secs")) for r in rows if r.get("latency_s", r.get("secs")) is not None]
    return {"n": len(rows), **({"types": types} if types else {}),
            "mean_secs_per_item": round(sum(secs) / len(secs), 4) if secs else None}


def versions(mods):
    out = {}
    for m in mods:
        r = subprocess.run([sys.executable, "-c", f"import {m}; print({m}.__version__)"], capture_output=True, text=True)
        out[m] = r.stdout.strip() or ("ERROR " + r.stderr.strip()[-200:])
    out["python"] = sys.version.split()[0]
    out["gpus"] = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ E-A
def part_ea():
    rep = SUMMARY["parts"].setdefault("E-A", {})
    sh([sys.executable, "-m", "pip", "install", "-q", *PIP_LLM])
    # Kaggle ships torchao 0.10.0 and peft 0.21.2 refuses torchao < 0.16 when installed (J4 version 1); unused here
    sh([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    rep["versions"] = versions(["torch", "transformers", "peft", "accelerate"])
    want = json.loads((KIT / "lab" / "model_checksums.json").read_text())["Qwen2.5-7B-Instruct"]
    if not all((BASE / f).exists() for f in want):
        from huggingface_hub import snapshot_download
        log("downloading Qwen/Qwen2.5-7B-Instruct")
        snapshot_download("Qwen/Qwen2.5-7B-Instruct", local_dir=str(BASE),
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"])
    bad = {f: h for f, h in want.items() if sha256(BASE / f) != h}
    if bad:
        raise RuntimeError(f"base model differs from the laptop copy: {sorted(bad)}")
    log("base model OK (SHA-256 of every shard matches the laptop)")
    cmd = [sys.executable, "-u", KIT / "scripts" / "ft_infer.py", "--base", BASE,
           "--adapter", KIT / "models_ft" / TAG / "adapter", "--tag", TAG, "--asr", "large-v3",
           "--batch", "16", "--device-map", "auto", "--sort-length"]
    smoke = Path("/tmp/aria_smoke")
    shutil.rmtree(smoke, ignore_errors=True)
    rc, _ = sh(cmd + ["--sets", "test_all", "--limit", "8", "--out-root", smoke], check=False)
    f = smoke / "tierb" / f"slurp_test_all_{TAG}@large-v3.jsonl"
    if rc or not f.exists():
        raise RuntimeError("E-A smoke test failed (output above)")
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        print("  ", r["id"], r["type"], r.get("intent"), r.get("slots"), "|", r["reason"], flush=True)
    t = time.time()
    rc, _ = sh(cmd + ["--sets", "test_all", "calib_all", "--out-root", OUT / "cache_kaggle"], check=False)
    rep["exit"], rep["run_s"] = rc, round(time.time() - t, 1)
    for s in ("test_all", "calib_all"):
        rep[s] = count(OUT / "cache_kaggle" / "tierb" / f"slurp_{s}_{TAG}@large-v3.jsonl")
    log(f"E-A: {json.dumps(rep)}")


# ------------------------------------------------------------------ E-C
PRECHECK = r'''
import sys, time, traceback, wave
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
wav = str(Path(__file__).with_name("precheck.wav"))
w = wave.open(wav, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
w.writeframes((np.random.default_rng(42).standard_normal(48000) * 3000).astype("int16").tobytes()); w.close()
from aria.asr_whisper import WhisperASR
ok = True
for gpu in range(int(sys.argv[3])):
    try:
        r = WhisperASR(model_size=sys.argv[2], device="cuda", compute_type="float16", device_index=gpu).transcribe(wav, beam_size=5)
        print(f"GPU {gpu}: OK, text={r.text!r}", flush=True)
    except Exception:
        ok = False
        traceback.print_exc()
print("PRECHECK OK" if ok else "PRECHECK FAILED", flush=True)
'''


def lib_env(extra=()):
    env = dict(os.environ)
    dirs = []
    for sp in [str(p) for p in extra] + [p for p in sys.path if p.endswith(("site-packages", "dist-packages"))]:
        dirs += sorted(glob.glob(os.path.join(sp, "nvidia", "*", "lib")))
    env["LD_LIBRARY_PATH"] = ":".join(dirs + [env.get("LD_LIBRARY_PATH", "")])
    return env


def precheck():
    script = Path("/tmp/precheck.py")
    script.write_text(PRECHECK, encoding="utf-8")
    attempts = [("as installed", [], []),
                ("+ CUDA 12 cuBLAS/cuDNN 9 wheels", ["nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*"], [Path("/tmp/nv12")]),
                ("+ CUDA 13 cuBLAS/cuDNN 9 wheels", ["nvidia-cublas", "nvidia-cudnn-cu13"], [Path("/tmp/nv13")])]
    for name, pkgs, extra in attempts:
        if pkgs:
            sh([sys.executable, "-m", "pip", "install", "-q", "--target", extra[0]] + pkgs, check=False)
        env = lib_env(extra)
        _, out = sh([sys.executable, script, KIT, WHISPER, gpu_count()], env=env, check=False, capture=True)
        if "PRECHECK OK" in out:
            log(f"Whisper precheck passed ({name})")
            return env, name
    raise RuntimeError("Whisper does not run on this GPU set-up (tracebacks above)")


def part_ec():
    rep = SUMMARY["parts"].setdefault("E-C", {})
    sh([sys.executable, "-m", "pip", "install", "-q", *PIP_ASR])
    sh([sys.executable, KIT / "lab" / "get_models.py", "--models-dir", MODELS, "--llm", "none"])
    env, fix = precheck()
    rep["library_fix"] = fix
    rep["versions"] = versions(["faster_whisper", "ctranslate2", "av", "soundfile", "scipy"])
    gpus = gpu_count()
    for corpus in ("timers", "stop", "svarah"):
        t = time.time()
        rc, _ = sh([sys.executable, "-u", KIT / "scripts" / "run_asr_gpu.py", "--corpus", corpus, "--model", WHISPER,
                    "--tag", "large-v3", "--workers", "4", "--gpus", gpus, "--audio-from", WIN_DATA,
                    "--audio-to", DATA, "--ext-to", ".flac", "--out-dir", OUT], env=env, check=False)
        rep[corpus] = {"exit": rc, "secs": round(time.time() - t, 1), **count(OUT / "asr_large-v3" / f"{corpus}.jsonl"),
                       "errors": count(OUT / "asr_large-v3" / f"{corpus}_errors.jsonl")["n"]}
        log(f"E-C {corpus}: {rep[corpus]}")
        save()
    t = time.time()
    rc, _ = sh([sys.executable, KIT / "lab" / "get_slurp_audio.py", "--datasets-dir", DATA], check=False)
    rep["slurp_audio"] = {"exit": rc, "secs": round(time.time() - t, 1)}
    if rc:
        raise RuntimeError("SLURP audio download failed: the noise part needs it")
    t = time.time()
    rc, _ = sh([sys.executable, "-u", KIT / "scripts" / "e5_snr.py", "run", "--workers", "4", "--model", WHISPER,
                "--device", "cuda", "--compute", "float16", "--gpus", gpus, "--tag", "large-v3", "--remap-to", DATA,
                "--ext-map", ".wav=.flac", "--out-dir", OUT], env=env, check=False)
    rep["noise"] = {"exit": rc, "secs": round(time.time() - t, 1),
                    **{c: count(OUT / "asr_e5_large-v3" / f"{c}.jsonl")["n"]
                       for c in ("snr20", "snr10", "snr5", "snr0", "rir")},
                    "errors": count(OUT / "asr_e5_large-v3" / "_errors.jsonl")["n"]}
    log(f"E-C noise: {rep['noise']}")


def main():
    sh(["nvidia-smi"], check=False)
    unpack_kit()
    if "E-C" in PARTS:
        place_audio()
    OUT.mkdir(parents=True, exist_ok=True)
    merge_previous()
    for name, fn in (("E-A", part_ea), ("E-C", part_ec)):
        if name not in PARTS:
            continue
        t = time.time()
        try:
            fn()
            SUMMARY["parts"].setdefault(name, {})["status"] = "done"
        except Exception as exc:
            traceback.print_exc()
            SUMMARY["parts"].setdefault(name, {})["status"] = f"FAILED: {type(exc).__name__}: {exc}"
            log(f"{name} FAILED; continuing with the next part")
        SUMMARY["parts"][name]["part_s"] = round(time.time() - t, 1)
        save()
    save()
    log("ALL DONE: " + json.dumps({k: v.get("status") for k, v in SUMMARY["parts"].items()}))


if __name__ == "__main__":
    main()
