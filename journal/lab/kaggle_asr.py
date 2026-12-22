"""J3/J4 on Kaggle (free GPU, 2 x T4): Whisper large-v3 over SLURP, one Kaggle session at a time.

Run from the notebook lab/kaggle_asr.ipynb (Kaggle: GPU T4 x2, Internet on), or directly:
    python /kaggle/working/aria_journal/lab/kaggle_asr.py

Each session (Kaggle stops a session after 12 h):
 1. finds the kit (Kaggle input dataset with aria_journal/ or aria_lab_kit_cloud.zip) and copies it to
    /kaggle/working/aria_journal, so the transcripts land in the notebook output;
 2. merges transcripts from earlier sessions (any /kaggle/input/**/cache/asr_large-v3/*.jsonl, e.g. the previous
    version of this notebook added as input), de-duplicated by clip id;
 3. installs faster-whisper, downloads Whisper large-v3 (checksummed) and SLURP audio (md5-checked) into /tmp,
    never into /kaggle/working (SLURP is CC BY-NC: it must not end up in a saved output);
 4. first session only: benchmark 2 vs 4 workers on 60 test clips (results/kaggle_bench.json);
 5. transcribes in Paper 3 order (test -> calib -> dev -> train -> rest) until the session budget is used,
    stopping cleanly; then writes results/kaggle_progress.json.
Measured numbers only. Settings as in Paper 3 except the model and the device (beam 5, word timestamps, no VAD).
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

T_START = float(os.environ.get("ARIA_T_START", time.time()))
SESSION_HOURS = float(os.environ.get("ARIA_SESSION_HOURS", "11.5"))   # Kaggle kills the session at 12 h
WORK = Path(os.environ.get("ARIA_WORK", "/kaggle/working"))
INPUT = Path(os.environ.get("ARIA_INPUT", "/kaggle/input"))
TMP = Path(os.environ.get("ARIA_TMP", "/tmp/aria"))
KIT = WORK / "aria_journal"
TAG = "large-v3"
# av pinned: Kaggle's preinstalled PyAV rejects faster-whisper 1.2.1's av.open(metadata_errors=...) (session 2,
# 1 Dec). 18.1.1 = the laptop's 18.1.0 plus the fix PyPI yanked 18.1.0 for (double free on custom channel layouts).
PIP = ["faster-whisper==1.2.1", "ctranslate2==4.8.2", "av==18.1.1", "huggingface_hub"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd, env=None, check=True, stream=False):
    """Run a command. stream=True shows its output live (long jobs); otherwise returns (rc, stdout, stderr)."""
    log("$ " + " ".join(map(str, cmd)))
    if stream:
        rc, out, err = subprocess.run(list(map(str, cmd)), env=env).returncode, "", ""
    else:
        p = subprocess.run(list(map(str, cmd)), env=env, text=True, capture_output=True)
        rc, out, err = p.returncode, p.stdout or "", p.stderr or ""
        print(out[-3000:], err[-3000:] if rc else "", flush=True)
    if check and rc:
        raise SystemExit(f"command failed ({rc}): see the output above and send it to Claude")
    return rc, out, err


def find_kit():
    if (KIT / "scripts" / "run_asr_gpu.py").exists():
        log(f"kit already in {KIT}")
        return
    for z in INPUT.rglob("aria_lab_kit*.zip"):              # the kit dataset, if Kaggle kept the zip
        zipfile.ZipFile(z).extractall(WORK)
        log(f"kit extracted from {z}")
        return
    dirs = [d.parents[1] for d in INPUT.rglob("run_asr_gpu.py") if d.parents[1].name == "aria_journal"]
    dirs.sort(key=lambda d: (d / "cache" / f"asr_{TAG}").exists())   # the kit dataset before an earlier output
    if dirs:
        shutil.copytree(dirs[0], KIT, ignore=shutil.ignore_patterns(f"asr_{TAG}"))
        log(f"kit copied from {dirs[0]}")
        return
    raise SystemExit("kit not found: add the private dataset with aria_lab_kit_cloud.zip as notebook input")


def read_rows(path):
    for line in open(path, encoding="utf-8"):
        try:
            yield json.loads(line)["id"], line if line.endswith("\n") else line + "\n"
        except (json.JSONDecodeError, KeyError):
            continue                             # a line cut off when a session was killed


def merge_previous():
    out_dir = KIT / "cache" / f"asr_{TAG}"
    out_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    for name in ("slurp.jsonl", "slurp_errors.jsonl"):
        own = out_dir / name
        sources = ([own] if own.exists() else []) + \
            [Path(p) for p in glob.glob(str(INPUT / "**" / "cache" / f"asr_{TAG}" / name), recursive=True)]
        rows, seen = [], set()
        for src in sources:
            for cid, line in read_rows(src):
                if name == "slurp.jsonl":
                    if cid in seen:
                        continue
                    seen.add(cid)
                elif cid in done or line in seen:   # transcribed later, or the same error line again
                    continue
                else:
                    seen.add(line)
                rows.append(line)
        if name == "slurp.jsonl":
            done = seen
        own.write_text("".join(rows), encoding="utf-8")
        log(f"{name}: {len(rows)} lines after merging {len(sources)} file(s)")


def lib_env(extra=()):
    """CTranslate2 loads cuBLAS + cuDNN at first use; point it at every NVIDIA lib folder pip installed
    (CUDA 12 layout nvidia/<lib>/lib and CUDA 13 layout nvidia/cu13/lib), extra --target folders first."""
    env = dict(os.environ)
    dirs = []
    for sp in [str(p) for p in extra] + [p for p in sys.path if p.endswith(("site-packages", "dist-packages"))]:
        dirs += sorted(glob.glob(os.path.join(sp, "nvidia", "*", "lib")))
    env["LD_LIBRARY_PATH"] = ":".join(dirs + [env.get("LD_LIBRARY_PATH", "")])
    return env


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
        t0 = time.time()
        r = WhisperASR(model_size=sys.argv[2], device="cuda", compute_type="float16", device_index=gpu).transcribe(wav, beam_size=5)
        print(f"GPU {gpu}: OK in {time.time() - t0:.1f} s, text={r.text!r}", flush=True)
    except Exception:
        ok = False
        print(f"GPU {gpu}: FAILED", flush=True)
        traceback.print_exc()
print("PRECHECK OK" if ok else "PRECHECK FAILED", flush=True)
'''


def precheck():
    """Whisper large-v3 on a generated 3 s clip on every GPU, before the 13-min audio download.
    Tries the library fixes in turn; returns the environment that works, or stops the session early."""
    script = TMP / "precheck.py"
    script.write_text(PRECHECK, encoding="utf-8")
    model = TMP / "models" / "faster-whisper-large-v3"
    attempts = [("as installed", [], []),
                ("+ CUDA 12 cuBLAS/cuDNN 9 wheels", ["nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*"], [TMP / "nv12"]),
                ("+ CUDA 13 cuBLAS/cuDNN 9 wheels", ["nvidia-cublas", "nvidia-cudnn-cu13"], [TMP / "nv13"])]
    for name, pkgs, extra in attempts:
        if pkgs:
            sh([sys.executable, "-m", "pip", "install", "-q", "--target", extra[0]] + pkgs, check=False)
        env = lib_env(extra)
        _, out, err = sh([sys.executable, script, KIT, model, gpu_count()], env=env, check=False)
        print(err[-6000:], flush=True)
        if "PRECHECK OK" in out:
            log(f"precheck passed ({name})")
            return env, name
        log(f"precheck failed ({name})")
    raise SystemExit("Whisper does not run on this GPU set-up (tracebacks above): send Claude this log. "
                     "Stopped before the audio download to save GPU quota.")


def gpu_count():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        raise SystemExit("no GPU: set the notebook accelerator to 'GPU T4 x2'")
    return max(1, sum(1 for line in out.splitlines() if line.startswith("GPU ")))


def asr_cmd(workers, extra):
    return [sys.executable, KIT / "scripts" / "run_asr_gpu.py", "--model", TMP / "models" / "faster-whisper-large-v3",
            "--tag", TAG, "--workers", workers, "--gpus", gpu_count(), "--audio-to", TMP / "datasets"] + extra


def bench(env):
    """60 test clips (not cached) with 2 and with 4 workers: the JSON report run_asr_gpu.py prints on stdout."""
    res = {}
    for w in (2, 4):
        _, out, err = sh(asr_cmd(w, ["--limit", "60"]), env=env, check=False)
        try:
            res[str(w)] = json.loads(out[out.index("{"):out.rindex("}") + 1])
        except ValueError:
            res[str(w)] = {"error": (err or out)[-1500:]}
    return res


def speeds(b):
    return {int(w): v["clips_per_hour"] for w, v in b.items() if w.isdigit() and "clips_per_hour" in v}


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    sh(["nvidia-smi"], check=False)
    find_kit()
    os.chdir(KIT)
    merge_previous()
    sh([sys.executable, "-m", "pip", "install", "-q"] + PIP)
    sh([sys.executable, KIT / "lab" / "get_models.py", "--models-dir", TMP / "models", "--llm", "none"])
    env, fix = precheck()
    sh([sys.executable, KIT / "lab" / "get_slurp_audio.py", "--datasets-dir", TMP / "datasets"])
    (KIT / "results").mkdir(exist_ok=True)
    bench_file = KIT / "results" / "kaggle_bench.json"
    if bench_file.exists():
        b = json.loads(bench_file.read_text())
    else:
        b = bench(env)
        from importlib.metadata import version
        b["env"] = {"python": sys.version.split()[0], "gpus": sh(["nvidia-smi", "-L"], check=False)[1].strip(),
                    "library_fix": fix, **{k: version(k) for k in ("faster-whisper", "ctranslate2", "av")}}
        if speeds(b):                            # keep a failed benchmark out of the output, so it reruns
            bench_file.write_text(json.dumps(b, indent=1))
    ok = speeds(b)
    if not ok:
        print(json.dumps(b, indent=1), flush=True)
        raise SystemExit("ASR benchmark failed for every setting (errors above): send Claude this log")
    workers = max(ok, key=lambda w: ok[w])
    log(f"benchmark clips/hour by workers: {ok} -> using {workers} workers")
    left_min = (T_START + SESSION_HOURS * 3600 - time.time()) / 60 - 10   # 10 min for the summary + output save
    if left_min < 15:
        log(f"only {left_min:.0f} min left in this session; skipping the run")
    else:
        sh(asr_cmd(workers, ["--max-minutes", f"{left_min:.0f}"]), env=env, check=False, stream=True)
    progress()


def progress():
    sys.path.insert(0, str(KIT / "scripts"))
    from run_asr_gpu import cached, ordered_clips  # type: ignore  # noqa: E402
    done = cached(KIT / "cache" / f"asr_{TAG}" / "slurp.jsonl")
    stages = {s: {"done": sum(i in done for i in ids), "total": len(ids)} for s, ids in ordered_clips("slurp")}
    rep = {"updated": time.strftime("%Y-%m-%d %H:%M"), "stages": stages,
           "all": {"done": sum(v["done"] for v in stages.values()), "total": sum(v["total"] for v in stages.values())}}
    (KIT / "results" / "kaggle_progress.json").write_text(json.dumps(rep, indent=1))
    log("progress:\n" + json.dumps(rep, indent=1))
    if rep["all"]["done"] < rep["all"]["total"]:
        log("NOT FINISHED: in the notebook's Output, check the run finished; next session: new version with this "
            "notebook's output added as input (see lab/RUNBOOK_CLOUD.md)")
    else:
        log("ALL SLURP CLIPS TRANSCRIBED: download the output and tell Claude")


if __name__ == "__main__":
    main()
