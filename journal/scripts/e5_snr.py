"""E5a: robustness to noise and reverberation, router NOT retrained.

    python scripts/e5_snr.py prepare          # pick 1,000 SLURP test clips + noise/RIR per clip
    python scripts/e5_snr.py run              # ASR on the corrupted audio (resumable)
    python scripts/e5_snr.py eval             # WER + routing metrics per condition

Conditions: MUSAN noise at SNR 20 / 10 / 5 / 0 dB, and one reverberation condition
(a real RIR from RIRS_NOISES/real_rirs_isotropic_noises, no added noise). The clean
condition is the clips' existing Phase 3 transcript.

Corrupted audio is built in memory and never written to disk (Ashirbad, 2026-09-25).
Every choice (clip sample, noise file, offset, RIR) is fixed by seed 42 and stored in
data/manifests/e5_snr_plan.json, so a re-run rebuilds identical audio.

Mixing: SNR is relative to the mean power of the whole clip; a noise segment
of the clip's length starts at a seeded offset (looped if the noise is shorter);
the mixture is scaled down only if it would clip. Reverb: the clip is convolved
with the RIR (first channel), cut to the clip length, and rescaled to the clip's
original RMS.

ASR: small.en, int8, beam 5, word timestamps, no VAD, 3 workers x 4 threads, the
same configuration as the main pass. Cache: cache/asr_e5/<condition>.jsonl.
Journal (E-C, 20 Dec): `run --model <large-v3 dir> --device cuda --compute float16 --gpus 2 --tag large-v3
--remap-to <datasets dir> --ext-map .wav=.flac --out-dir <dir>` runs the same plan with Whisper large-v3 on a GPU;
the plan's Windows paths are remapped at load time, the mixing is unchanged and still happens in memory.
Cache: <out-dir>/asr_e5_large-v3/<condition>.jsonl.

Eval: Tier A (SLURP D1, unchanged) parses each transcript, features are rebuilt,
and the SLURP routers R0-R3 (bundles from domains/slurp, trained on clean speech)
score them with their clean-calibration isotonic and tau (c_sf = 5).
Writes results/E5/snr.csv.
"""
import argparse
import csv
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PLAN = ROOT / "data" / "manifests" / "e5_snr_plan.json"
CACHE = ROOT / "cache" / "asr_e5"
MUSAN = Path(r"D:\voice rag\datasets\musan\musan\noise")
RIRS = Path(r"D:\voice rag\datasets\rirs_noises\RIRS_NOISES\real_rirs_isotropic_noises")
SNRS = [20, 10, 5, 0]
CONDITIONS = [f"snr{s}" for s in SNRS] + ["rir"]
SEED = 42
N_CLIPS = 1000


def prepare():
    rows = [json.loads(l) for l in open(ROOT / "data" / "manifests" / "slurp.jsonl", encoding="utf-8")
            if '"split": "test"' in l]
    rng = random.Random(SEED)
    clips = sorted(rng.sample(rows, N_CLIPS), key=lambda r: r["id"])
    noises = sorted(str(p) for p in MUSAN.rglob("*.wav"))
    rirs = sorted(str(p) for p in RIRS.glob("*rir*.wav"))
    import soundfile as sf
    ndur = {p: sf.info(p).duration for p in noises}
    plan = []
    for r in clips:
        entry = {"id": r["id"], "audio_path": r["audio_path"], "device": r["device"]}
        for s in SNRS:
            n = rng.choice(noises)
            entry[f"snr{s}"] = {"noise": n, "offset_s": round(rng.uniform(0, max(ndur[n] - 1.0, 0.0)), 3)}
        entry["rir"] = {"rir": rng.choice(rirs)}
        plan.append(entry)
    PLAN.write_text(json.dumps({"seed": SEED, "conditions": CONDITIONS, "clips": plan}, indent=1))
    hs = sum(p["device"] == "headset" for p in plan)
    print(f"{len(plan)} clips ({hs} headset, {len(plan) - hs} far-field); {len(noises)} noise files; "
          f"{len(rirs)} RIRs -> {PLAN}")


def corrupt(entry, cond):
    import soundfile as sf
    x, sr = sf.read(entry["audio_path"], dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x[:, 0]
    assert sr == 16000, sr
    if cond == "rir":
        from scipy.signal import fftconvolve
        h, hsr = sf.read(entry["rir"]["rir"], dtype="float32", always_2d=True)
        assert hsr == 16000, hsr
        h = h[:, 0]
        y = fftconvolve(x, h)[: len(x)].astype(np.float32)
        rx, ry = np.sqrt(np.mean(x ** 2)) + 1e-9, np.sqrt(np.mean(y ** 2)) + 1e-9
        y *= rx / ry
    else:
        snr = float(cond[3:])
        spec = entry[cond]
        n, nsr = sf.read(spec["noise"], dtype="float32", always_2d=True)
        assert nsr == 16000, nsr
        n = n[:, 0]
        start = int(spec["offset_s"] * 16000) % max(len(n), 1)
        need = len(x)
        seg = np.concatenate([n[start:], np.tile(n, need // max(len(n), 1) + 2)])[:need]
        px, pn = np.mean(x ** 2) + 1e-12, np.mean(seg ** 2) + 1e-12
        y = x + seg * np.sqrt(px / (pn * 10 ** (snr / 10)))
    peak = np.max(np.abs(y))
    if peak > 0.999:
        y = y * (0.999 / peak)
    return y.astype(np.float32)


_ASR = None


def _init(threads, model="small.en", device="cpu", compute="int8", counter=None, gpus=1):
    global _ASR
    idx = 0
    if counter is not None and device == "cuda":      # several GPUs: worker k uses GPU k % gpus
        with counter.get_lock():
            idx = counter.value % max(gpus, 1)
            counter.value += 1
    from aria.asr_whisper import WhisperASR
    kw = {"cpu_threads": threads} if device == "cpu" else {"device_index": idx}
    _ASR = WhisperASR(model_size=model, device=device, compute_type=compute, **kw)


def remap_plan(plan, remap_from, remap_to, ext_map):
    """Plan paths were written on Windows (D:\\voice rag\\datasets\\...); point them at another datasets folder."""
    src, dst = ext_map.split("=") if ext_map else ("", "")

    def fix(p, swap_ext):
        p = p.replace(remap_from, remap_to).replace("\\", "/")
        if swap_ext and src and p.endswith(src):
            q = p[: -len(src)] + dst
            p = q if Path(q).exists() or not Path(p).exists() else p   # files FLAC could not hold stay .wav
        return p
    for e in plan:
        e["audio_path"] = fix(e["audio_path"], False)          # SLURP audio is FLAC already
        for c in SNRS:
            e[f"snr{c}"]["noise"] = fix(e[f"snr{c}"]["noise"], True)
        e["rir"]["rir"] = fix(e["rir"]["rir"], True)
    return plan


def _work(job):
    entry, cond = job
    t0 = time.perf_counter()
    try:
        t = _ASR.transcribe(corrupt(entry, cond), beam_size=5)
    except Exception as exc:
        return cond, entry["id"], None, f"{type(exc).__name__}: {exc}"
    rec = {"id": entry["id"], "condition": cond, **t.as_record(), "secs": round(time.perf_counter() - t0, 3)}
    return cond, entry["id"], rec, None


def run(workers, threads, model="small.en", device="cpu", compute="int8", gpus=1, tag="", remap_to="", ext_map="",
        out_dir="", remap_from=r"D:\voice rag\datasets"):
    global CACHE
    plan = json.loads(PLAN.read_text())["clips"]
    if remap_to:
        plan = remap_plan(plan, remap_from, remap_to, ext_map)
    if tag:
        CACHE = (Path(out_dir) if out_dir else ROOT / "cache") / f"asr_e5_{tag}"
    CACHE.mkdir(parents=True, exist_ok=True)
    done = {}
    for c in CONDITIONS:
        p = CACHE / f"{c}.jsonl"
        done[c] = set()
        if p.exists():
            for l in open(p, encoding="utf-8"):
                try:
                    done[c].add(json.loads(l)["id"])
                except json.JSONDecodeError:
                    pass
    jobs = [(e, c) for c in CONDITIONS for e in plan if e["id"] not in done[c]]
    print(f"{len(jobs)} decodes to do", flush=True)
    fhs = {c: open(CACHE / f"{c}.jsonl", "a", encoding="utf-8") for c in CONDITIONS}
    t0, n = time.time(), 0
    from multiprocessing import get_context
    ctx = get_context("spawn")
    counter = ctx.Value("i", 0)
    with ctx.Pool(workers, initializer=_init, initargs=(threads, model, device, compute, counter, gpus)) as pool:
        for cond, cid, rec, err in pool.imap_unordered(_work, jobs, chunksize=1):
            if rec is None:
                with open(CACHE / "_errors.jsonl", "a", encoding="utf-8") as fe:
                    fe.write(json.dumps({"id": cid, "condition": cond, "error": err}) + "\n")
                continue
            fhs[cond].write(json.dumps(rec, ensure_ascii=False) + "\n")
            fhs[cond].flush()
            n += 1
            if n % 500 == 0:
                print(f"  {n}/{len(jobs)} ({n / (time.time() - t0) * 3600:.0f}/h)", flush=True)
    for fh in fhs.values():
        fh.close()
    print(f"done: {n} decodes in {(time.time() - t0) / 3600:.2f} h", flush=True)


def evaluate():
    import jiwer
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from aria.features import clip_features
    from aria.normalise import normalise
    from aria.router_p3 import RouterBundle, ece, routing_rates
    from aria.tier_a import TierA, outcome

    plan = json.loads(PLAN.read_text())["clips"]
    ids = [e["id"] for e in plan]
    man = {r["id"]: r for r in map(json.loads, open(ROOT / "data" / "manifests" / "slurp.jsonl", encoding="utf-8"))
           if r["id"] in set(ids)}
    risk = json.loads((ROOT / "domains" / "slurp" / "risk.json").read_text())["classes"]
    tier = TierA.load(ROOT / "domains" / "slurp")
    clean = {}
    for l in open(ROOT / "cache" / "asr" / "slurp.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d["id"] in man:
            clean[d["id"]] = d
    sources = {"clean": clean}
    for c in CONDITIONS:
        p = CACHE / f"{c}.jsonl"
        sources[c] = {d["id"]: d for d in map(json.loads, open(p, encoding="utf-8"))} if p.exists() else {}
    # R3 = mean over its 5 seed bundles (B3); saved by scripts/save_r3_seeds.py
    bundles = {m: [RouterBundle(ROOT / "domains" / "slurp" / f"router_{m}.json")] for m in ("R0", "R1", "R2")}
    bundles["R3"] = [RouterBundle(ROOT / "domains" / "slurp" / f"router_R3_s{sd}.json") for sd in range(42, 47)]
    out = []
    for cond, recs in sources.items():
        if len(recs) < len(ids):
            print(f"{cond}: only {len(recs)}/{len(ids)} decoded, skipped")
            continue
        rows, seqs, refs, hyps = [], [], [], []
        for cid in ids:
            a, m = recs[cid], man[cid]
            refs.append(normalise(m["gold_text"]))
            hyps.append(normalise(a["text"]))
            p = tier.parse(a["text"])
            o = outcome(p, m["gold_intent"], m["gold_entities"])
            f, X, _ = clip_features(a, p)
            gate = int(bool(a["text"].strip()) and a["p_ns"] < 0.8)
            rows.append({**f, **o, "gate_pass": gate, "risk": risk.get(p.intent, "write"),
                         "device": m["device"]})
            seqs.append(X)
        df = pd.DataFrame(rows)
        wer = jiwer.process_words(refs, hyps).wer
        pop = (df.no_parse == 0) & (df.gate_pass == 1)
        for name, blist in bundles.items():
            per = []
            for b in blist:
                F = df.loc[pop, b.features].to_numpy()
                sq = [s_ for s_, k in zip(seqs, pop) if k] if name == "R3" else None
                raw = b.raw(F, sq)
                s = b.calibrated(raw)
                y = df.loc[pop, "y_exec"].to_numpy()
                t = b.tau()
                tau_clip = df.loc[pop, "risk"].map({"read": t["read"], "write": t["write"]}).to_numpy(float)
                rr = routing_rates(s, y, tau_clip)
                per.append({"auc": roc_auc_score(y, raw) if 0 < y.mean() < 1 else np.nan, "ece": ece(s, y),
                            "mean_score": float(s.mean()), **rr})
            avg = {k: float(np.mean([q[k] for q in per])) for k in per[0]}
            out.append({"condition": cond, "model": name, "n_seeds": len(per), "n_clips": len(df), "wer": round(wer, 4),
                        "gate_fail_rate": round(1 - df.gate_pass.mean(), 4),
                        "no_parse_rate": round(df.no_parse.mean(), 4),
                        "y_exec_all": round(df.y_exec.mean(), 4), "n_routed": int(pop.sum()),
                        "y_exec_routed": round(float(df.loc[pop, "y_exec"].mean()), 4),
                        "auc": round(avg["auc"], 4), "auc_seed_std": round(float(np.std([q["auc"] for q in per])), 4),
                        "ece": round(avg["ece"], 4), "mean_score": round(avg["mean_score"], 4),
                        **{f"risk_{k}": round(avg[k], 4) for k in ("escalation_rate", "silent_failure_rate",
                                                                    "false_escalation_rate")},
                        "mean_avg_lp": round(df.avg_lp.mean(), 4), "mean_min_lp": round(df.min_lp.mean(), 4),
                        "mean_p_ns": round(df.p_ns.mean(), 4)})
        print(cond, "WER", round(wer, 4), {r["model"]: r["auc"] for r in out if r["condition"] == cond})
    dest = ROOT / "results" / "E5" / "snr.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("wrote", dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run", "eval"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--model", default="small.en")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compute", default="int8")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--tag", default="", help="E-C: cache under asr_e5_<tag> (empty = Paper 3's cache/asr_e5)")
    ap.add_argument("--remap-to", default="", help="E-C: datasets folder on this machine")
    ap.add_argument("--ext-map", default="", help="E-C: e.g. .wav=.flac for losslessly converted noise/RIR files")
    ap.add_argument("--out-dir", default="")
    a = ap.parse_args()
    {"prepare": prepare,
     "run": lambda: run(a.workers, a.threads, a.model, a.device, a.compute, a.gpus, a.tag, a.remap_to, a.ext_map,
                        a.out_dir),
     "eval": evaluate}[a.cmd]()
