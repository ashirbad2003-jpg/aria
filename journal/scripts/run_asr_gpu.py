"""J3/J4: resumable faster-whisper pass on a GPU (large-v3 by default), same settings as Paper 3 otherwise.

    python scripts/run_asr_gpu.py --model "D:/voice rag/models/faster-whisper-large-v3" --tag large-v3 --workers 2
    python scripts/run_asr_gpu.py ... --limit 40            # benchmark: 40 clips, prints clips/hour
    python scripts/run_asr_gpu.py ... --audio-from "D:\\voice rag\\datasets" --audio-to "E:\\datasets"   # lab paths

Settings fixed as in Paper 3 except the model and device: beam 5, word_timestamps=True, vad_filter=False, language en.
Cache: cache/asr_<tag>/<corpus>.jsonl, one line per clip, the same fields as cache/asr/ (id, text, words, avg_lp,
min_lp, p_ns, dur_s, model, secs). Resume = ids already cached are skipped; errors go to <corpus>_errors.jsonl.

Order (SLURP): first the clips Paper 3 transcribed, so every Paper 3 comparison is paired
(test 13,078 -> calib 4,072 -> dev 2,041 -> train 12,074), then J4: the rest of train, calib and dev.
Other corpora (--corpus timers|stop|svarah): the clips Paper 3 transcribed.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_ASR, _TAG = None, None


def _init(model, device, compute, tag, counter=None, gpus=1):
    global _ASR, _TAG
    idx = 0
    if counter is not None and device == "cuda":  # several GPUs: worker k uses GPU k % gpus
        with counter.get_lock():
            idx = counter.value % max(gpus, 1)
            counter.value += 1
    if device == "cuda":
        import torch  # noqa: F401  (Windows: puts torch's cuBLAS/cuDNN DLLs on the search path for CTranslate2)
    from aria.asr_whisper import WhisperASR
    _ASR, _TAG = WhisperASR(model_size=model, device=device, compute_type=compute, device_index=idx), tag


def _work(item):
    cid, path = item
    t0 = time.perf_counter()
    try:
        t = _ASR.transcribe(path, beam_size=5)
    except Exception as exc:
        return cid, None, f"{type(exc).__name__}: {exc}"
    rec = {"id": cid, **t.as_record(), "model": _TAG, "secs": round(time.perf_counter() - t0, 3)}
    return cid, rec, None


def cached(path):
    ids = set()
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                ids.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                pass
    return ids


def ordered_clips(corpus):
    """[(stage, [ids])] in priority order."""
    man = [json.loads(l) for l in open(ROOT / "data" / "manifests" / f"{corpus}.jsonl", encoding="utf-8")]
    p3 = cached(ROOT / "cache" / "asr" / f"{corpus}.jsonl")          # what Paper 3 transcribed (small.en)
    by = {}
    for r in man:
        by.setdefault(r["split"], []).append(r["id"])
    if corpus != "slurp":
        return [(f"{corpus}_paper3", [r["id"] for r in man if r["id"] in p3])]
    st = [(f"{s}_paper3", [i for i in by.get(s, []) if i in p3]) for s in ("test", "calib", "dev", "train")]
    st += [(f"{s}_rest", [i for i in by.get(s, []) if i not in p3]) for s in ("train", "calib", "dev")]
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path("D:/voice rag/models/faster-whisper-large-v3")))
    ap.add_argument("--tag", default="large-v3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute", default="float16", help="float16 (GPU), int8_float16, or int8 (CPU)")
    ap.add_argument("--workers", type=int, default=2, help="model copies (spread over --gpus GPUs)")
    ap.add_argument("--gpus", type=int, default=1, help="number of GPUs to spread the workers over (Kaggle T4 x2: 2)")
    ap.add_argument("--max-minutes", type=float, default=0,
                    help="stop cleanly after this long (0 = no limit); Kaggle sessions end at 12 h")
    ap.add_argument("--corpus", default="slurp")
    ap.add_argument("--stages", nargs="*", help="only these stages (default: all, in order)")
    ap.add_argument("--limit", type=int, default=0, help="benchmark: transcribe this many clips (not cached)")
    ap.add_argument("--max-clips", type=int, default=0, help="stop after this many new clips (0 = no limit)")
    ap.add_argument("--audio-from", default=r"D:\voice rag\datasets")
    ap.add_argument("--audio-to", default=None, help="where the datasets folder is on this PC")
    ap.add_argument("--ext-to", default="", help="E-C: the audio was converted losslessly (e.g. .flac); swap extension")
    ap.add_argument("--out-dir", default="", help="E-C: write cache/asr_<tag> under this folder instead of the kit")
    a = ap.parse_args()
    paths = {}
    for l in open(ROOT / "data" / "manifests" / f"{a.corpus}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        p = r["audio_path"]
        if a.audio_to:
            p = p.replace(a.audio_from, a.audio_to)
            if os.sep == "/":                       # Linux server: manifest paths were written on Windows
                p = p.replace("\\", "/")
        if a.ext_to:
            q = os.path.splitext(p)[0] + a.ext_to
            p = q if os.path.exists(q) or not os.path.exists(p) else p   # files FLAC could not hold stay as they were
        paths[r["id"]] = p
    stages = [s for s in ordered_clips(a.corpus) if not a.stages or s[0] in a.stages]
    out_dir = (Path(a.out_dir) if a.out_dir else ROOT / "cache") / f"asr_{a.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out, err = out_dir / f"{a.corpus}.jsonl", out_dir / f"{a.corpus}_errors.jsonl"
    ctx = get_context("spawn")
    counter = ctx.Value("i", 0)
    deadline = time.time() + a.max_minutes * 60 if a.max_minutes else None
    with ctx.Pool(a.workers, initializer=_init,
                  initargs=(a.model, a.device, a.compute, a.tag, counter, a.gpus)) as pool:
        if a.limit:                                                        # benchmark only
            ids = stages[0][1][:a.limit]
            missing = [i for i in ids if not Path(paths[i]).exists()]
            if missing:
                raise SystemExit(f"audio not found, e.g. {paths[missing[0]]} (set --audio-to)")
            list(pool.imap_unordered(_work, [(i, paths[i]) for i in ids[:a.workers]]))   # warm-up (model load)
            t0 = time.time()
            res = list(pool.imap_unordered(_work, [(i, paths[i]) for i in ids]))
            el = time.time() - t0
            ok = [r for _, r, e in res if r]
            errors = [e for _, r, e in res if e]
            if not ok:                                   # every clip failed: show why instead of a rate
                print(json.dumps({"model": a.tag, "workers": a.workers, "clips": 0, "errors": errors[:3]}, indent=1))
                raise SystemExit("benchmark: every clip failed (errors above)")
            print(json.dumps({"model": a.tag, "workers": a.workers, "device": a.device, "compute": a.compute,
                              "clips": len(ok), "seconds": round(el, 1), "clips_per_hour": round(len(ok) / el * 3600),
                              "errors": errors[:3],
                              "projected_hours": {s: round(len(ids_) / (len(ok) / el) / 3600, 2) for s, ids_ in stages}},
                             indent=1))
            return
        total_new, stopped = 0, False
        for stage, ids in stages:
            if stopped:
                break
            done = cached(out)                   # read once per stage (re-reading it per clip cost ~5.5 h on 2 Dec)
            todo = [i for i in ids if i not in done]
            if a.max_clips:
                todo = todo[:max(a.max_clips - total_new, 0)]
            print(f"{datetime.now():%H:%M:%S} {a.corpus} {stage}: {len(todo)} of {len(ids)} to do", flush=True)
            n, t0 = 0, time.time()
            with open(out, "a", encoding="utf-8") as fo:
                for cid, rec, e in pool.imap_unordered(_work, [(i, paths[i]) for i in todo], chunksize=4):
                    if rec is None:
                        with open(err, "a", encoding="utf-8") as fe:
                            fe.write(json.dumps({"id": cid, "error": e}) + "\n")
                        continue
                    fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fo.flush()
                    n += 1
                    total_new += 1
                    if n % 500 == 0:
                        r = n / (time.time() - t0)
                        print(f"  {n}/{len(todo)}  {r * 3600:.0f} clips/h  eta {(len(todo) - n) / r / 60:.0f} min", flush=True)
                    if deadline and time.time() > deadline:
                        stopped = True
                        break
            if n:
                print(f"  {stage}: {n} new clips in {(time.time() - t0) / 60:.1f} min", flush=True)
        if stopped:
            pool.terminate()
            print(f"{datetime.now():%H:%M:%S} stopped at --max-minutes {a.max_minutes:g}; "
                  f"{total_new} new clips this run; re-run the same command to continue", flush=True)
            return
    print(f"{datetime.now():%H:%M:%S} done; {total_new} new clips this run", flush=True)


if __name__ == "__main__":
    main()
