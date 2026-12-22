"""Phase 3 ASR pass: resumable, parallel faster-whisper over the ASR plan.

    python scripts/run_asr.py --workers 2 --threads 6            # the pass
    python scripts/run_asr.py --throughput --n 200               # 1/2/3-worker test

Settings are fixed by the brief: small.en, int8, beam 5, word_timestamps=True,
vad_filter=False. Each worker process loads its own model with `--threads`
CPU threads; the main process is the only writer of the cache.

Cache: cache/asr/<corpus>.jsonl, one line per clip:
    id, text, words, avg_lp, min_lp, p_ns, dur_s, model, secs
Resume: ids already in the cache are skipped. A crash loses at most the
clips in flight. Failed clips go to cache/asr/<corpus>_errors.jsonl and are
retried on the next run.

Stages come from data/manifests/asr_plan.json in order. A stage whose
manifest is not ready yet (ids = null) is skipped for now, a later ready
stage runs meanwhile, and the plan is re-read every minute until every stage
is done. Every PROGRESS_EVERY clips a progress line is appended to
results/RUN_LOG.md.
"""
import argparse
import json
import os
import random
import statistics
import sys
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PLAN = ROOT / "data" / "manifests" / "asr_plan.json"
MANIFESTS = ROOT / "data" / "manifests"
CACHE = ROOT / "cache" / "asr"
RUN_LOG = ROOT / "results" / "RUN_LOG.md"
MODEL = "small.en"
PROGRESS_EVERY = 2500

_ASR = None


def _init_worker(threads, warm_path):
    global _ASR
    os.environ["OMP_NUM_THREADS"] = str(threads)
    from aria.asr_whisper import WhisperASR
    asr = WhisperASR(model_size=MODEL, device="cpu", compute_type="int8", cpu_threads=threads)
    if warm_path:
        asr.transcribe(warm_path)
    _ASR = asr


def _work(item):
    cid, path = item
    t0 = time.perf_counter()
    try:
        t = _ASR.transcribe(path, beam_size=5)
    except Exception as exc:  # corrupt/unreadable audio: report, don't die
        return cid, None, f"{type(exc).__name__}: {exc}", time.perf_counter() - t0
    rec = {"id": cid, **t.as_record()}
    rec["secs"] = round(time.perf_counter() - t0, 3)
    return cid, rec, None, rec["secs"]


def _cached_ids(path):
    ids = set()
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    ids.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    pass  # half-written last line after a crash
    return ids


def _audio_paths(corpus):
    p = MANIFESTS / f"{corpus}.jsonl"
    return {r["id"]: r["audio_path"] for r in map(json.loads, open(p, encoding="utf-8"))}


def _log(line):
    with open(RUN_LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run_pass(a):
    CACHE.mkdir(parents=True, exist_ok=True)
    first = json.loads(PLAN.read_text())[0]
    warm = _audio_paths(first["corpus"])[first["ids"][0]]
    pool = Pool(a.workers, initializer=_init_worker, initargs=(a.threads, warm))
    t_start, n_done, n_since_log, waited = time.time(), 0, 0, 0
    skip = set()  # clips that failed during this run; retried on the next run
    print(f"{datetime.now():%H:%M} pass started: {a.workers} workers x {a.threads} threads", flush=True)
    try:
        while True:
            try:
                plan = json.loads(PLAN.read_text())
            except (json.JSONDecodeError, OSError):
                time.sleep(5)
                continue
            if a.stages:
                plan = [s for s in plan if s["stage"] in a.stages]
            pending, stage = [], None
            for s in plan:
                if s["ids"] is None:
                    pending.append(s["stage"])
                    continue
                done = _cached_ids(CACHE / f"{s['corpus']}.jsonl")
                todo = [i for i in s["ids"] if i not in done and i not in skip]
                if todo:
                    stage = (s, todo)
                    break
            if stage is None:
                if not pending or waited >= a.max_wait_h * 3600:
                    break
                time.sleep(60)
                waited += 60
                continue
            s, todo = stage
            paths = _audio_paths(s["corpus"])
            out = CACHE / f"{s['corpus']}.jsonl"
            err = CACHE / f"{s['corpus']}_errors.jsonl"
            total = len(s["ids"])
            print(f"{datetime.now():%H:%M} stage {s['stage']} {s['corpus']}/{s['split']}: "
                  f"{len(todo)} of {total} to do", flush=True)
            failed_this_run = 0
            with open(out, "a", encoding="utf-8") as fo:
                for cid, rec, error, secs in pool.imap_unordered(
                        _work, [(i, paths[i]) for i in todo], chunksize=1):
                    if rec is None:
                        failed_this_run += 1
                        skip.add(cid)
                        with open(err, "a", encoding="utf-8") as fe:
                            fe.write(json.dumps({"id": cid, "error": error,
                                                 "when": datetime.now().isoformat(timespec="seconds")}) + "\n")
                        continue
                    fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fo.flush()
                    n_done += 1
                    n_since_log += 1
                    if n_since_log >= PROGRESS_EVERY:
                        n_since_log = 0
                        cached = len(_cached_ids(out) & set(s["ids"]))
                        rate = n_done / (time.time() - t_start)
                        _log(f"- {datetime.now():%Y-%m-%d %H:%M} ASR progress: stage {s['stage']} "
                             f"{s['corpus']}/{s['split']} {cached}/{total} clips cached; "
                             f"{n_done} clips this run at {rate * 3600:.0f} clips/h")
            if failed_this_run:
                print(f"  {failed_this_run} clips failed; see {err.name}", flush=True)
            cached = len(_cached_ids(out) & set(s["ids"]))
            _log(f"- {datetime.now():%Y-%m-%d %H:%M} ASR stage {s['stage']} "
                 f"{s['corpus']}/{s['split']} finished this run: {cached}/{total} clips cached, "
                 f"{failed_this_run} failed")
    finally:
        pool.close()
        pool.join()
    el = time.time() - t_start
    print(f"{datetime.now():%H:%M} pass ended: {n_done} clips in {el / 3600:.2f} h", flush=True)


def throughput(a):
    """Same N SLURP clips through 1, 2 and 3 workers (12 CPU threads split
    between them); wall-clock clips/hour after model load and warm-up."""
    from scripts.power_state import power_state
    plan = json.loads(PLAN.read_text())
    ids = [i for s in plan if s["corpus"] == "slurp" for i in s["ids"]]
    rng = random.Random(42)
    pick = rng.sample(ids, a.n + 1)
    paths = _audio_paths("slurp")
    warm, items = paths[pick[0]], [(i, paths[i]) for i in pick[1:]]
    out_dir = ROOT / "cache" / "asr_throughput"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    power = power_state()
    print(f"power {power}", flush=True)
    for workers, threads in [(1, 12), (2, 6), (3, 4)]:
        pool = Pool(workers, initializer=_init_worker, initargs=(threads, warm))
        # make sure every worker has loaded and warmed up before the clock starts
        pool.map(_noop, range(workers * 4), chunksize=1)
        t0 = time.perf_counter()
        recs = [r for _, r, _, _ in pool.imap_unordered(_work, items, chunksize=1)]
        wall = time.perf_counter() - t0
        pool.close()
        pool.join()
        ok = [r for r in recs if r is not None]
        with open(out_dir / f"w{workers}_t{threads}.jsonl", "w", encoding="utf-8") as fh:
            for r in ok:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        per = [r["secs"] for r in ok]
        row = {"workers": workers, "threads_per_worker": threads, "n_clips": len(items),
               "n_ok": len(ok), "wall_s": round(wall, 1),
               "clips_per_hour": round(len(ok) / wall * 3600),
               "wall_s_per_clip": round(wall / len(ok), 3),
               "mean_decode_s_per_clip_per_worker": round(statistics.mean(per), 3),
               "on_ac": power["on_ac"], "ac_power_mode": power["ac_power_mode"],
               "model": MODEL, "compute_type": "int8", "beam": 5, "seed": 42}
        results.append(row)
        print(row, flush=True)
    # do the three configurations produce the same transcripts?
    texts = [{json.loads(l)["id"]: json.loads(l)["text"]
              for l in open(out_dir / f"w{w}_t{t}.jsonl", encoding="utf-8")}
             for w, t in [(1, 12), (2, 6), (3, 4)]]
    same = sum(1 for k in texts[0] if all(t.get(k) == texts[0][k] for t in texts[1:]))
    print(f"identical transcripts across configs: {same}/{len(texts[0])}", flush=True)
    dest = ROOT / "results" / "asr" / "throughput_phase3.json"
    dest.write_text(json.dumps({"written": datetime.now().isoformat(timespec="seconds"),
                                "configs": results, "identical_transcripts": same,
                                "n": len(texts[0])}, indent=2))


def _noop(_):
    time.sleep(0.5)
    return os.getpid()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--stages", type=int, nargs="*")
    ap.add_argument("--max-wait-h", type=float, default=12.0)
    ap.add_argument("--throughput", action="store_true")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    if a.throughput:
        throughput(a)
    else:
        run_pass(a)


if __name__ == "__main__":
    main()
