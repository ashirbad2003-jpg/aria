"""E-C: set up runs/lv3_ec, where the UNCHANGED Paper 3 scripts re-run on the Whisper large-v3 transcripts of
Timers and Such, STOP, Svarah and the noisy SLURP clips (from the Kaggle run aria-journal-ec-run).

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/ec_make_run.py

Inputs: cache_kaggle/journal_out/asr_large-v3/{timers,stop,svarah}.jsonl and
cache_kaggle/journal_out/asr_e5_large-v3/{snr20,snr10,snr5,snr0,rir}.jsonl (the Kaggle output, downloaded).
runs/lv3_ec gets:
  - aria/, scripts/ (current code), the manifests (slurp, timers, stop, svarah, stop_router_split, e5_snr_plan);
  - domains/slurp from runs/lv3_full (the large-v3 SLURP routers R0-R3 + the five R3 seeds), used by the noise
    evaluation (clean-speech routers, not retrained) and by the transfer test;
  - domains/timers and domains/stop from Paper 3's D1 files (lexicon, schema, risk, induced from gold TRAIN text, so
    they do not depend on the recogniser); routers for these corpora are retrained here on large-v3 features;
  - cache/asr/slurp.jsonl + features/seq of SLURP from runs/lv3_full (clean condition, headset reference for Svarah);
  - cache/asr/{timers,stop,svarah}.jsonl = large-v3; cache/asr_e5/<condition>.jsonl = large-v3 noise decodes.
Nothing in runs/lv3_full, the journal folder's results or aria_p3 is written.
Then run (inside runs/lv3_ec): build_features.py timers stop; train_router.py timers; train_router.py stop;
timers_cv.py; save_r3_seeds.py timers/stop (if needed); router_stats.py; e5_snr.py eval; e5_transfer.py;
e3_nested.py; e5_accent.py  (scripts/ec_run_all.sh does this in order and logs each step).
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "lv3_ec"
LV3 = ROOT / "runs" / "lv3_full"
KG = ROOT / "cache_kaggle" / "journal_out"


def main():
    if RUN.exists():
        raise SystemExit(f"{RUN} exists: delete it first if a fresh run is intended")
    need = [KG / "asr_large-v3" / f"{c}.jsonl" for c in ("timers", "stop", "svarah")]
    need += [KG / "asr_e5_large-v3" / f"{c}.jsonl" for c in ("snr20", "snr10", "snr5", "snr0", "rir")]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        raise SystemExit(f"Kaggle output missing: {missing}")
    shutil.copytree(ROOT / "aria", RUN / "aria", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "scripts", RUN / "scripts", ignore=shutil.ignore_patterns("__pycache__", "*.bak*"))
    (RUN / "data" / "manifests").mkdir(parents=True)
    for f in ("slurp.jsonl", "timers.jsonl", "stop.jsonl", "svarah.jsonl", "stop_router_split.json",
              "e5_snr_plan.json", "tierb_sample_slurp.json", "tierb_sample_slurp_calib.json"):
        shutil.copy2(ROOT / "data" / "manifests" / f, RUN / "data" / "manifests" / f)
    shutil.copytree(LV3 / "domains" / "slurp", RUN / "domains" / "slurp")
    for c in ("timers", "stop"):
        (RUN / "domains" / c).mkdir(parents=True)
        for f in sorted((ROOT / "domains" / c).glob("*.json")):
            if not f.name.startswith("router_"):          # routers are retrained here on large-v3 features
                shutil.copy2(f, RUN / "domains" / c / f.name)
    for sub in ("features", "seq", "router_preds"):
        (RUN / "cache" / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy2(LV3 / "cache" / "features" / "slurp.parquet", RUN / "cache" / "features" / "slurp.parquet")
    shutil.copy2(LV3 / "cache" / "seq" / "slurp.npz", RUN / "cache" / "seq" / "slurp.npz")
    for f in (LV3 / "cache" / "router_preds").glob("slurp_*.parquet"):
        shutil.copy2(f, RUN / "cache" / "router_preds" / f.name)
    (RUN / "cache" / "asr").mkdir(parents=True)
    shutil.copy2(LV3 / "cache" / "asr" / "slurp.jsonl", RUN / "cache" / "asr" / "slurp.jsonl")
    counts = {}
    for c in ("timers", "stop", "svarah"):
        rows = [l for l in open(KG / "asr_large-v3" / f"{c}.jsonl", encoding="utf-8") if l.strip()]
        (RUN / "cache" / "asr" / f"{c}.jsonl").write_text("".join(r if r.endswith("\n") else r + "\n" for r in rows),
                                                          encoding="utf-8")
        counts[c] = len(rows)
    (RUN / "cache" / "asr_e5").mkdir(parents=True)
    for c in ("snr20", "snr10", "snr5", "snr0", "rir"):
        shutil.copy2(KG / "asr_e5_large-v3" / f"{c}.jsonl", RUN / "cache" / "asr_e5" / f"{c}.jsonl")
        counts[c] = sum(1 for l in open(KG / "asr_e5_large-v3" / f"{c}.jsonl", encoding="utf-8") if l.strip())
    for sub in ("checks", "E1", "E2", "E3", "E5"):            # build_features writes results/checks without mkdir
        (RUN / "results" / sub).mkdir(parents=True, exist_ok=True)
    print(json.dumps({"run": str(RUN), "transcripts": counts}, indent=1))


if __name__ == "__main__":
    main()
