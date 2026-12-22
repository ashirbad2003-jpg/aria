"""J3/J4: set up run folders that re-run the UNCHANGED Paper 3 feature + router code on other transcripts.

    python scripts/make_asr_runs.py

Each run folder has its own copy of aria/, scripts/, the SLURP manifests, Tier A's D1 (lexicon, schema, risk; built
from gold train text, so it does not depend on the recogniser) and cache/asr/slurp.jsonl = the transcripts of that
run. Scripts resolve ROOT from their own location, so they read and write only inside the run folder; Paper 3 files
and the journal folder's own results are never touched.

  runs/p3check  small.en, Paper 3's clips          -> must reproduce Paper 3's E1 numbers (protocol check)
  runs/lv3_sub  large-v3, the same clips as Paper 3 -> isolates the recogniser change (J3)
  runs/lv3_full large-v3, all 72,394 clips          -> + all train/calib/dev clips (J4); test set unchanged
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
SMALL = ROOT / "cache" / "asr" / "slurp.jsonl"
LARGE = ROOT / "cache" / "asr_large-v3" / "slurp.jsonl"


def ids_of(path):
    return {json.loads(l)["id"] for l in open(path, encoding="utf-8") if l.strip()}


def make(name, src, keep=None):
    run = RUNS / name
    if run.exists():
        raise SystemExit(f"{run} exists: delete it first if a fresh run is intended")
    shutil.copytree(ROOT / "aria", run / "aria", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "scripts", run / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    (run / "data" / "manifests").mkdir(parents=True)
    for f in ("slurp.jsonl", "tierb_sample_slurp.json", "tierb_sample_slurp_calib.json"):
        shutil.copy2(ROOT / "data" / "manifests" / f, run / "data" / "manifests" / f)
    (run / "domains" / "slurp").mkdir(parents=True)
    for f in ("lexicon.json", "schema.json", "risk.json"):
        shutil.copy2(ROOT / "domains" / "slurp" / f, run / "domains" / "slurp" / f)
    (run / "cache" / "asr").mkdir(parents=True)
    n = 0
    with open(run / "cache" / "asr" / "slurp.jsonl", "w", encoding="utf-8", newline="\n") as fo:
        for line in open(src, encoding="utf-8"):
            if line.strip() and (keep is None or json.loads(line)["id"] in keep):
                fo.write(line if line.endswith("\n") else line + "\n")
                n += 1
    print(f"{name}: {n} transcripts from {src.relative_to(ROOT)}")


if __name__ == "__main__":
    p3_ids = ids_of(SMALL)
    make("p3check", SMALL)
    make("lv3_sub", LARGE, keep=p3_ids)
    make("lv3_full", LARGE)
