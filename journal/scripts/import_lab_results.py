"""A5: check and import the Tier B answers produced on the lab PC.

    python scripts/import_lab_results.py [--from "lab_kit/out_returned"] [--dry-run]

Checks, against lab_kit/kit_manifest.json (the laptop's copy):
  1. model digests reported by the lab Ollama == the laptop's (out/digests_lab.json);
  2. frozen prompt/schema/inputs/code SHA-256 on the lab PC == the kit's;
  3. every job file exists, has exactly the expected ids (no missing, no extra, no duplicates),
     the right model/condition in every line, and no ERROR answers.
Only if all pass: copies the job files into cache/tierb/ (an existing file with different
content is kept as <name>.bak_<timestamp>) and the lab metadata into results/tierb/lab/,
then appends a line to results/RUN_LOG.md. The Ollama version is compared and a mismatch
is reported as a warning.
"""
import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "lab_kit"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", default=str(KIT / "out_returned"))
    ap.add_argument("--kit", default=str(KIT), help="kit folder whose kit_manifest.json and inputs define the jobs")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    kit = Path(a.kit)
    src = Path(a.src)
    manifest = json.loads((kit / "kit_manifest.json").read_text(encoding="utf-8"))
    problems, warnings = [], []

    dig = json.loads((src / "digests_lab.json").read_text())
    for m, want in manifest["models"].items():
        got = dig["models"].get(m)
        if got != want["digest"]:
            problems.append(f"model {m}: lab digest {str(got)[:12]} != laptop {want['digest'][:12]}")
    for f, want in manifest["file_sha256"].items():
        got = dig.get("file_sha256", {}).get(f)
        if got != want:
            problems.append(f"file {f}: lab sha256 {str(got)[:12]} != kit {want[:12]}")
    if dig.get("ollama_version") != manifest["ollama_version"]:
        warnings.append(f"Ollama version on the lab PC {dig.get('ollama_version')} != laptop {manifest['ollama_version']}")

    report = []
    for j in manifest["jobs"]:
        want_ids = [json.loads(l)["id"] for l in open(kit / "inputs" / j["inputs"], encoding="utf-8")]
        p = src / "cache" / "tierb" / j["cache_file"]
        if not p.exists():
            problems.append(f"{j['name']}: file {p.name} missing")
            continue
        lines = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        ids = [x["id"] for x in lines]
        missing = set(want_ids) - set(ids)
        extra = set(ids) - set(want_ids)
        dups = len(ids) - len(set(ids))
        wrong = sum(1 for x in lines if x.get("model") != j["model"] or x.get("condition") != j["condition"])
        errors = sum(1 for x in lines if x.get("type") == "ERROR")
        for what, n in (("missing ids", len(missing)), ("extra ids", len(extra)), ("duplicate ids", dups),
                        ("lines with wrong model/condition", wrong), ("ERROR answers", errors)):
            if n:
                problems.append(f"{j['name']}: {n} {what}")
        types = {t: sum(x.get("type") == t for x in lines) for t in ("PLAN", "REFUSE", "CLARIFY", "INVALID")}
        report.append((j, p, len(lines), types))
        print(f"{j['name']:36s} {len(lines)}/{len(want_ids)} lines  {types}")

    for w in warnings:
        print("WARNING:", w)
    if problems:
        print("\nNOT IMPORTED. Problems:")
        for pr in problems:
            print("  -", pr)
        sys.exit(1)
    if a.dry_run:
        print("\nAll checks passed (dry run, nothing copied).")
        return

    dest = ROOT / "cache" / "tierb"
    dest.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for j, p, n, types in report:
        out = dest / j["cache_file"]
        if out.exists() and hashlib.sha256(out.read_bytes()).digest() != hashlib.sha256(p.read_bytes()).digest():
            shutil.copy2(out, out.with_name(out.name + f".bak_{stamp}"))
        shutil.copy2(p, out)
    meta = ROOT / "results" / "tierb" / "lab"
    meta.mkdir(parents=True, exist_ok=True)
    for f in ("env_lab.json", "digests_lab.json", "run_summary.json"):
        if (src / f).exists():
            shutil.copy2(src / f, meta / f)
    env = json.loads((src / "env_lab.json").read_text()) if (src / "env_lab.json").exists() else {}
    with open(ROOT / "results" / "RUN_LOG.md", "a", encoding="utf-8") as fh:
        fh.write(f"\n- {datetime.now():%Y-%m-%d %H:%M} Lab Tier B results imported "
                 f"(scripts/import_lab_results.py): {len(report)} jobs, all ids present, digests and file "
                 f"hashes match. Lab PC: {env.get('cpu')} | RAM {env.get('ram_gb')} GB | GPU {env.get('gpu')} | "
                 f"{env.get('os')} | Ollama {dig.get('ollama_version')}. Warnings: {warnings or 'none'}.\n")
    print("\nImported into cache/tierb/; lab metadata in results/tierb/lab/.")


if __name__ == "__main__":
    main()
