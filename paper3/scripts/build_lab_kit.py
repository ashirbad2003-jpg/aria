"""A4: build lab_kit/ for the Tier B run on the college lab PC.

    python scripts/build_lab_kit.py [--no-models]

Needs: frozen prompt (domains/slurp/tierb_prompt.json, PROMPT_VERSION in tierb.py) and the
600-clip test sample (data/manifests/tierb_sample_slurp.json from `tierb.py sample`).
Writes lab_kit/{aria/, frozen/, inputs/, ollama_models/, kit_manifest.json, README_LAB.txt}
(run_lab.py is kept as is).
"""
import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import tierb  # noqa: E402

KIT = ROOT / "lab_kit"
MODELS = ["qwen2.5:3b-instruct", "qwen2.5:7b-instruct"]
OLLAMA_MODELS = Path.home() / ".ollama" / "models"
OLLAMA_VERSION = "0.34.4"
OLLAMA_ZIP = "https://github.com/ollama/ollama/releases/download/v0.34.4/ollama-windows-amd64.zip"
CORPUS = "slurp"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-models", action="store_true")
    a = ap.parse_args()
    for d in ("aria", "frozen", "inputs"):
        (KIT / d).mkdir(parents=True, exist_ok=True)

    # code: the Tier B module (+ the HR intents module it imports)
    for f in ("__init__.py", "intents.py", "tier_b_local.py"):
        shutil.copy2(ROOT / "aria" / f, KIT / "aria" / f)

    # frozen prompt + schema per condition
    version = tierb.PROMPT_VERSION[CORPUS]
    files = {}
    for cond in ("main", "noclarify"):
        tb, ps = tierb.make_tierb(CORPUS, MODELS[0], condition=cond)
        (KIT / "frozen" / f"prompt_{cond}.txt").write_text(tb.system, encoding="utf-8")
        (KIT / "frozen" / f"plan_schema_{cond}.json").write_text(json.dumps(ps, ensure_ascii=False), encoding="utf-8")
    frozen = json.loads((ROOT / "domains" / CORPUS / "tierb_prompt.json").read_text(encoding="utf-8"))
    for cond in ("main", "noclarify"):
        got = hashlib.sha256((KIT / "frozen" / f"prompt_{cond}.txt").read_text(encoding="utf-8").encode()).hexdigest()
        assert got == frozen["conditions"][cond]["prompt_sha256"], f"prompt {cond} differs from the frozen record"

    # inputs: text only (ids, ASR transcripts, gold)
    sample = json.loads((ROOT / "data" / "manifests" / f"tierb_sample_{CORPUS}.json").read_text())
    feats = {r["id"]: r for r in map(json.loads, open(ROOT / "cache" / "asr" / f"{CORPUS}.jsonl", encoding="utf-8"))}
    man = {r["id"]: r for r in map(json.loads, open(ROOT / "data" / "manifests" / f"{CORPUS}.jsonl", encoding="utf-8"))}

    def write_inputs(name, ids):
        with open(KIT / "inputs" / name, "w", encoding="utf-8") as fh:
            for i in ids:
                m = man[i]
                fh.write(json.dumps({"id": i, "asr_text": feats[i]["text"], "gold_text": m["gold_text"],
                                     "gold_intent": m["gold_intent"], "gold_entities": m["gold_entities"]},
                                    ensure_ascii=False) + "\n")
    write_inputs(f"{CORPUS}_test_sample{len(sample['ids'])}.jsonl", sample["ids"])
    write_inputs(f"{CORPUS}_test_ablation{len(sample['ablation_ids'])}.jsonl", sample["ablation_ids"])

    # jobs: both models x (main 600, noclarify 200, unconstrained 200)
    jobs = []
    for m in MODELS:
        tag = m.replace(":", "-")
        jobs += [
            {"name": f"{m} main", "model": m, "condition": "main", "constrained": True,
             "prompt": "prompt_main.txt", "plan_schema": "plan_schema_main.json",
             "inputs": f"{CORPUS}_test_sample{len(sample['ids'])}.jsonl", "n": len(sample["ids"]),
             "cache_file": f"{CORPUS}_{tag}.jsonl"},
            {"name": f"{m} noclarify", "model": m, "condition": "noclarify", "constrained": True,
             "prompt": "prompt_noclarify.txt", "plan_schema": "plan_schema_noclarify.json",
             "inputs": f"{CORPUS}_test_ablation{len(sample['ablation_ids'])}.jsonl", "n": len(sample["ablation_ids"]),
             "cache_file": f"{CORPUS}_{tag}_noclarify.jsonl"},
            {"name": f"{m} unconstrained", "model": m, "condition": "unconstrained", "constrained": False,
             "prompt": "prompt_main.txt", "plan_schema": "plan_schema_main.json",
             "inputs": f"{CORPUS}_test_ablation{len(sample['ablation_ids'])}.jsonl", "n": len(sample["ablation_ids"]),
             "cache_file": f"{CORPUS}_{tag}_unconstrained.jsonl"}]

    # models: exactly the files each manifest names
    models = {}
    mdir = KIT / "ollama_models"
    for m in MODELS:
        name, tag = m.split(":")
        mf = OLLAMA_MODELS / "manifests" / "registry.ollama.ai" / "library" / name / tag
        blob = json.loads(mf.read_text())
        digests = [blob["config"]["digest"]] + [l["digest"] for l in blob["layers"]]
        models[m] = {"digest": sha(mf), "id": sha(mf)[:12], "blobs": digests,
                     "bytes": sum(l["size"] for l in blob["layers"]) + blob["config"]["size"]}
        if not a.no_models:
            dst = mdir / "manifests" / "registry.ollama.ai" / "library" / name / tag
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(mf, dst)
            for d in digests:
                src = OLLAMA_MODELS / "blobs" / d.replace(":", "-")
                out = mdir / "blobs" / d.replace(":", "-")
                out.parent.mkdir(parents=True, exist_ok=True)
                if not out.exists() or out.stat().st_size != src.stat().st_size:
                    shutil.copy2(src, out)
                    print(f"  copied {src.name} ({src.stat().st_size / 2**30:.2f} GiB)", flush=True)

    checked = [f"frozen/{p.name}" for p in sorted((KIT / "frozen").glob("*"))] + \
              [f"inputs/{p.name}" for p in sorted((KIT / "inputs").glob("*"))] + ["aria/tier_b_local.py"]
    manifest = {"built": datetime.now().isoformat(timespec="seconds"), "corpus": CORPUS,
                "prompt_version": version, "ollama_version": OLLAMA_VERSION, "ollama_zip": OLLAMA_ZIP,
                "options": {"temperature": 0, "seed": 42}, "models": models, "jobs": jobs,
                "file_sha256": {f: sha(KIT / f) for f in checked},
                "sample": {"router_for_strata": sample["router"], "seed": sample["seed"],
                           "n": len(sample["ids"]), "n_ablation": len(sample["ablation_ids"])}}
    (KIT / "kit_manifest.json").write_text(json.dumps(manifest, indent=1))
    n_calls = sum(j["n"] for j in jobs)
    readme = README.format(zip=OLLAMA_ZIP, ver=OLLAMA_VERSION, n_calls=n_calls,
                           d3=models[MODELS[0]]["digest"], d7=models[MODELS[1]]["digest"],
                           i3=models[MODELS[0]]["id"], i7=models[MODELS[1]]["id"],
                           gb=sum(v["bytes"] for v in models.values()) / 2**30, built=manifest["built"],
                           version=version)
    (KIT / "README_LAB.txt").write_text(readme, encoding="utf-8")
    print(f"lab kit built: {len(jobs)} jobs, {n_calls} calls; models {', '.join(f'{k} {v[chr(105)+chr(100)]}' for k, v in models.items())}")


README = """ARIA Paper 3 - Tier B lab run (built {built}, prompt {version})
======================================================================

What this is
  Runs the frozen Tier B prompt with two local LLMs (qwen2.5 3B and 7B) on 600 SLURP test
  transcripts, plus two 200-clip ablations (no CLARIFY; no schema). {n_calls} LLM calls in total.
  No audio and no internet access are needed. Everything runs locally through Ollama.
  Temperature 0, seed 42.

Before you start (on the laptop)
  Copy the whole lab_kit folder to a USB drive (~{gb:.1f} GB, mostly the two model files).

On the lab PC (Windows; no admin rights needed)
  1. Copy lab_kit from the USB drive to a local disk, e.g. C:\\aria_lab_kit
     (the paths below assume that folder).

  2. Ollama WITHOUT installing it: download the standalone zip of the SAME version as the
     laptop (v{ver}):
       {zip}
     (about 1.4 GB). Unzip it to C:\\aria_lab_kit\\ollama
     (you should then have C:\\aria_lab_kit\\ollama\\ollama.exe).
     If downloads are blocked on the lab PC, download the zip on any PC and bring it on USB too.

  3. Start Ollama with the COPIED model files (nothing is downloaded). Open Command Prompt:
       set OLLAMA_MODELS=C:\\aria_lab_kit\\ollama_models
       C:\\aria_lab_kit\\ollama\\ollama.exe serve
     Leave this window open for the whole run.
     (If port 11434 is taken because an Ollama is already running on the PC, quit that one
      from its tray icon first.)

  4. Check the models. Open a SECOND Command Prompt:
       set OLLAMA_MODELS=C:\\aria_lab_kit\\ollama_models
       C:\\aria_lab_kit\\ollama\\ollama.exe list
     You must see exactly these IDs:
       qwen2.5:3b-instruct   {i3}
       qwen2.5:7b-instruct   {i7}
     Full digests (checked by run_lab.py):
       qwen2.5:3b-instruct   sha256:{d3}
       qwen2.5:7b-instruct   sha256:{d7}
     Do NOT run "ollama pull": a fresh download could be a different build.

  5. Python 3.8 or newer is needed (only the standard library is used). Check with:
       python --version
     If Python is missing and you cannot install it: download the "Windows embeddable package
     (64-bit)" zip from https://www.python.org/downloads/windows/ , unzip it (for example to
     C:\\aria_lab_kit\\python) and use C:\\aria_lab_kit\\python\\python.exe instead of "python".

  6. In the second window:
       cd C:\\aria_lab_kit
       python run_lab.py --check
     This checks the frozen files, the Ollama version and the model digests, and writes the PC's
     specs to out\\env_lab.json. Everything should say OK.

  7. Run everything:
       python run_lab.py
     It prints progress and a time estimate. If it stops (power cut, closed window, time's up),
     run the same command again: finished answers are kept and skipped.
     Rough time: CPU-only about 5-15 s per call (3-8 hours in total); with an NVIDIA GPU much
     faster. You can stop and resume on different days.

  8. When it prints DONE, copy the folder C:\\aria_lab_kit\\out back to the laptop, into
       D:\\voice rag\\aria_p3\\lab_kit\\out_returned
     and tell Claude. On the laptop, scripts\\import_lab_results.py checks the digests and
     the ids and merges the answers.

Do not edit anything in frozen\\ or inputs\\: their SHA-256 are checked, and the laptop rejects
results made with changed files.
"""

if __name__ == "__main__":
    main()
