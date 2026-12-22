"""Build D:/voice rag/aria_tierb_kit.zip for lab/kaggle_tierb.py (fine-tuned Tier B on Kaggle).

Contents (folder aria_journal/ inside the zip): aria/, scripts/ft_infer.py + tierb.py, domains/slurp/*.json,
data/ft/ft_meta.json, data/manifests/{slurp.jsonl, tierb_sample_slurp*.json}, the small.en and large-v3
transcripts of the 1,200 sample clips only, the 1 Dec adapter, lab/kaggle_tierb.py, lab/model_checksums.json.
SLURP text is CC BY-NC: upload the zip only to a PRIVATE Kaggle dataset.
"""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT.parent / "aria_tierb_kit.zip"
ids = set()
for name in ("tierb_sample_slurp.json", "tierb_sample_slurp_calib.json"):
    ids |= set(json.loads((ROOT / "data" / "manifests" / name).read_text())["ids"])
files = [p for p in (ROOT / "aria").rglob("*.py")]
files += [ROOT / "scripts" / "ft_infer.py", ROOT / "scripts" / "tierb.py", ROOT / "lab" / "kaggle_tierb.py",
          ROOT / "data" / "ft" / "ft_meta.json", ROOT / "data" / "manifests" / "slurp.jsonl",
          ROOT / "data" / "manifests" / "tierb_sample_slurp.json",
          ROOT / "data" / "manifests" / "tierb_sample_slurp_calib.json"]
files += sorted((ROOT / "domains" / "slurp").glob("*.json"))
files += sorted((ROOT / "models_ft" / "qwen2.5-7b-ft" / "adapter").iterdir())
with zipfile.ZipFile(DEST, "w", zipfile.ZIP_DEFLATED) as z:
    for p in files:
        z.write(p, "aria_journal/" + p.relative_to(ROOT).as_posix())
    z.write(ROOT.parent / "models" / "checksums.json", "aria_journal/lab/model_checksums.json")
    for sub in ("asr", "asr_large-v3"):
        keep = [l for l in open(ROOT / "cache" / sub / "slurp.jsonl", encoding="utf-8") if json.loads(l)["id"] in ids]
        z.writestr(f"aria_journal/cache/{sub}/slurp.jsonl", "".join(keep))
        print(f"{sub}: {len(keep)} of {len(ids)} sample clips")
print(f"{DEST}: {len(z.namelist())} files, {DEST.stat().st_size:,} bytes")
