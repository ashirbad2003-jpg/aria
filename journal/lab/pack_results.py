"""No-USB route, last step at the lab: pack everything the lab produced into one zip to send home.

    python lab/pack_results.py            # -> aria_lab_return_<date-time>.zip next to the aria_journal folder

Contents: cache/asr_* (new transcripts), cache/tierb (fine-tuned Tier B answers), cache/tierb_ft (dev/HR checks),
results/ (bench, fine-tune logs), lab/*.log, and for each fine-tune run its final adapter plus its newest checkpoint
(so an unfinished run can resume). Nothing from the kit itself, no models, no audio. Prints the size.
"""
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def files():
    for d in sorted((ROOT / "cache").glob("asr_*")) + [ROOT / "cache" / "tierb", ROOT / "cache" / "tierb_ft", ROOT / "results"]:
        if d.exists():
            yield from (p for p in d.rglob("*") if p.is_file())
    yield from (ROOT / "lab").glob("*.log")
    for run in sorted((ROOT / "models_ft").glob("*")) if (ROOT / "models_ft").exists() else []:
        if (run / "adapter").exists():
            yield from (p for p in (run / "adapter").rglob("*") if p.is_file())
        cks = sorted(run.glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[1]))
        if cks:
            yield from (p for p in cks[-1].rglob("*") if p.is_file())


def main():
    out = ROOT.parent / f"aria_lab_return_{time.strftime('%Y%m%d_%H%M')}.zip"
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files():
            z.write(p, Path("aria_journal") / p.relative_to(ROOT))
            n += 1
    print(f"{n} files -> {out}  ({out.stat().st_size / 2**20:.0f} MB). Upload it (Drive/OneDrive/WhatsApp) and tell Claude.")


if __name__ == "__main__":
    main()
