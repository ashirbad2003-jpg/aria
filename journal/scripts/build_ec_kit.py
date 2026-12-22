"""Build the two Kaggle inputs for the journal runs E-A and E-C (20 Dec 2026).

    python scripts/build_ec_kit.py audio      # D:/voice rag/aria_ec_audio.zip  (lossless FLAC, verified sample by sample)
    python scripts/build_ec_kit.py kit        # D:/voice rag/aria_ec_kit.zip    (code, manifests, transcripts, adapter)

aria_ec_audio.zip, folder datasets/ inside, the same relative paths as D:/voice rag/datasets with .wav -> .flac:
  - Timers and Such (2,151), STOP (5,003), Svarah (6,656): every clip Paper 3 transcribed;
  - the MUSAN noise and RIR files that data/manifests/e5_snr_plan.json uses (noisy audio is still mixed in memory on
    Kaggle, as in Paper 3; it is never written to disk).
  Each file is written as FLAC with the source's PCM subtype, read back and compared with the WAV sample by sample;
  any difference stops the build. Files whose subtype FLAC cannot hold losslessly are kept as WAV and listed.
  SLURP audio is NOT in it: Kaggle downloads it from Zenodo (lab/get_slurp_audio.py), as in J3.
aria_ec_kit.zip, folder aria_journal/ inside: aria/, the scripts the driver runs, lab/kaggle_journal.py and the model
  checksums, SLURP/Timers/STOP/Svarah manifests (only the clips used), e5_snr_plan.json, domains/slurp, ft_meta.json,
  the large-v3 transcripts (id, text, p_ns) of the SLURP test and calibration splits, and the 1 Dec adapter.
Licences: SLURP text CC BY-NC, STOP under Meta's licence: upload both zips only as PRIVATE Kaggle datasets.
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("D:/voice rag/datasets")
AUDIO_ZIP = ROOT.parent / "aria_ec_audio.zip"
KIT_ZIP = ROOT.parent / "aria_ec_kit.zip"
CORPORA = ("timers", "stop", "svarah")


def paper3_ids(corpus):
    return {json.loads(l)["id"] for l in open(ROOT / "cache" / "asr" / f"{corpus}.jsonl", encoding="utf-8")}


def audio_sources():
    """[(source path, path inside the zip without extension)]"""
    out = []
    for c in CORPORA:
        ids = paper3_ids(c)
        for l in open(ROOT / "data" / "manifests" / f"{c}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["id"] in ids:
                out.append(Path(r["audio_path"]))
    plan = json.loads((ROOT / "data" / "manifests" / "e5_snr_plan.json").read_text())["clips"]
    extra = set()
    for e in plan:
        for s in (20, 10, 5, 0):
            extra.add(e[f"snr{s}"]["noise"])
        extra.add(e["rir"]["rir"])
    out += [Path(p) for p in sorted(extra)]
    return out


def build_audio():
    import soundfile as sf
    import io
    srcs = audio_sources()
    kept_wav, n_flac, bytes_in = [], 0, 0
    with zipfile.ZipFile(AUDIO_ZIP, "w", zipfile.ZIP_STORED) as z:
        for k, src in enumerate(srcs):
            rel = "datasets/" + src.relative_to(DATA).as_posix()
            info = sf.info(str(src))
            bytes_in += src.stat().st_size
            flac = None
            if info.subtype in ("PCM_16", "PCM_24", "PCM_S8", "PCM_U8"):
                x = sf.read(str(src), dtype="int32", always_2d=True)[0]
                buf = io.BytesIO()
                try:
                    sf.write(buf, x, info.samplerate, format="FLAC", subtype=info.subtype)
                    flac = buf.getvalue()
                except sf.LibsndfileError:            # e.g. more channels than FLAC allows: keep the WAV
                    flac = None
                if flac is not None:
                    y = sf.read(io.BytesIO(flac), dtype="int32", always_2d=True)[0]
                    if y.shape != x.shape or not np.array_equal(x, y):
                        raise SystemExit(f"FLAC round trip differs: {src}")
            if flac is not None:
                z.writestr(rel[: -len(src.suffix)] + ".flac", flac)
                n_flac += 1
            else:
                z.write(src, rel)
                kept_wav.append((rel, info.subtype, info.channels))
            if (k + 1) % 2000 == 0:
                print(f"  {k + 1}/{len(srcs)}", flush=True)
    print(json.dumps({"files": len(srcs), "flac_verified": n_flac, "kept_as_wav": len(kept_wav),
                      "kept_examples": kept_wav[:5], "wav_bytes_in": bytes_in,
                      "zip_bytes": AUDIO_ZIP.stat().st_size}, indent=1))


def build_kit():
    files = list((ROOT / "aria").rglob("*.py"))
    files += [ROOT / "scripts" / n for n in ("ft_infer.py", "tierb.py", "run_asr_gpu.py", "e5_snr.py")]
    files += [ROOT / "lab" / n for n in ("kaggle_journal.py", "get_models.py", "verify_models.py", "checksums.json",
                                         "get_slurp_audio.py")]
    files += [ROOT / "data" / "ft" / "ft_meta.json", ROOT / "data" / "manifests" / "e5_snr_plan.json",
              ROOT / "data" / "manifests" / "tierb_sample_slurp.json",
              ROOT / "data" / "manifests" / "tierb_sample_slurp_calib.json"]
    files += sorted((ROOT / "domains" / "slurp").glob("*.json"))
    files += sorted((ROOT / "models_ft" / "qwen2.5-7b-ft" / "adapter").iterdir())
    counts = {}
    with zipfile.ZipFile(KIT_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, "aria_journal/" + p.relative_to(ROOT).as_posix())
        z.write(ROOT.parent / "models" / "checksums.json", "aria_journal/lab/model_checksums.json")
        # SLURP manifest: test + calib (ft_infer *_all) and the 1,000 noise clips (in test) -- all in these splits
        rows = [l for l in open(ROOT / "data" / "manifests" / "slurp.jsonl", encoding="utf-8")
                if json.loads(l)["split"] in ("test", "calib")]
        z.writestr("aria_journal/data/manifests/slurp.jsonl", "".join(rows))
        counts["slurp_manifest_rows"] = len(rows)
        keep = {json.loads(l)["id"] for l in rows}
        trans = []
        for l in open(ROOT / "cache" / "asr_large-v3" / "slurp.jsonl", encoding="utf-8"):
            d = json.loads(l)
            if d["id"] in keep:
                trans.append(json.dumps({"id": d["id"], "text": d["text"], "p_ns": d["p_ns"]}, ensure_ascii=False) + "\n")
        z.writestr("aria_journal/cache/asr_large-v3/slurp.jsonl", "".join(trans))
        counts["slurp_large-v3_transcripts"] = len(trans)
        for c in CORPORA:                   # only the clips Paper 3 transcribed; ids-only "Paper 3 cache" for ordering
            ids = paper3_ids(c)
            man = [l for l in open(ROOT / "data" / "manifests" / f"{c}.jsonl", encoding="utf-8")
                   if json.loads(l)["id"] in ids]
            z.writestr(f"aria_journal/data/manifests/{c}.jsonl", "".join(man))
            z.writestr(f"aria_journal/cache/asr/{c}.jsonl", "".join(json.dumps({"id": i}) + "\n" for i in sorted(ids)))
            counts[f"{c}_clips"] = len(man)
    counts["zip_bytes"] = KIT_ZIP.stat().st_size
    counts["files"] = len(zipfile.ZipFile(KIT_ZIP).namelist())
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    {"audio": build_audio, "kit": build_kit}[sys.argv[1]]()
