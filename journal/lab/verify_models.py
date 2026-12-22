"""Check model files against the SHA-256 that Hugging Face publishes (catches corrupt/partial files).

    python lab/verify_models.py [--models-dir "D:/voice rag/models"] [--offline] [--only NAME ...]

Online (laptop): fetches the expected SHA-256 of each large file from the Hugging Face API, hashes the local file,
and writes <models-dir>/checksums.json. Offline (lab): re-hashes and compares with a checksums.json (the one in the
models folder, or lab/checksums.json from the kit). Models that are not in the folder are skipped offline.
"""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

REPOS = {"Qwen2.5-7B-Instruct": "Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-3B-Instruct": "Qwen/Qwen2.5-3B-Instruct",
         "Qwen2.5-0.5B-Instruct": "Qwen/Qwen2.5-0.5B-Instruct",
         "faster-whisper-large-v3": "Systran/faster-whisper-large-v3",
         "faster-whisper-large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo"}
KIT_CHECKSUMS = Path(__file__).resolve().parent / "checksums.json"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def verify(md, names, expected):
    """Number of problems among `names` (offline: models absent from md are skipped)."""
    bad = 0
    for local in names:
        if not (md / local).exists():
            print(f"skipped  {local} (not in {md})")
            continue
        for fname, want in expected.get(local, {}).items():
            p = md / local / fname
            if not p.exists():
                print(f"MISSING  {local}/{fname}")
                bad += 1
                continue
            ok = sha256(p) == want
            bad += not ok
            print(f"{'OK      ' if ok else 'BAD     '} {local}/{fname}  {p.stat().st_size / 2**30:.2f} GiB", flush=True)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="D:/voice rag/models")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    md = Path(a.models_dir)
    names = a.only or list(REPOS)
    if a.offline:
        ref = md / "checksums.json" if (md / "checksums.json").exists() else KIT_CHECKSUMS
        expected = json.loads(ref.read_text())
    else:
        expected = {}
        for local in names:
            info = json.loads(urllib.request.urlopen(
                f"https://huggingface.co/api/models/{REPOS[local]}?blobs=true", timeout=60).read())
            expected[local] = {s["rfilename"]: s["lfs"]["sha256"] for s in info["siblings"] if s.get("lfs")}
    bad = verify(md, names, expected)
    if not a.offline:
        (md / "checksums.json").write_text(json.dumps(expected, indent=1))
    print("ALL MODEL FILES VERIFIED" if bad == 0 else f"{bad} PROBLEM(S): download / copy those files again")
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
