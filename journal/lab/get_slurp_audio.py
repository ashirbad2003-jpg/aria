"""No-USB route: download SLURP's real-speech audio at the lab from its official source, check it, extract it.

    python lab/get_slurp_audio.py --datasets-dir C:/aria_lab/datasets

Source: zenodo.org/records/4274930, slurp_real.tar.gz, 3,918,185,662 bytes, md5 9efc0f058ced47bf5131c7cb2cade513
(the same file and checksum as the Paper 3 download). Licence CC BY-NC 4.0: research use only, do not
redistribute; delete it from the lab PC when done. Single connection (Zenodo throttles parallel requests),
resumable (re-run continues the partial file), retries with back-off on errors / HTTP 429.
Extracts to <datasets-dir>/slurp/slurp_real/ and checks that the manifest's audio paths resolve there.
Only the Whisper job (run_asr_gpu.py) needs this; fine-tuning does not.
"""
import argparse
import hashlib
import json
import os
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/api/records/4274930/files/slurp_real.tar.gz/content"
SIZE = 3918185662
MD5 = "9efc0f058ced47bf5131c7cb2cade513"
ROOT = Path(__file__).resolve().parents[1]


def download(dest):
    for attempt in range(1, 31):
        have = dest.stat().st_size if dest.exists() else 0
        if have >= SIZE:
            return
        req = urllib.request.Request(URL, headers={"Range": f"bytes={have}-", "User-Agent": "aria-journal/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(dest, "ab") as fh:
                if have and r.status != 206:
                    raise RuntimeError("server ignored the resume request")
                t0, got, last = time.time(), 0, 0
                while True:
                    block = r.read(1 << 20)
                    if not block:
                        break
                    fh.write(block)
                    got += len(block)
                    if got - last >= 200 << 20:
                        last = got
                        mbs = got / 2**20 / (time.time() - t0)
                        print(f"  {(have + got) / 2**30:.2f} / {SIZE / 2**30:.2f} GiB  {mbs:.1f} MB/s  "
                              f"eta {(SIZE - have - got) / 2**20 / max(mbs, 0.01) / 60:.0f} min", flush=True)
        except (urllib.error.URLError, OSError, RuntimeError) as exc:
            wait = 60 if "429" in str(exc) else min(10 * attempt, 120)
            print(f"  attempt {attempt}: {exc}; retrying in {wait} s", flush=True)
            time.sleep(wait)
    raise SystemExit("download did not finish; run the same command again to resume")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets-dir", required=True)
    ap.add_argument("--keep-tar", action="store_true")
    a = ap.parse_args()
    out = Path(a.datasets_dir) / "slurp"
    out.mkdir(parents=True, exist_ok=True)
    tar = out / "slurp_real.tar.gz"
    if not (out / "slurp_real").exists() or not any((out / "slurp_real").glob("*.flac")):
        print(f"downloading {SIZE / 2**30:.2f} GiB -> {tar}", flush=True)
        download(tar)
        print("checking md5 ...", flush=True)
        h = hashlib.md5()
        with open(tar, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 24), b""):
                h.update(block)
        if h.hexdigest() != MD5:
            tar.unlink()
            raise SystemExit("md5 mismatch: the file was deleted; run the command again")
        print("md5 OK; extracting ...", flush=True)
        with tarfile.open(tar, "r:gz") as tf:
            kw = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            tf.extractall(out, **kw)
        if not a.keep_tar:
            tar.unlink()
    flacs = list((out / "slurp_real").glob("*.flac"))
    man = [json.loads(l) for l in open(ROOT / "data" / "manifests" / "slurp.jsonl", encoding="utf-8")]
    remap = [r["audio_path"].replace(r"D:\voice rag\datasets", str(Path(a.datasets_dir))) for r in man]
    if os.sep == "/":                               # Linux server: manifest paths were written on Windows
        remap = [p.replace("\\", "/") for p in remap]
    found = sum(Path(p).exists() for p in remap[:2000])
    print(f"{len(flacs)} flac files in {out / 'slurp_real'}; manifest paths found: {found}/2000 checked")
    print("OK: use --audio-to " + str(Path(a.datasets_dir)) if found == 2000 else
          "Some manifest paths are missing: send Claude this output")


if __name__ == "__main__":
    main()
