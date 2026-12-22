"""STOP: list the archive, check space, extract only what the brief needs.

    python scripts/stop_extract.py list
    python scripts/stop_extract.py extract

The archive is kept as the 12 byte-range parts written by fetch.py --no-join;
this reads them back to back as one gzip stream (no joined 47 GB copy).

`list` writes datasets/stop/listing.tsv (name, size, type) and prints the
size of what `extract` would write: every non-audio file (manifests,
transcripts, parses, licence; train text is needed for the lexicon) plus the
audio of the natural-speech TEST split(s). `extract` refuses to start unless
free space on D: >= 1.5x that size. Afterwards the parts are deleted only
with `--delete-archive`.
"""
import io
import json
import shutil
import sys
import tarfile
import time
from pathlib import Path

BASE = Path(r"D:\voice rag\datasets\stop")
PARTS_JSON = BASE / "stop.tar.gz.parts.json"
LISTING = BASE / "listing.tsv"
AUDIO_EXT = (".wav", ".flac", ".mp3")


class PartsReader(io.RawIOBase):
    def __init__(self, parts):
        self.parts = [BASE / p for p in parts]
        self.i, self.fh = 0, open(self.parts[0], "rb")

    def readable(self):
        return True

    def readinto(self, b):
        while True:
            n = self.fh.readinto(b)
            if n:
                return n
            self.fh.close()
            self.i += 1
            if self.i >= len(self.parts):
                return 0
            self.fh = open(self.parts[self.i], "rb")


def open_stream():
    meta = json.loads(PARTS_JSON.read_text())
    return tarfile.open(fileobj=io.BufferedReader(PartsReader(meta["parts"]), 1 << 22), mode="r|gz")


def wanted(name, is_file, test_dirs):
    if not is_file:
        return False
    parts = name.lstrip("./").split("/")
    if not name.lower().endswith(AUDIO_EXT):
        # every text/annotation file of the natural-speech data (+ licence);
        # stop_tts/ holds only synthetic audio and TTS speaker lists -> skipped
        return parts[0] in ("stop", "LICENSE.txt")
    return len(parts) >= 3 and parts[0] == "stop" and parts[1] in test_dirs


def test_dirs_from(listing):
    """Natural-speech test folders: stop/<dir>/... where <dir> starts with 'test'."""
    dirs = set()
    for name, _, _ in listing:
        p = name.lstrip("./").split("/")
        if len(p) >= 3 and p[0] == "stop" and p[1].startswith("test"):
            dirs.add(p[1])
    return sorted(dirs)


def cmd_list():
    t0 = time.time()
    rows = []
    with open_stream() as tf:
        for m in tf:
            rows.append((m.name, m.size, "f" if m.isfile() else "d" if m.isdir() else "o"))
    with open(LISTING, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write("\t".join(map(str, r)) + "\n")
    summarise(rows)
    print(f"listing pass: {len(rows)} members in {(time.time() - t0) / 60:.1f} min", flush=True)


def summarise(rows):
    from collections import defaultdict
    by = defaultdict(lambda: [0, 0])
    for name, size, kind in rows:
        p = name.lstrip("./").split("/")
        key = "/".join(p[:2]) if len(p) > 2 else "/".join(p)
        by[key][0] += 1
        by[key][1] += int(size)
    for k, (n, s) in sorted(by.items()):
        print(f"  {k:45s} {n:8d} members {s / 2**30:8.2f} GiB")
    td = test_dirs_from(rows)
    need = sum(int(s) for n, s, k in rows if wanted(n, k == "f", td))
    n_files = sum(1 for n, s, k in rows if wanted(n, k == "f", td))
    print(f"test audio folders: {td}")
    print(f"extraction would write {n_files} files, {need / 2**30:.2f} GiB", flush=True)
    return td, need


def cmd_extract(delete_archive):
    rows = [l.rstrip("\n").split("\t") for l in open(LISTING, encoding="utf-8")]
    rows = [(n, int(s), k) for n, s, k in rows]
    td, need = summarise(rows)
    free = shutil.disk_usage(BASE).free
    print(f"free on D: {free / 2**30:.1f} GiB; need x1.5 = {1.5 * need / 2**30:.1f} GiB", flush=True)
    if free < 1.5 * need:
        sys.exit("not enough free space; not extracting")
    t0, n = time.time(), 0
    out = BASE / "extracted"
    with open_stream() as tf:
        for m in tf:
            if wanted(m.name, m.isfile(), td):
                tf.extract(m, out, filter="data")
                n += 1
    print(f"extracted {n} files in {(time.time() - t0) / 60:.1f} min", flush=True)
    if delete_archive:
        meta = json.loads(PARTS_JSON.read_text())
        for p in meta["parts"]:
            (BASE / p).unlink()
        PARTS_JSON.unlink()
        print("archive parts deleted", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "list":
        cmd_list()
    else:
        cmd_extract("--delete-archive" in sys.argv)
