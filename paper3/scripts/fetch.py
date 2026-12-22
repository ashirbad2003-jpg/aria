"""Resumable parallel HTTP range downloader.

    python scripts/fetch.py <url> <out_path> [--parts 8] [--md5 <hex>]

Splits the file into N byte ranges, downloads each to <out>.partK (resuming
from whatever is already on disk), then concatenates and optionally checks
the MD5. Re-running after a crash only fetches the missing bytes.
"""
import argparse
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import requests

CHUNK = 1 << 20


def total_size(url):
    r = requests.head(url, allow_redirects=True, timeout=60)
    r.raise_for_status()
    if r.headers.get("Accept-Ranges", "").lower() != "bytes":
        print("warning: server did not advertise byte ranges", file=sys.stderr)
    return int(r.headers["Content-Length"])


def fetch_part(url, part, start, end, progress, idx):
    """Download bytes [start, end] into part, resuming. Retries forever with backoff."""
    want = end - start + 1
    delay = 5
    while True:
        have = part.stat().st_size if part.exists() else 0
        progress[idx] = have
        if have >= want:
            return
        try:
            headers = {"Range": f"bytes={start + have}-{end}"}
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120),
                              allow_redirects=True) as r:
                if r.status_code != 206:
                    raise RuntimeError(f"expected 206, got {r.status_code}")
                with open(part, "ab") as fh:
                    for block in r.iter_content(CHUNK):
                        fh.write(block)
                        progress[idx] += len(block)
            delay = 5
        except Exception as exc:  # network hiccup: back off and resume
            print(f"part {idx}: {exc}; retrying in {delay}s", file=sys.stderr, flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 120)


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(8 * CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--parts", type=int, default=8)
    ap.add_argument("--md5")
    ap.add_argument("--no-join", action="store_true",
                    help="keep the byte-range parts instead of concatenating them")
    a = ap.parse_args()

    out = Path(a.out)
    if a.no_join and out.with_name(out.name + ".parts.json").exists():
        print(f"{out} parts already complete")
        return
    if out.exists() and not any(out.parent.glob(out.name + ".part*")):
        print(f"{out} already complete")
    else:
        size = total_size(a.url)
        step = -(-size // a.parts)
        ranges = [(i * step, min(size, (i + 1) * step) - 1) for i in range(a.parts)]
        parts = [out.with_name(f"{out.name}.part{i}") for i in range(a.parts)]
        progress = [0] * a.parts
        print(f"{a.url}\n  {size / 2**30:.2f} GiB in {a.parts} parts -> {out}", flush=True)

        threads = [threading.Thread(target=fetch_part, daemon=True,
                                    args=(a.url, p, s, e, progress, i))
                   for i, (p, (s, e)) in enumerate(zip(parts, ranges))]
        t0 = time.time()
        for t in threads:
            t.start()
        last = sum(progress)
        while any(t.is_alive() for t in threads):
            time.sleep(30)
            done = sum(progress)
            rate = (done - last) / 30
            last = done
            eta = (size - done) / rate / 60 if rate > 0 else float("inf")
            print(f"  {done / 2**30:6.2f}/{size / 2**30:.2f} GiB  {rate / 2**20:5.2f} MiB/s  "
                  f"eta {eta:5.1f} min", flush=True)
        for t in threads:
            t.join()

        got = sum(p.stat().st_size for p in parts)
        if got != size:
            sys.exit(f"size mismatch: parts hold {got} bytes, server says {size}")
        if a.no_join:
            # Leave the parts on disk; `cat out.part0 ... out.partN-1` is the file.
            out.with_name(out.name + ".parts.json").write_text(
                json.dumps({"url": a.url, "size": size, "parts": [p.name for p in parts]}))
            print(f"done in {(time.time() - t0) / 60:.1f} min; {len(parts)} parts kept "
                  f"({size} bytes), not joined", flush=True)
            return

        with open(out, "wb") as fh:
            for p in parts:
                with open(p, "rb") as src:
                    while block := src.read(8 * CHUNK):
                        fh.write(block)
        if out.stat().st_size != size:
            sys.exit(f"size mismatch: {out.stat().st_size} != {size}")
        for p in parts:
            p.unlink()
        print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)

    if a.md5:
        got = md5sum(out)
        print(f"md5 {got} {'OK' if got == a.md5 else 'MISMATCH (expected ' + a.md5 + ')'}", flush=True)
        if got != a.md5:
            sys.exit(1)


if __name__ == "__main__":
    main()
