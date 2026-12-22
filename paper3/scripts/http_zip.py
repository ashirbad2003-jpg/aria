"""Read members of a remote zip over HTTP byte ranges, without downloading it all.

    python scripts/http_zip.py list <url> [--grep substr]
    python scripts/http_zip.py extract <url> <out_dir> --prefix <p> [--prefix <p2> ...] [--workers 8]
    python scripts/http_zip.py extract-spans <url> <out_dir> --prefix <p> [...]

`extract` makes two small requests per member; `extract-spans` fetches the
central directory once and then the wanted members as a few large byte
ranges, which is what to use against rate-limited hosts (Zenodo).
Both are resumable (members already on disk with the right size are
skipped) and CRC-check every member.
"""
import argparse
import io
import json
import struct
import sys
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

BLOCK = 256 * 1024


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP range requests, with a small block cache."""

    def __init__(self, url, session=None):
        self.url = url
        self.s = session or requests.Session()
        r = self.s.head(url, allow_redirects=True, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["Content-Length"])
        self.pos = 0
        self.cache = {}

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _get(self, start, end):
        for attempt in range(8):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=(30, 120))
                if r.status_code == 206:
                    return r.content
                raise RuntimeError(f"HTTP {r.status_code}")
            except Exception as exc:
                wait = min(5 * 2 ** attempt, 120)
                print(f"range {start}-{end}: {exc}; retry in {wait}s", file=sys.stderr, flush=True)
                time.sleep(wait)
        raise RuntimeError(f"giving up on range {start}-{end}")

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n > 4 * BLOCK:  # big read: fetch directly
            data = self._get(self.pos, self.pos + n - 1)
        else:
            out = bytearray()
            p = self.pos
            while len(out) < n:
                b = p // BLOCK
                if b not in self.cache:
                    if len(self.cache) > 64:
                        self.cache.clear()
                    self.cache[b] = self._get(b * BLOCK, min(self.size, (b + 1) * BLOCK) - 1)
                blk = self.cache[b]
                off = p - b * BLOCK
                take = blk[off:off + n - len(out)]
                out += take
                p += len(take)
            data = bytes(out)
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def open_remote_zip(url):
    return zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(url), buffer_size=BLOCK))


def cmd_list(a):
    z = open_remote_zip(a.url)
    infos = z.infolist()
    print(f"{len(infos)} members")
    for i in infos:
        if not a.grep or a.grep in i.filename:
            print(f"{i.file_size:>12} {i.compress_type} {i.filename}")


_local = threading.local()


def _read_member(url, info):
    """Fetch one member's bytes straight from its local header, using the
    already-parsed central directory. Each thread has its own HTTP session,
    so members download in parallel. CRC-checked."""
    if not hasattr(_local, "f"):
        _local.f = HTTPRangeFile(url)
    f = _local.f
    head = f._get(info.header_offset, info.header_offset + 29)
    if head[:4] != b"PK\x03\x04":
        raise RuntimeError(f"bad local header for {info.filename}")
    n_name, n_extra = struct.unpack("<HH", head[26:30])
    start = info.header_offset + 30 + n_name + n_extra
    raw = f._get(start, start + info.compress_size - 1) if info.compress_size else b""
    if info.compress_type == zipfile.ZIP_STORED:
        data = raw
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(raw, -15)
    else:
        raise RuntimeError(f"unsupported compression {info.compress_type}")
    if zlib.crc32(data) & 0xFFFFFFFF != info.CRC or len(data) != info.file_size:
        raise RuntimeError(f"CRC/size mismatch for {info.filename}")
    return data


def cmd_extract(a):
    z = open_remote_zip(a.url)
    want = [i for i in z.infolist()
            if any(i.filename.startswith(p) for p in a.prefix) and not i.is_dir()]
    out = Path(a.out_dir)
    todo = [i for i in want
            if not ((out / i.filename).exists() and (out / i.filename).stat().st_size == i.file_size)]
    total = sum(i.compress_size for i in todo)
    print(f"{len(want)} members match, {len(todo)} to fetch, {total / 2**20:.1f} MiB compressed",
          flush=True)

    def job(info):
        data = _read_member(a.url, info)
        dst = out / info.filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(dst)
        return info.compress_size

    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, i) for i in todo]
        for k, f in enumerate(as_completed(futs), 1):
            done += f.result()
            if k % 200 == 0 or k == len(todo):
                rate = done / max(time.time() - t0, 1e-6) / 2**20
                print(f"  {k}/{len(todo)} files, {done / 2**20:.0f} MiB, {rate:.2f} MiB/s", flush=True)
    print("extract complete", flush=True)


# ----------------------------------------------------------------------
# Span mode: few large range requests instead of one or two per member.
# Used when the server rate-limits (Zenodo answers 429 to many small GETs).
# ----------------------------------------------------------------------
class TailFile(io.RawIOBase):
    """A 'file' of the zip's full size that only holds the bytes from
    cd_off to the end (central directory + EOCD). Enough for zipfile to parse."""

    def __init__(self, size, cd_off, tail):
        self.size, self.cd_off, self.tail, self.pos = size, cd_off, tail, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if self.pos < self.cd_off:
            raise IOError(f"read at {self.pos} is before the cached tail ({self.cd_off})")
        data = self.tail[self.pos - self.cd_off:self.pos - self.cd_off + n]
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def load_central_directory(url, cache_dir):
    """Fetch the central directory in one request (cached on disk) and parse it."""
    f = HTTPRangeFile(url)
    cache = Path(cache_dir) / ".zip_tail.bin"
    meta = Path(cache_dir) / ".zip_tail.json"
    if cache.exists() and meta.exists():
        info = json.loads(meta.read_text())
        if info["size"] == f.size:
            return zipfile.ZipFile(TailFile(f.size, info["cd_off"], cache.read_bytes())), f
    tail = f._get(max(0, f.size - 65558), f.size - 1)
    i = tail.rfind(b"PK\x05\x06")
    cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:  # zip64
        j = tail.rfind(b"PK\x06\x07", 0, i)
        (z64_off,) = struct.unpack("<Q", tail[j + 8:j + 16])
        z64 = f._get(z64_off, z64_off + 55)
        cd_size, cd_off = struct.unpack("<QQ", z64[40:56])
    print(f"central directory: {cd_size / 2**20:.1f} MiB at offset {cd_off}", flush=True)
    blob = _get_resumable(url, cd_off, f.size - 1, Path(cache_dir) / ".zip_tail.part")
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    (Path(cache_dir) / ".zip_tail.part").replace(cache)
    meta.write_text(json.dumps({"size": f.size, "cd_off": cd_off}))
    return zipfile.ZipFile(TailFile(f.size, cd_off, blob)), f


def _get_resumable(url, start, end, part):
    """One streaming GET for bytes [start, end] into `part`, resuming after errors."""
    part.parent.mkdir(parents=True, exist_ok=True)
    want = end - start + 1
    delay = 10
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have >= want:
            return part.read_bytes()
        try:
            with requests.get(url, headers={"Range": f"bytes={start + have}-{end}"},
                              stream=True, timeout=(30, 120)) as r:
                if r.status_code != 206:
                    raise RuntimeError(f"HTTP {r.status_code}")
                with open(part, "ab") as fh:
                    for block in r.iter_content(1 << 20):
                        fh.write(block)
            delay = 10
        except Exception as exc:
            print(f"span {start}-{end}: {exc}; retry in {delay}s", file=sys.stderr, flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 300)


def cmd_extract_spans(a):
    out = Path(a.out_dir)
    z, _ = load_central_directory(a.url, out)
    want = sorted((i for i in z.infolist()
                   if any(i.filename.startswith(p) for p in a.prefix) and not i.is_dir()),
                  key=lambda i: i.header_offset)
    todo = [i for i in want
            if not ((out / i.filename).exists() and (out / i.filename).stat().st_size == i.file_size)]
    print(f"{len(want)} members match, {len(todo)} to fetch", flush=True)

    # Greedy merge into spans; the slack covers the local header's extra field.
    spans, cur = [], []
    for i in todo:
        end = i.header_offset + 30 + len(i.filename.encode()) + len(i.extra) + i.compress_size + 1024
        if cur and i.header_offset - cur_end > a.max_gap:
            spans.append((cur, cur_end))
            cur = []
        if not cur:
            cur_end = end
        cur.append(i)
        cur_end = max(cur_end, end)
    if cur:
        spans.append((cur, cur_end))
    total = sum(e - m[0].header_offset for m, e in spans)
    print(f"{len(spans)} spans, {total / 2**20:.1f} MiB to download", flush=True)

    for k, (members, end) in enumerate(spans):
        start = members[0].header_offset
        end = min(end, z.fp.size - 1) if hasattr(z.fp, "size") else end
        t0 = time.time()
        blob = _get_resumable(a.url, start, end, out / f".span{k}.part")
        for i in members:
            o = i.header_offset - start
            if blob[o:o + 4] != b"PK\x03\x04":
                raise RuntimeError(f"bad local header for {i.filename}")
            n_name, n_extra = struct.unpack("<HH", blob[o + 26:o + 30])
            d0 = o + 30 + n_name + n_extra
            raw = blob[d0:d0 + i.compress_size]
            data = raw if i.compress_type == zipfile.ZIP_STORED else zlib.decompress(raw, -15)
            if zlib.crc32(data) & 0xFFFFFFFF != i.CRC or len(data) != i.file_size:
                raise RuntimeError(f"CRC/size mismatch for {i.filename}")
            dst = out / i.filename
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
        (out / f".span{k}.part").unlink()
        print(f"  span {k + 1}/{len(spans)}: {len(members)} files, {len(blob) / 2**20:.1f} MiB "
              f"in {time.time() - t0:.0f}s", flush=True)
    print("extract complete", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("extract-spans")
    p.add_argument("url")
    p.add_argument("out_dir")
    p.add_argument("--prefix", action="append", required=True)
    p.add_argument("--max-gap", type=int, default=4 << 20)
    p = sub.add_parser("list")
    p.add_argument("url")
    p.add_argument("--grep")
    p = sub.add_parser("extract")
    p.add_argument("url")
    p.add_argument("out_dir")
    p.add_argument("--prefix", action="append", required=True)
    p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"list": cmd_list, "extract": cmd_extract, "extract-spans": cmd_extract_spans}[a.cmd](a)


if __name__ == "__main__":
    main()
