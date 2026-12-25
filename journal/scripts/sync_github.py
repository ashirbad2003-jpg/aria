"""Copy the publishable parts of aria_p3 and aria_journal into the local clone
of github.com/ashirbad2003-jpg/aria, and scan them before anything is pushed.

  python -I scripts/sync_github.py --dry-run        list what would be copied + scan report
  python -I scripts/sync_github.py                  copy into the clone (no git commands)
  python -I scripts/sync_github.py --with-paper     also include journal/paper (manuscript drafts)

Reads aria_p3 only (it is frozen); writes only inside the clone folder.
Left out on purpose: virtual envs, model weights, dataset manifests, ASR/feature
caches, Kaggle run copies, audio, .env files, and files over MAX_MB.
"""
import argparse
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

VR = Path("D:/voice rag")
REPO = VR / "aria_github"
SOURCES = {"paper3": VR / "aria_p3", "journal": VR / "aria_journal"}

SKIP_DIR_NAMES = {".venv", "__pycache__", ".claude", "node_modules", ".git",
                  ".ipynb_checkpoints", ".pytest_cache"}
SKIP_PREFIX = {
    "paper3": ["lab_kit", "cache"],
    "journal": ["cache", "cache_kaggle", "runs", "models_ft", "data/ft"],
}
SKIP_NAMES = {"CLAUDE.md", "kaggle.json", "aria_p3_results.zip", "_durations.json"}
# STOP Dataset License Agreement (datasets/stop/extracted/LICENSE.txt) s6.1-6.2: no derivative works, no distribution of
# the data or its annotations. The STOP lexicon (gazetteer of annotated slot values), schema and nesting table are
# derived from the annotations, so they stay local. STOP routers (trained models) are allowed under s2.
SKIP_STOP_DERIVED = {"domains/stop/lexicon.json", "domains/stop/schema.json", "domains/stop/nested.json"}  # manifests: only the small id lists (*.jsonl skipped by extension)
ALLOW_EXT = {".py", ".md", ".txt", ".json", ".csv", ".html", ".js", ".css", ".bat",
             ".sh", ".ps1", ".png", ".svg", ".ipynb", ".log", ".yml", ".yaml", ".toml"}
PAPER_EXT = {".docx", ".pdf"}
MAX_MB = 20.0

SECRET_PATTERNS = [
    ("huggingface token", r"hf_[A-Za-z0-9]{30,}"),
    ("github token", r"(ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})"),
    ("openai-style key", r"sk-[A-Za-z0-9_-]{20,}"),
    ("runpod key", r"rpa_[A-Za-z0-9]{20,}"),
    ("aws key", r"AKIA[0-9A-Z]{16}"),
    ("kaggle key json", r'"key"\s*:\s*"[0-9a-f]{32}"'),
    ("key/token/password assignment",
     r"(?i)(api[_-]?key|secret|token|password|passwd|kaggle_key)\s*[=:]\s*['\"][^'\"\s]{12,}['\"]"),
    ("private key block", r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
AI_WORDS = re.compile(r"(?i)\b(claude|cowork|anthropic)\b")


def wanted(src_key, rel, with_paper):
    parts = rel.parts
    if any(p in SKIP_DIR_NAMES for p in parts[:-1]):
        return False, "skip dir"
    posix = rel.as_posix()
    for pre in SKIP_PREFIX[src_key]:
        if posix == pre or posix.startswith(pre + "/"):
            return False, "excluded folder"
    if src_key == "journal" and parts[0] == "paper" and not with_paper:
        return False, "manuscript (needs --with-paper)"
    if posix in SKIP_STOP_DERIVED:
        return False, "STOP-derived data (licence)"
    name = rel.name
    if name in SKIP_NAMES or name.startswith(".env") or ".bak" in name:
        return False, "excluded name"
    ext = rel.suffix.lower()
    in_paper = src_key == "journal" and parts[0] == "paper"
    router_pt = ext == ".pt" and parts[0] == "domains"  # R3 routers, ~7.5 kB each
    if ext not in ALLOW_EXT and not (in_paper and ext in PAPER_EXT) and not router_pt:
        return False, f"ext {ext or '(none)'}"
    if name.startswith("~$"):
        return False, "office lock file"
    return True, ""


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--with-paper", action="store_true")
    a = ap.parse_args()

    selected, skipped_big, skipped = [], [], {}
    for key, root in SOURCES.items():
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root)
            ok, why = wanted(key, rel, a.with_paper)
            if not ok:
                skipped[why] = skipped.get(why, 0) + 1
                continue
            mb = p.stat().st_size / 1e6
            if mb > MAX_MB:
                skipped_big.append((mb, f"{key}/{rel.as_posix()}"))
                continue
            selected.append((key, rel, p, mb))

    total = sum(s[3] for s in selected)
    print(f"selected files: {len(selected)}   total {total:.1f} MB")
    for k in SOURCES:
        n = sum(1 for s in selected if s[0] == k)
        m = sum(s[3] for s in selected if s[0] == k)
        print(f"  {k:<8} {n:>5} files  {m:8.1f} MB")
    print("skipped by rule:")
    for why, n in sorted(skipped.items(), key=lambda x: -x[1]):
        print(f"  {n:>6}  {why}")
    for mb, r in sorted(skipped_big, reverse=True):
        print(f"  over {MAX_MB:.0f} MB: {mb:.1f} MB  {r}")

    # scan
    flags, emails, ai = [], {}, {}
    for key, rel, p, mb in selected:
        if p.suffix.lower() in {".png", ".docx", ".pdf"}:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        tag = f"{key}/{rel.as_posix()}"
        for label, pat in SECRET_PATTERNS:
            for m in re.finditer(pat, text):
                line = text.count("\n", 0, m.start()) + 1
                s = m.group(0)
                masked = s[:6] + "..." + s[-3:] if len(s) > 12 else s[:3] + "..."
                flags.append((tag, line, label, masked))
        for e in set(EMAIL.findall(text)):
            emails.setdefault(e, []).append(tag)
        n_ai = len(AI_WORDS.findall(text))
        if n_ai:
            ai[tag] = n_ai
    print(f"\nSECRET SCAN: {len(flags)} hit(s)")
    for f in flags:
        print(f"  {f[0]}:{f[1]}  {f[2]}  [{f[3]}]")
    print(f"\nEMAIL ADDRESSES: {len(emails)}")
    for e, files in sorted(emails.items()):
        print(f"  {e}  ({len(files)} file(s), e.g. {files[0]})")
    print(f"\nFILES MENTIONING claude/cowork/anthropic: {len(ai)}")
    for t, n in sorted(ai.items(), key=lambda x: -x[1]):
        print(f"  {n:>4}  {t}")

    if a.dry_run:
        return
    if not (REPO / ".git").exists():
        sys.exit(f"clone not found at {REPO}")

    copied = 0
    want = set()
    for key, rel, p, mb in selected:
        dst = REPO / key / rel
        want.add((Path(key) / rel).as_posix())
        if dst.exists() and dst.stat().st_size == p.stat().st_size and sha(dst) == sha(p):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        copied += 1
    print(f"\ncopied/updated: {copied}")

    tracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "paper3", "journal"],
                             capture_output=True, text=True, encoding="utf-8").stdout.split("\n")
    stale = [t for t in tracked if t and t not in want]
    if stale:
        print(f"tracked files no longer selected ({len(stale)}); remove with git rm:")
        for t in stale:
            print("  " + t)


if __name__ == "__main__":
    main()
