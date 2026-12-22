"""Build one manifest per corpus: data/manifests/<corpus>.jsonl

    python scripts/build_manifests.py [slurp] [timers] [svarah] [stop]

Row format (brief, Phase 2), plus a few corpus-specific extras:
    id, corpus, split, audio_path, gold_text, gold_intent, gold_slots,
    speaker_id, device, scenario
gold_slots is {slot: value}; when a slot type occurs more than once in one
utterance the value is a list. gold_entities keeps the ordered
[type, value] pairs so a multiset comparison is possible.

Also writes results/checks/dataset_counts.csv (utterances / clips / speakers /
hours per corpus x split). Hours come from the audio headers, so they are
only filled in once the audio is on disk.
"""
import ast
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aria.normalise import normalise  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT.parent / "datasets"
MANIFESTS = ROOT / "data" / "manifests"
COUNTS = ROOT / "results" / "checks" / "dataset_counts.csv"
SEED = 42
CALIB_FRACTION = 0.20


def _write(corpus, rows):
    _add_durations(rows)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    path = MANIFESTS / f"{corpus}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {path} ({len(rows)} rows)")


_DUR_CACHE_PATH = MANIFESTS / "_durations.json"
_DUR_CACHE = None


def _duration(path):
    """Audio duration in seconds from the file header, cached on disk by path."""
    global _DUR_CACHE
    if _DUR_CACHE is None:
        _DUR_CACHE = json.loads(_DUR_CACHE_PATH.read_text()) if _DUR_CACHE_PATH.exists() else {}
    key = str(path)
    if key not in _DUR_CACHE:
        try:
            _DUR_CACHE[key] = round(sf.info(key).duration, 3)
        except Exception:
            return None
    return _DUR_CACHE[key]


def _save_durations():
    if _DUR_CACHE is not None:
        _DUR_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _DUR_CACHE_PATH.write_text(json.dumps(_DUR_CACHE))


def _add_durations(rows):
    # Warm the cache in parallel; header reads are I/O-bound.
    _duration("") if rows else None   # loads the cache
    todo = [r["audio_path"] for r in rows
            if r["audio_path"] and r["audio_path"] not in _DUR_CACHE and Path(r["audio_path"]).exists()]
    if todo:
        with ThreadPoolExecutor(16) as ex:
            list(ex.map(_duration, todo))
    for r in rows:
        r["dur_s"] = (_duration(r["audio_path"])
                      if r["audio_path"] and Path(r["audio_path"]).exists() else None)
    _save_durations()


def _slots_from_pairs(pairs):
    slots = {}
    for t, v in pairs:
        if t in slots:
            slots[t] = (slots[t] if isinstance(slots[t], list) else [slots[t]]) + [v]
        else:
            slots[t] = v
    return slots


# ----------------------------------------------------------------------
# SLURP
# ----------------------------------------------------------------------
_SLURP_ENT = re.compile(r"\[\s*([^\]:]+?)\s*:\s*([^\]]*?)\s*\]")


def build_slurp():
    base = DATASETS / "slurp"
    ann = base / "repo" / "dataset" / "slurp"
    audio_dir = base / "slurp_real"
    meta = json.loads((ann / "metadata.json").read_text(encoding="utf-8"))
    usrid = {f: r["usrid"] for v in meta.values() for f, r in v["recordings"].items()}

    # Calibration hold-out: 20% of train slurp_ids (seed 42), so all recordings
    # of one utterance stay together. See RUN_LOG (Phase 2) for why this and
    # not a speaker-disjoint hold-out.
    train_ids = sorted(json.loads(l)["slurp_id"]
                       for l in open(ann / "train.jsonl", encoding="utf-8"))
    rng = random.Random(SEED)
    calib_ids = set(rng.sample(train_ids, round(CALIB_FRACTION * len(train_ids))))

    rows = []
    for official, fname in [("train", "train.jsonl"), ("dev", "devel.jsonl"), ("test", "test.jsonl")]:
        for line in open(ann / fname, encoding="utf-8"):
            d = json.loads(line)
            pairs = [[t.strip(), v.strip()] for t, v in _SLURP_ENT.findall(d["sentence_annotation"])]
            split = "calib" if official == "train" and d["slurp_id"] in calib_ids else official
            for rec in d["recordings"]:
                f = rec["file"]
                rows.append({
                    "id": f.rsplit(".", 1)[0],
                    "corpus": "slurp",
                    "split": split,
                    "audio_path": str(audio_dir / f),
                    "gold_text": d["sentence"],
                    # Canonical SLURP intent is scenario_action (60 labels). The
                    # raw "intent" field drops the scenario prefix in 229
                    # utterances ("query" for weather_query etc.); kept as intent_raw.
                    "gold_intent": f"{d['scenario']}_{d['action']}",
                    "intent_raw": d["intent"],
                    "gold_slots": _slots_from_pairs(pairs),
                    "speaker_id": usrid.get(f),
                    "device": "headset" if f.endswith("-headset.flac") else "far_field",
                    "scenario": d["scenario"],
                    "gold_entities": pairs,
                    "gold_annotation": d["sentence_annotation"],
                    "slurp_id": d["slurp_id"],
                    "official_split": official,
                    "action": d["action"],
                })
    # A recording linked to more than one utterance has no single gold label
    # (one such clip in SLURP train: audio-1502309360-headset). Drop it.
    n = Counter(r["id"] for r in rows)
    dup = sorted(k for k, v in n.items() if v > 1)
    if dup:
        print(f"dropping {len(dup)} clip id(s) linked to several utterances: {dup}")
        rows = [r for r in rows if n[r["id"]] == 1]
    _write("slurp", rows)
    return rows


# ----------------------------------------------------------------------
# Timers and Such (real-speech part only)
# ----------------------------------------------------------------------
def build_timers():
    base = DATASETS / "timers_and_such"
    raw = {}
    for official in ["train", "dev", "test"]:
        with open(base / f"{official}-real.csv", newline="", encoding="utf-8") as fh:
            raw[official] = list(csv.DictReader(fh))

    # Calibration hold-out: 20% of train speakers (speaker ids exist here and
    # the official splits are speaker-disjoint, so this matches test conditions).
    speakers = sorted({r["speakerId"] for r in raw["train"]})
    rng = random.Random(SEED)
    calib_spk = set(rng.sample(speakers, round(CALIB_FRACTION * len(speakers))))

    rows = []
    for official, recs in raw.items():
        for r in recs:
            sem = ast.literal_eval(r["semantics"])
            slots = {k: (v.strip() if isinstance(v, str) else v) for k, v in sem["slots"].items()}
            split = "calib" if official == "train" and r["speakerId"] in calib_spk else official
            rows.append({
                "id": Path(r["path"]).stem,
                "corpus": "timers",
                "split": split,
                "audio_path": str(base / r["path"]),
                "gold_text": r["transcription"],
                "gold_intent": sem["intent"],
                "gold_slots": slots,
                "speaker_id": r["speakerId"],
                "device": None,
                "scenario": sem["intent"],
                "gold_entities": [[k, v] for k, v in slots.items()],
                "official_split": official,
            })
    _write("timers", rows)
    return rows


# ----------------------------------------------------------------------
# STOP (natural speech). Test has audio; train/eval are text only (lexicon, k).
# ----------------------------------------------------------------------
def parse_seqlogical(s):
    """'[IN:A w [SL:B w [IN:C w ] ] ]' -> nested (label, children) tree."""
    toks = s.replace("[", " [").replace("]", " ] ").split()
    stack = [("ROOT", [])]
    for t in toks:
        if t.startswith("[IN:") or t.startswith("[SL:"):
            node = (t[1:], [])
            stack[-1][1].append(node)
            stack.append(node)
        elif t == "]":
            stack.pop()
        else:
            stack[-1][1].append(t)
    return stack[0][1][0] if stack[0][1] and isinstance(stack[0][1][0], tuple) else ("IN:UNKNOWN", [])


def _words(node):
    out = []
    for c in node[1]:
        out += _words(c) if isinstance(c, tuple) else [c]
    return out


def _intents(node, depth=0, out=None):
    """All intents in pre-order with their depth (nesting level)."""
    out = [] if out is None else out
    if node[0].startswith("IN:"):
        out.append((node[0], depth))
        depth += 1
    for c in node[1]:
        if isinstance(c, tuple):
            _intents(c, depth, out)
    return out


def build_stop():
    base = DATASETS / "stop" / "extracted" / "stop"
    rows = []
    for fname, split in [("train", "train"), ("eval", "dev"), ("test", "test")]:
        with open(base / "manifests" / f"{fname}.tsv", newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                tree = parse_seqlogical(r["seqlogical"])
                pairs = [[c[0], " ".join(_words(c))] for c in tree[1]
                         if isinstance(c, tuple) and c[0].startswith("SL:")]
                ints = _intents(tree)
                # The global manifest names test_0's folders "<domain>_test_0"; on disk
                # they are "<domain>_test" (test_1 is consistent). Same files, verified.
                fid = re.sub(r"^((?:test|eval)_\d)/(\w+?_(?:test|eval))_\d/", r"\1/\2/", r["file_id"])
                path = base / fid
                labels = " ".join(re.findall(r"\[((?:IN|SL):[A-Z_]+)", r["seqlogical"]))
                rows.append({
                    "id": r["file_id"].rsplit(".", 1)[0].replace("/", "_"),
                    "corpus": "stop", "split": split,
                    "audio_path": str(path) if split == "test" else None,
                    "gold_text": r["utterance"],
                    "gold_intent": tree[0],
                    "gold_slots": _slots_from_pairs(pairs),
                    "speaker_id": None,                  # not in the STOP manifests
                    "device": None,
                    "scenario": r["domain"],
                    "gold_parse": r["seqlogical"],
                    "gold_entities": pairs,
                    "gold_intents_nested": ints,         # [(intent, depth)] pre-order
                    "n_intents": len(ints),
                    # recordings of one utterance: same normalised words + same labels
                    "utt_key": normalise(r["utterance"]) + " | " + labels,
                    "take": r["file_id"].split("/")[0],
                })
    # test rows whose audio is missing are dropped (counted in the log)
    missing = [r for r in rows if r["split"] == "test" and not Path(r["audio_path"]).exists()]
    if missing:
        print(f"dropping {len(missing)} test rows without audio")
        bad = {r["id"] for r in missing}
        rows = [r for r in rows if r["id"] not in bad]
    _write("stop", rows)
    return rows


# ----------------------------------------------------------------------
BUILDERS = {"slurp": build_slurp, "timers": build_timers, "stop": build_stop}


def count_rows(corpus, rows, with_hours=True):
    """Per split: utterances (distinct gold utterances), clips, speakers, hours."""
    by = defaultdict(list)
    for r in rows:
        by[r["split"]].append(r)
    out = []
    for split, rs in sorted(by.items()):
        utt_key = "slurp_id" if corpus == "slurp" else "utt_key" if "utt_key" in rs[0] else "id"
        spk = {r["speaker_id"] for r in rs if r["speaker_id"] is not None}
        present = [r for r in rs if r.get("dur_s") is not None]
        hours = None
        if with_hours and present and len(present) == len(rs):
            hours = round(sum(r["dur_s"] for r in rs) / 3600, 2)
        dev = Counter(r["device"] for r in rs)
        out.append({"corpus": corpus, "split": split,
                    "utterances": len({r[utt_key] for r in rs}), "clips": len(rs),
                    "clips_with_audio": len(present),
                    "speakers": len(spk) if spk else None, "hours": hours,
                    "devices": ";".join(f"{k}:{v}" for k, v in sorted(dev.items(), key=str))})
    return out


def main():
    wanted = sys.argv[1:] or list(BUILDERS)
    counts = []
    if COUNTS.exists():
        with open(COUNTS, newline="") as fh:
            counts = [r for r in csv.DictReader(fh) if r["corpus"] not in wanted]
    for c in wanted:
        rows = BUILDERS[c]()
        counts += count_rows(c, rows)
    COUNTS.parent.mkdir(parents=True, exist_ok=True)
    fields = ["corpus", "split", "utterances", "clips", "clips_with_audio", "speakers", "hours", "devices"]
    with open(COUNTS, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(counts)
    for r in counts:
        print(r)


if __name__ == "__main__":
    main()
