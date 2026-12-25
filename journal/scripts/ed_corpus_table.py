"""Corpus and split table for the journal (Table 3).

    python -I scripts/ed_corpus_table.py

Reads data/manifests/{slurp,stop,timers,svarah}.jsonl, stop_router_split.json and
runs/lv3_ec/results/asr/wer.csv (which clips large-v3 transcribed). Writes
results/ED/corpus_table.csv: one row per corpus x part with recordings,
utterances, speakers, hours (sum of manifest dur_s), headset / far-field counts.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "data" / "manifests"
OUT = ROOT / "results" / "ED" / "corpus_table.csv"


def load(c):
    with open(MAN / f"{c}.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def row(corpus, part, rs, utt_key, use, note=""):
    spk = {r["speaker_id"] for r in rs if r.get("speaker_id")}
    durs = [r["dur_s"] for r in rs if r.get("dur_s") is not None]
    dev = Counter(r.get("device") for r in rs)
    return {
        "corpus": corpus, "part": part, "recordings": len(rs),
        "utterances": len({utt_key(r) for r in rs}),
        "speakers": len(spk) if spk else "",
        "hours": round(sum(durs) / 3600, 2) if len(durs) == len(rs) else "",
        "headset": dev.get("headset", "") if corpus == "slurp" else "",
        "far_field": dev.get("far_field", "") if corpus == "slurp" else "",
        "used_for": use, "note": note,
    }


def main():
    out = []
    slurp = load("slurp")
    uses = {"train": "parser induction, router training, fallback fine-tuning",
            "calib": "isotonic calibration, thresholds, fallback calibration answers",
            "dev": "parser settings, out-of-domain rule, fine-tuning early stop",
            "test": "final scores (once per configuration)"}
    for part in ("train", "calib", "dev", "test"):
        rs = [r for r in slurp if r["split"] == part]
        out.append(row("slurp", part, rs, lambda r: r["slurp_id"], uses[part]))

    stop = load("stop")
    tr = [r for r in stop if r["split"] == "train" and not r["audio_path"]]
    out.append(row("stop", "official train (text only)", tr, lambda r: r["utt_key"],
                   "parser induction and nesting detector", "no audio"))
    dv = [r for r in stop if r["split"] == "dev" and not r["audio_path"]]
    out.append(row("stop", "official dev (text only)", dv, lambda r: r["utt_key"],
                   "parser settings (lexicon size, ranking statistic)", "no audio"))
    split = json.loads((MAN / "stop_router_split.json").read_text(encoding="utf-8"))
    audio = {r["id"]: r for r in stop if r["audio_path"]}
    for part, use in (("train", "router training"), ("calib", "isotonic calibration, thresholds"),
                      ("test", "final scores")):
        rs = [audio[i] for i, p in split.items() if p == part]
        out.append(row("stop", f"official test audio, router {part}", rs, lambda r: r["utt_key"], use,
                       "5,003 test clips sampled by utterance (seed 42), split 60/20/20 by utterance"))

    timers = load("timers")
    tuses = {"train": "parser induction, router training", "calib": "calibration, thresholds",
             "dev": "parser settings", "test": "final scores"}
    for part in ("train", "calib", "dev", "test"):
        rs = [r for r in timers if r["split"] == part]
        out.append(row("timers", part, rs, lambda r: r["id"], tuses[part]))

    sv = load("svarah")
    langs = len({r["meta"]["primary_language"] for r in sv})
    out.append(row("svarah", "all", sv, lambda r: r["id"], "accent robustness, out-of-domain check",
                   f"no intents; {langs} primary languages; no speaker ids in the release"))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print({k: v for k, v in r.items() if k not in ("used_for", "note")})
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
