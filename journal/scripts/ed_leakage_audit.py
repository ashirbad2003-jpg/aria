"""E-D: leakage audit (reviewer 1, point 1): what the evaluation clips share with the data each model was fitted on.

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/ed_leakage_audit.py

For each corpus and evaluation split it counts:
  - clips / utterances whose normalised gold text also occurs in the text the parser was induced from (train);
  - speakers of the evaluation clips that also speak in train (where speaker ids exist);
  - for STOP's router split (60/20/20 of the transcribed test clips, by utterance): utterance overlap between the
    router's train / calib / test parts (must be 0) and text overlap of each part with STOP's official train text.
  - the fine-tuned LLM's training texts (data/ft/slurp_train.jsonl: SLURP train gold texts + train transcripts): share
    of SLURP test clips whose gold text occurs among them.
Writes results/ED/leakage_audit.csv.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aria.normalise import normalise  # noqa: E402

OUT = ROOT / "results" / "ED"


def load(corpus):
    return [json.loads(l) for l in open(ROOT / "data" / "manifests" / f"{corpus}.jsonl", encoding="utf-8")]


def row(corpus, part, rows, train_text, train_spk, utt_key):
    n = len(rows)
    in_train = sum(normalise(r["gold_text"]) in train_text for r in rows)
    utts = {utt_key(r): normalise(r["gold_text"]) for r in rows}
    u_in = sum(t in train_text for t in utts.values())
    spk = {r.get("speaker_id") for r in rows if r.get("speaker_id")}
    return {"corpus": corpus, "eval_part": part, "clips": n, "clips_text_in_train": in_train,
            "clips_text_in_train_share": round(in_train / n, 4) if n else None,
            "utterances": len(utts), "utterances_text_in_train": u_in,
            "utterances_text_in_train_share": round(u_in / len(utts), 4) if utts else None,
            "speakers": len(spk) if spk else None,
            "speakers_also_in_train": len(spk & train_spk) if spk else None}


def main():
    out = []
    # SLURP: parser induced from train text; routers trained on train clips, calibrated on calib
    s = load("slurp")
    tr = [r for r in s if r["split"] == "train"]
    ttext = {normalise(r["gold_text"]) for r in tr}
    tspk = {r["speaker_id"] for r in tr if r.get("speaker_id")}
    for part in ("calib", "test"):
        out.append(row("slurp", part, [r for r in s if r["split"] == part], ttext, tspk, lambda r: r["slurp_id"]))
    ft = ROOT / "data" / "ft" / "slurp_train.jsonl"
    if ft.exists():
        fttext = {normalise(json.loads(l)["messages"][1]["content"]) for l in open(ft, encoding="utf-8")}
        out.append(row("slurp", "test vs LLM fine-tuning inputs", [r for r in s if r["split"] == "test"], fttext,
                       set(), lambda r: r["slurp_id"]) | {"speakers": None, "speakers_also_in_train": None})
    # Timers and Such: official splits are speaker-disjoint
    t = load("timers")
    tr = [r for r in t if r["split"] == "train"]
    ttext = {normalise(r["gold_text"]) for r in tr}
    tspk = {r["speaker_id"] for r in tr if r.get("speaker_id")}
    for part in ("calib", "test"):
        out.append(row("timers", part, [r for r in t if r["split"] == part], ttext, tspk, lambda r: r["id"]))
    # STOP: parser from official train text; router split inside the transcribed test clips
    st = load("stop")
    ttext = {normalise(r["gold_text"]) for r in st if r["split"] == "train"}
    split = json.loads((ROOT / "data" / "manifests" / "stop_router_split.json").read_text())
    by = defaultdict(list)
    for r in st:
        if r["id"] in split:
            by[split[r["id"]]].append(r)
    key = (lambda r: r.get("utt_key") or r["id"])
    for part in ("train", "calib", "test"):
        out.append(row("stop", f"router {part}", by[part], ttext, set(), key))
    ukeys = {p: {key(r) for r in by[p]} for p in by}
    texts = {p: {normalise(r["gold_text"]) for r in by[p]} for p in by}
    for a, b in (("train", "test"), ("calib", "test"), ("train", "calib")):
        out.append({"corpus": "stop", "eval_part": f"router {a} vs {b}",
                    "utterances": len(ukeys[b]), "utterances_text_in_train": len(ukeys[a] & ukeys[b]),
                    "clips_text_in_train": len(texts[a] & texts[b]),
                    "note": "utterance-key overlap (must be 0); clips_text_in_train column = identical normalised texts"})
    OUT.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in out for k in r}, key=lambda k: list(out[0]).index(k) if k in out[0] else 99)
    with open(OUT / "leakage_audit.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)


if __name__ == "__main__":
    main()
