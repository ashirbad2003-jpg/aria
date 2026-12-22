"""J1 + J2: build the Tier B fine-tuning data (text only; no audio needed).

    python scripts/ft_data.py        # -> data/ft/{slurp_train,slurp_dev,hr_refuse_heldout}.jsonl + ft_meta.json

Train (SLURP train split only; calibration is held out, as in Paper 3):
  (a) every training utterance's gold text  -> its gold plan
  (b) every transcribed training clip's small.en ASR transcript (Paper 3 cache) -> the gold plan of its utterance,
      so the model learns to map noisy recogniser output to the right plan
  (c) J2: 40 of Paper 2's HR/data commands -> {"type": "REFUSE"}, each 3 times (seed 42). Excluded from the refusal
      set: the 7 commands that are ordinary SLURP requests (C58-C64: flight, weather, email, music, cricket, plus the
      HR-destructive C61/C62 are kept) and the 2 ambiguous scheduling commands C48/C49.
Dev (tuning / early stopping only): dev gold texts + dev ASR transcripts.
Held out: the other 17 HR commands, to measure whether refusing generalises.
Plan format = Paper 3's Tier B format: {"type": "PLAN", "intent": ..., "slots": {slot: value}} (first value per slot
type; a repeated slot type cannot be expressed, the same limitation as Paper 3).
"""
import json
import random
import runpy
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "ft"
SEED = 42
SYSTEM = ("You are Tier B of ARIA, a voice assistant. The user message is a speech-recogniser transcript of one "
          "spoken command (it may contain recognition errors). Reply with JSON only: "
          '{"type": "PLAN", "intent": <intent>, "slots": {<slot>: <value>}} for a request the assistant handles, '
          '{"type": "CLARIFY", "question": <question>} if it is too unclear to act on, or {"type": "REFUSE"} if it is '
          "outside what the assistant can do.")
# Paper 2 HR commands that must NOT be taught as refusals in the SLURP domain
NOT_REFUSE = {"C58": "book a flight (SLURP transport_ticket)", "C59": "weather (SLURP weather_query)",
              "C60": "send an email (SLURP email_sendemail)", "C63": "play music (SLURP play_music)",
              "C64": "cricket result (SLURP qa_factoid/news)", "C48": "ambiguous: scheduling (calendar?)",
              "C49": "ambiguous: run again at month end (calendar/alarm?)"}


def plan(intent, entities):
    slots = {}
    for t, v in entities:
        slots.setdefault(t, v)
    return {"type": "PLAN", "intent": intent, "slots": slots}


def example(text, target, source, ident):
    return {"id": ident, "source": source,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text},
                         {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}]}


def main():
    man = [json.loads(l) for l in open(ROOT / "data" / "manifests" / "slurp.jsonl", encoding="utf-8")]
    asr = {}
    for l in open(ROOT / "cache" / "asr" / "slurp.jsonl", encoding="utf-8"):
        d = json.loads(l)
        asr[d["id"]] = d["text"]
    sets = {"train": [], "dev": []}
    for split in sets:
        rows = [r for r in man if r["split"] == split]
        seen = set()
        for r in rows:                                     # (a) gold text, one per utterance
            if r["slurp_id"] in seen:
                continue
            seen.add(r["slurp_id"])
            sets[split].append(example(r["gold_text"], plan(r["gold_intent"], r["gold_entities"]), "gold",
                                       f"gold-{r['slurp_id']}"))
        for r in rows:                                     # (b) ASR transcripts of the transcribed clips
            t = (asr.get(r["id"]) or "").strip()
            if t:
                sets[split].append(example(t, plan(r["gold_intent"], r["gold_entities"]), "asr_small.en", r["id"]))
    hr = runpy.run_path(str(ROOT / "data" / "command_inventory.py"))["COMMANDS"]
    pool = sorted(c["id"] for c in hr if c["id"] not in NOT_REFUSE)
    rng = random.Random(SEED)
    train_ids = set(rng.sample(pool, 40))
    held = [c for c in hr if c["id"] in set(pool) - train_ids]
    for c in hr:
        if c["id"] in train_ids:
            for k in range(3):                             # (c) J2 refusals, 3x
                sets["train"].append(example(c["text"], {"type": "REFUSE"}, "hr_refuse", f"{c['id']}-{k}"))
    random.Random(SEED).shuffle(sets["train"])
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("slurp_train", sets["train"]), ("slurp_dev", sets["dev"]),
                       ("hr_refuse_heldout", [example(c["text"], {"type": "REFUSE"}, "hr_refuse_heldout", c["id"])
                                              for c in held])):
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {"system_prompt": SYSTEM, "seed": SEED,
            "counts": {k: dict(Counter(r["source"] for r in v)) for k, v in sets.items()},
            "n_heldout_hr": len(held), "hr_refuse_train_ids": sorted(train_ids),
            "hr_refuse_heldout_ids": sorted(c["id"] for c in held), "hr_not_refused": NOT_REFUSE,
            "n_intents_train": len({json.loads(r["messages"][2]["content"]).get("intent") for r in sets["train"]} - {None})}
    (OUT / "ft_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta["counts"]), "| held-out HR", len(held), "| intents in train", meta["n_intents_train"])


if __name__ == "__main__":
    main()
