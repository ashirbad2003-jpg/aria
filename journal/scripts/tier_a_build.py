"""Phase 4: build a corpus's Tier A (D1) from TRAIN and check it on DEV.

    python scripts/tier_a_build.py slurp

1. Induce from train (split == "train"; calib is held out): trigger lexicon for
   every k in K_GRID, gazetteer, required-slot table.
2. Tune k on dev GOLD text (best intent accuracy, ties -> smaller k).
   Grid: results/tierA/<corpus>_k_tuning.csv
3. Save domains/<corpus>/lexicon.json and schema.json.
4. Score dev gold text (one row per distinct dev utterance) and dev ASR text
   (one row per clip with an ASR result in cache/asr/<corpus>.jsonl), per
   scenario -> results/tierA/dev_accuracy.csv (rows for this corpus replaced).
5. 30 random normalisation pairs (gold and ASR, seed 42)
   -> results/checks/normalisation_sample.csv
"""
import csv
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aria.normalise import normalise  # noqa: E402
from aria.tier_a import (TierA, build_gazetteer, build_schema, mine_triggers,  # noqa: E402
                         outcome, prepare, timers_defaults, timers_vocab)

K_GRID = [3, 5, 10, 15, 20, 30, 50, 100, 200, 1000]
STATS = ["z", "delta"]   # weight/rank statistic, chosen on dev with k
MIN_COUNT = 5
ALPHA0 = 1000.0
SLOTNESS = 0.5
REQUIRED_FRAC = 0.9
SEED = 42


def utterances(rows, key):
    """One row per distinct utterance (SLURP: slurp_id; others: id)."""
    seen, out = set(), []
    for r in rows:
        k = r.get(key, r["id"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def score(tier, items):
    """items: (text, gold_intent, gold_entities, scenario, extra) -> per-row outcomes."""
    res = []
    for text, gi, ge, scen, extra in items:
        p = tier.parse(text)
        res.append({**outcome(p, gi, ge), "scenario": scen, **extra})
    return res


def summarise(res, group):
    by = defaultdict(list)
    for r in res:
        by[r[group]].append(r)
    by["ALL"] = res
    out = []
    for g, rs in sorted(by.items(), key=lambda kv: (kv[0] == "ALL", str(kv[0]))):
        n = len(rs)
        out.append({"group": g, "n": n,
                    "intent_acc": round(sum(r["y_intent"] for r in rs) / n, 4),
                    "y_exec_rate": round(sum(r["y_exec"] for r in rs) / n, 4),
                    "no_parse_rate": round(sum(r["no_parse"] for r in rs) / n, 4)})
    return out


def main():
    corpus = sys.argv[1] if len(sys.argv) > 1 else "slurp"
    key = "slurp_id" if corpus == "slurp" else "utt_key" if corpus == "stop" else "id"
    rows = [json.loads(l) for l in open(ROOT / "data" / "manifests" / f"{corpus}.jsonl", encoding="utf-8")]
    train = utterances([r for r in rows if r["split"] == "train"], key)
    dev_rows = [r for r in rows if r["split"] == "dev"]
    dev = utterances(dev_rows, key)
    t0 = time.time()
    prep, not_found = prepare(train)
    n_ent = sum(len(r["gold_entities"]) for r in train)
    print(f"train utterances {len(train)}; gold slot values not located in normalised text: "
          f"{not_found}/{n_ent} ({time.time() - t0:.0f}s)", flush=True)
    gaz = build_gazetteer(prep, SLOTNESS)
    schema = build_schema(prep, REQUIRED_FRAC)
    # Timers and Such: numeric slot grammar instead of the value gazetteer
    extra = {}
    if corpus == "timers":
        extra = {"filler": "timers",
                 "timers": {"vocab": timers_vocab(prep), "defaults": timers_defaults(prep)}}

    def make(lex):
        return TierA(lex, gaz, schema, **extra)

    dev_items = [(r["gold_text"], r["gold_intent"], r["gold_entities"], r["scenario"], {})
                 for r in dev]
    tune = []
    lexicons = {}
    for stat in STATS:
        for k in K_GRID:
            lex = mine_triggers(prep, k, MIN_COUNT, ALPHA0, stat)
            lexicons[(stat, k)] = lex
            s = summarise(score(make(lex), dev_items), "scenario")[-1]
            tune.append({"stat": stat, "k": k,
                         **{m: s[m] for m in ("n", "intent_acc", "y_exec_rate", "no_parse_rate")}})
            print(f"{stat:5s} k={k:3d}  dev gold: intent {s['intent_acc']:.4f}  "
                  f"y_exec {s['y_exec_rate']:.4f}  no_parse {s['no_parse_rate']:.4f}", flush=True)
    best = max(tune, key=lambda r: (r["intent_acc"], r["y_exec_rate"], -r["k"]))
    stat, k = best["stat"], best["k"]
    out_dir = ROOT / "results" / "tierA"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{corpus}_k_tuning.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tune[0]))
        w.writeheader()
        w.writerows(tune)

    lex = lexicons[(stat, k)]
    blob = {"corpus": corpus, "k": k, "stat": stat, "min_count": MIN_COUNT, "alpha0": ALPHA0,
            "slotness": SLOTNESS, "built_from": "train split only (calib held out)",
            "n_train_utterances": len(train), "triggers": lex, "gazetteer": gaz}
    version = hashlib.sha1(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:12]
    blob["version"] = version
    dom = ROOT / "domains" / corpus
    dom.mkdir(parents=True, exist_ok=True)
    (dom / "lexicon.json").write_text(json.dumps(blob, indent=1), encoding="utf-8")
    (dom / "schema.json").write_text(json.dumps(
        {"corpus": corpus, "lexicon_version": version, "required_frac": REQUIRED_FRAC,
         "intents": schema, **extra}, indent=1), encoding="utf-8")
    print(f"chosen stat={stat} k={k}; lexicon version {version}; gazetteer {len(gaz)} values; "
          f"intents with a required slot: {sum(bool(v['required']) for v in schema.values())}", flush=True)

    tier = make(lex)
    table = [{"corpus": corpus, "input": "gold_text", "unit": "utterance", **r}
             for r in summarise(score(tier, dev_items), "scenario")]

    # ASR text for dev clips that have an ASR result
    cache = ROOT / "cache" / "asr" / f"{corpus}.jsonl"
    asr = {}
    if cache.exists():
        for l in open(cache, encoding="utf-8"):
            try:
                d = json.loads(l)
                asr[d["id"]] = d["text"]
            except json.JSONDecodeError:
                pass
    dev_asr = [r for r in dev_rows if r["id"] in asr]
    if dev_asr:
        items = [(asr[r["id"]], r["gold_intent"], r["gold_entities"], r["scenario"],
                  {"device": r.get("device")}) for r in dev_asr]
        res = score(tier, items)
        table += [{"corpus": corpus, "input": "asr_text", "unit": "clip", **r}
                  for r in summarise(res, "scenario")]
        if any(r["device"] for r in res):
            for r in summarise(res, "device")[:-1]:
                table.append({"corpus": corpus, "input": "asr_text", "unit": "clip",
                              **{**r, "group": f"device={r['group']}"}})
        # the same clips' gold text, for a like-for-like gap
        items_g = [(r["gold_text"], r["gold_intent"], r["gold_entities"], r["scenario"], {})
                   for r in dev_asr]
        s = summarise(score(tier, items_g), "scenario")[-1]
        table.append({"corpus": corpus, "input": "gold_text_same_clips", "unit": "clip",
                      **{**s, "group": "ALL"}})

        rng = random.Random(SEED)
        sample = rng.sample(dev_asr, min(30, len(dev_asr)))
        with open(ROOT / "results" / "checks" / "normalisation_sample.csv", "w", newline="",
                  encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "gold_text", "gold_normalised", "asr_text", "asr_normalised"])
            for r in sample:
                w.writerow([r["id"], r["gold_text"], normalise(r["gold_text"]),
                            asr[r["id"]], normalise(asr[r["id"]])])
    print(f"dev clips with ASR: {len(dev_asr)}", flush=True)

    path = out_dir / "dev_accuracy.csv"
    old = []
    if path.exists():
        with open(path, newline="") as fh:
            old = [r for r in csv.DictReader(fh) if r["corpus"] != corpus]
    fields = ["corpus", "input", "unit", "group", "n", "intent_acc", "y_exec_rate", "no_parse_rate"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(old + table)
    for r in table:
        if r["group"] in ("ALL",) or str(r["group"]).startswith("device="):
            print(r, flush=True)


if __name__ == "__main__":
    main()
