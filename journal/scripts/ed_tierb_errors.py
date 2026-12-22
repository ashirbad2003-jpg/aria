"""E-D: error breakdown of Tier B answers against the gold plan (reviewer 3: repeated slots, exact-match scoring).

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/ed_tierb_errors.py

Each answer falls in exactly one class, checked in this order:
  correct           PLAN, gold intent, slot multiset equal to gold after normalisation (y_plan = 1)
  refuse / clarify / invalid   no plan
  wrong_intent      PLAN with another intent
  repeated_slot_gold  right intent, but the gold plan repeats a slot type (e.g. two dates): a slot dict cannot hold it
  missing_slot      right intent, every predicted slot is in gold, at least one gold slot absent
  extra_slot        right intent, every gold slot predicted, at least one extra slot
  wrong_value       right intent, same slot types as gold, some value differs after normalisation
  mixed             right intent, slot types differ in both directions
For wrong_value it also records whether every predicted value shares at least one word with its gold value
("partial": a span that is too long or too short, rather than a different value). The comparison key (value_key)
already ignores case, punctuation, spaces and ':', and maps number words and clock times, as in every y_plan label.
Sets: every Tier B answer file that exists (sample files now; E-A whole-test files when they arrive).
Writes results/ED/tierb_errors.csv (counts and shares per answer file) and tierb_errors_per_clip.csv.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aria.tier_a import slot_multiset, value_key  # noqa: E402

OUT = ROOT / "results" / "ED"
FILES = {
    "prompt7B_small.en_test": ROOT / "cache/tierb/slurp_qwen2.5-7b-instruct.jsonl",
    "prompt7B_large-v3_test": ROOT / "cache/tierb/slurp_qwen2.5-7b-instruct@large-v3.jsonl",
    "ft7B_small.en_test_A40": ROOT / "cache/tierb/slurp_qwen2.5-7b-ft.jsonl",
    "ft7B_small.en_test_T4": ROOT / "cache_kaggle/tierb/slurp_qwen2.5-7b-ft.jsonl",
    "ft7B_large-v3_test_T4": ROOT / "cache_kaggle/tierb/slurp_qwen2.5-7b-ft@large-v3.jsonl",
    "ft7B_large-v3_test_Q4laptop": ROOT / "cache/latency_journal/tierb.jsonl",
    "ft7B_large-v3_test_all_T4": ROOT / "cache_kaggle/tierb/slurp_test_all_qwen2.5-7b-ft@large-v3.jsonl",
}
CLASSES = ["correct", "refuse", "clarify", "invalid", "wrong_intent", "repeated_slot_gold", "missing_slot",
           "extra_slot", "wrong_value", "mixed"]


def classify(ans, gold_intent, gold_entities):
    t = ans.get("type")
    if t != "PLAN":
        return {"REFUSE": "refuse", "CLARIFY": "clarify"}.get(t, "invalid"), False
    if ans.get("intent") != gold_intent:
        return "wrong_intent", False
    pred = list((ans.get("slots") or {}).items())
    if slot_multiset(pred) == slot_multiset(gold_entities):
        return "correct", False
    gold_types = Counter(t for t, _ in gold_entities)
    if any(n > 1 for n in gold_types.values()):
        return "repeated_slot_gold", False
    pt, gt = set(t for t, _ in pred), set(gold_types)
    if pt < gt:
        return "missing_slot", False
    if pt > gt:
        return "extra_slot", False
    if pt == gt:
        from aria.normalise import normalise_value
        g = {t: v for t, v in gold_entities}
        partial = all(set(normalise_value(v).split()) & set(normalise_value(g[t]).split()) for t, v in pred)
        return "wrong_value", partial
    return "mixed", False


def main():
    man = {r["id"]: r for r in map(json.loads, open(ROOT / "data/manifests/slurp.jsonl", encoding="utf-8"))}
    rows, per_clip = [], []
    for name, path in FILES.items():
        if not path.exists():
            print(f"{name}: no file yet ({path.name})")
            continue
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        c, near = Counter(), 0
        rep_gold = 0
        for r in recs:
            m = man[r["id"]]
            k, nm = classify(r, m["gold_intent"], m["gold_entities"])
            c[k] += 1
            near += nm
            rep_gold += any(n > 1 for n in Counter(t for t, _ in m["gold_entities"]).values())
            per_clip.append({"file": name, "id": r["id"], "class": k, "partial": int(nm)})
        n = len(recs)
        row = {"file": name, "n": n, **{k: c[k] for k in CLASSES}, **{f"{k}_share": round(c[k] / n, 4) for k in CLASSES},
               "wrong_value_partial": near, "gold_has_repeated_slot": rep_gold}
        rows.append(row)
        print(f"{name}: n {n}, " + ", ".join(f"{k} {c[k]}" for k in CLASSES if c[k]) +
              f"; wrong_value with partial overlap {near}; gold with repeated slot types {rep_gold}")
    OUT.mkdir(parents=True, exist_ok=True)
    for fname, data in (("tierb_errors.csv", rows), ("tierb_errors_per_clip.csv", per_clip)):
        with open(OUT / fname, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print("wrote", OUT / "tierb_errors.csv")


if __name__ == "__main__":
    main()
