"""J3/J4 Tier B on large-v3 transcripts: the fine-tuned 7B Tier B, Kaggle run (2 x T4, fp16) of lab/kaggle_tierb.py.

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/j4_tierb_lv3.py

Inputs (the Paper 3 Tier B samples, 600 test + 600 calib clips):
  A40  small.en  cache/tierb/slurp_[calib_]qwen2.5-7b-ft.jsonl              (RunPod, bf16, 1 Dec; used in J1)
  T4   small.en  cache_kaggle/tierb/slurp_[calib_]qwen2.5-7b-ft.jsonl       (Kaggle control)
  T4   large-v3  cache_kaggle/tierb/slurp_[calib_]qwen2.5-7b-ft@large-v3.jsonl
1. Control (hardware): A40 vs T4 on the same small.en text: share of identical answers (type, intent, slots) and
   the paired difference in correct-plan rate. A large difference would mean the T4 numbers are not comparable to J1.
2. Main: large-v3 vs small.en transcripts, both on T4 (only the recogniser differs), paired.
Scoring = Paper 3's tierb.plan_outcome (as in j1_compare.py). Bootstrap: 1,000 resamples of utterances (slurp_id),
seed 42; p = two-sided bootstrap p-value. Writes results/J4/tierb_lv3.csv and results/J4/tierb_lv3_per_clip.csv.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from tierb import plan_outcome  # noqa: E402
from j1_compare import boot_index, load  # noqa: E402

TAG = "qwen2.5-7b-ft"
OUT = ROOT / "results" / "J4"
SETS = {"A40 small.en": ("cache", ""), "T4 small.en": ("cache_kaggle", ""), "T4 large-v3": ("cache_kaggle", "@large-v3")}
PAIRS = [("A40 small.en", "T4 small.en"), ("T4 small.en", "T4 large-v3"), ("A40 small.en", "T4 large-v3")]


def key(a):
    return (a.get("type") or "INVALID", a.get("intent"), tuple(sorted((a.get("slots") or {}).items())))


def main():
    man = {r["id"]: r for r in map(json.loads, open(ROOT / "data" / "manifests" / "slurp.jsonl", encoding="utf-8"))}
    rows, per_clip = [], []
    for split, sample, prefix in [("test", "tierb_sample_slurp.json", "slurp_"),
                                  ("calib", "tierb_sample_slurp_calib.json", "slurp_calib_")]:
        ids = json.loads((ROOT / "data" / "manifests" / sample).read_text())["ids"]
        clusters = np.array([str(man[i]["slurp_id"]) for i in ids])
        boots = boot_index(clusters)
        res, raw = {}, {}
        for label, (folder, suffix) in SETS.items():
            ans = load(ROOT / folder / "tierb" / f"{prefix}{TAG}{suffix}.jsonl")
            missing = [i for i in ids if i not in ans]
            if missing:
                raise SystemExit(f"{split} {label}: {len(missing)} of {len(ids)} answers missing")
            y, typ = [], []
            for i in ids:
                y.append(plan_outcome(ans[i], man[i]["gold_intent"], man[i]["gold_entities"])["y_exec"])
                typ.append(ans[i].get("type") or "INVALID")
            res[label] = (np.array(y), np.array(typ, dtype=object))
            raw[label] = ans
            hw = sorted({str(ans[i].get("hw", "A40 (not recorded)")) for i in ids})
            b = np.array([res[label][0][ix].mean() for ix in boots])
            rows.append({"split": split, "kind": "set", "name": label, "n": len(ids), "hw": "; ".join(hw),
                         "correct_plan_rate": round(float(res[label][0].mean()), 4),
                         "ci_lo": round(float(np.percentile(b, 2.5)), 4), "ci_hi": round(float(np.percentile(b, 97.5)), 4),
                         **{f"{t.lower()}_rate": round(float(np.mean(res[label][1] == t)), 4)
                            for t in ("PLAN", "REFUSE", "CLARIFY", "INVALID")}})
        for a, b_ in PAIRS:
            ya, yb = res[a][0], res[b_][0]
            d = np.array([yb[ix].mean() - ya[ix].mean() for ix in boots])
            p = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
            same = float(np.mean([key(raw[a][i]) == key(raw[b_][i]) for i in ids]))
            rows.append({"split": split, "kind": "pair", "name": f"{b_} minus {a}", "n": len(ids),
                         "correct_plan_rate": round(float(yb.mean() - ya.mean()), 4),
                         "ci_lo": round(float(np.percentile(d, 2.5)), 4), "ci_hi": round(float(np.percentile(d, 97.5)), 4),
                         "p_value": round(p, 4), "identical_answer_share": round(same, 4),
                         "only_second_right": int(((yb == 1) & (ya == 0)).sum()),
                         "only_first_right": int(((yb == 0) & (ya == 1)).sum())})
        for k, i in enumerate(ids):
            per_clip.append({"split": split, "id": i, "slurp_id": clusters[k],
                             **{f"y[{lab}]": int(res[lab][0][k]) for lab in SETS},
                             **{f"type[{lab}]": res[lab][1][k] for lab in SETS}})
    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / "tierb_lv3.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "tierb_lv3_per_clip.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_clip[0]))
        w.writeheader()
        w.writerows(per_clip)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
