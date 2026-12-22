"""Correct-plan rate of the laptop Q4_K_M fine-tuned 7B vs the Kaggle T4 fp16 run, same 600 test-sample large-v3 transcripts.

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/j_q4_score.py

Q4  : cache/latency_journal/tierb.jsonl (scripts/j_latency.py tierb; Ollama aria-ft-7b, laptop CPU)
T4  : cache_kaggle/tierb/slurp_qwen2.5-7b-ft@large-v3.jsonl
Scoring = Paper 3's tierb.plan_outcome. Paired bootstrap over slurp_id clusters, 1,000 resamples, seed 42.
Writes results/J4/tierb_q4_vs_t4.csv.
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


def key(a):
    return (a.get("type") or "INVALID", a.get("intent"), tuple(sorted((a.get("slots") or {}).items())))


def main():
    man = {r["id"]: r for r in map(json.loads, open(ROOT / "data" / "manifests" / "slurp.jsonl", encoding="utf-8"))}
    ids = json.loads((ROOT / "data" / "manifests" / "tierb_sample_slurp.json").read_text())["ids"]
    q4 = load(ROOT / "cache" / "latency_journal" / "tierb.jsonl")
    t4 = load(ROOT / "cache_kaggle" / "tierb" / "slurp_qwen2.5-7b-ft@large-v3.jsonl")
    miss = [i for i in ids if i not in q4 or i not in t4]
    if miss:
        raise SystemExit(f"{len(miss)} ids missing")
    y = {n: np.array([plan_outcome(a[i], man[i]["gold_intent"], man[i]["gold_entities"])["y_exec"] for i in ids])
         for n, a in (("Q4", q4), ("T4", t4))}
    types = {n: {} for n in ("Q4", "T4")}
    for n, a in (("Q4", q4), ("T4", t4)):
        for i in ids:
            t = a[i].get("type") or "INVALID"
            types[n][t] = types[n].get(t, 0) + 1
    boots = boot_index(np.array([str(man[i]["slurp_id"]) for i in ids]))
    d = y["Q4"] - y["T4"]
    bd = np.array([d[ix].mean() for ix in boots])
    rows = []
    for n in ("T4", "Q4"):
        b = np.array([y[n][ix].mean() for ix in boots])
        rows.append({"name": n, "n": len(ids), "y_exec": round(float(y[n].mean()), 4),
                     "ci_lo": round(float(np.percentile(b, 2.5)), 4), "ci_hi": round(float(np.percentile(b, 97.5)), 4),
                     "types": json.dumps(types[n])})
    p = 2 * min((bd <= 0).mean(), (bd >= 0).mean())
    rows.append({"name": "Q4 - T4", "n": len(ids), "y_exec": round(float(d.mean()), 4),
                 "ci_lo": round(float(np.percentile(bd, 2.5)), 4), "ci_hi": round(float(np.percentile(bd, 97.5)), 4),
                 "types": json.dumps({"p_boot": round(float(min(p, 1.0)), 3),
                                      "identical_answers": int(sum(key(q4[i]) == key(t4[i]) for i in ids)),
                                      "only_Q4_right": int(((y["Q4"] == 1) & (y["T4"] == 0)).sum()),
                                      "only_T4_right": int(((y["Q4"] == 0) & (y["T4"] == 1)).sum())})})
    out = ROOT / "results" / "J4" / "tierb_q4_vs_t4.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print("wrote", out)


if __name__ == "__main__":
    main()
