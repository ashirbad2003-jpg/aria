"""J1/J2: fine-tuned Tier B (Qwen2.5-7B + QLoRA) vs Paper 3's prompt-only Tier B, paired on the same clips.

    python scripts/j1_compare.py

Clip sets: the Paper 3 Tier B samples (600 test, 600 calib; seed 42, equal counts per R2 decile).
All three models answered the same small.en transcripts. Scoring = Paper 3's tierb.plan_outcome:
correct plan (y_exec) = PLAN with the gold intent and the gold slot multiset after normalisation;
REFUSE / CLARIFY / INVALID = not executed.
Check first: the prompt-only rates must reproduce Paper 3's results/tierb/test_scores.csv (aria_p3, read-only),
otherwise the script stops.
Bootstrap: 1,000 resamples of utterances (slurp_id clusters), seed 42; paired differences on the same resamples;
p = two-sided bootstrap p-value. Test is only evaluated; nothing is fitted here.
Writes results/J1/tierb_compare.csv and results/J1/tierb_per_clip.csv.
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

P3_SCORES = Path(r"D:\voice rag\aria_p3\results\tierb\test_scores.csv")
MODELS = {"3B prompt": "qwen2.5-3b-instruct", "7B prompt": "qwen2.5-7b-instruct", "7B fine-tuned": "qwen2.5-7b-ft"}
P3_NAME = {"3B prompt": "qwen2.5:3b-instruct", "7B prompt": "qwen2.5:7b-instruct"}
SEED, N_BOOT = 42, 1000
OUT = ROOT / "results" / "J1"


def load(path):
    return {d["id"]: d for d in map(json.loads, open(path, encoding="utf-8")) if d}


def boot_index(clusters):
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(SEED)
    return [np.concatenate([members[k] for k in rng.integers(0, len(uniq), len(uniq))]) for _ in range(N_BOOT)]


def main():
    man = {r["id"]: r for r in map(json.loads, open(ROOT / "data" / "manifests" / "slurp.jsonl", encoding="utf-8"))}
    p3 = {(r["model"], r["clip_set"]): r for r in csv.DictReader(open(P3_SCORES)) if r["condition"] == "main"}
    rows, per_clip = [], []
    for split, sample, prefix in [("test", "tierb_sample_slurp.json", "slurp_"),
                                  ("calib", "tierb_sample_slurp_calib.json", "slurp_calib_")]:
        ids = json.loads((ROOT / "data" / "manifests" / sample).read_text())["ids"]
        clusters = np.array([str(man[i]["slurp_id"]) for i in ids])
        boots = boot_index(clusters)
        res = {}
        for label, tag in MODELS.items():
            ans = load(ROOT / "cache" / "tierb" / f"{prefix}{tag}.jsonl")
            missing = [i for i in ids if i not in ans]
            if missing:
                raise SystemExit(f"{split} {label}: {len(missing)} of {len(ids)} answers missing")
            y, yi, typ = [], [], []
            for i in ids:
                o = plan_outcome(ans[i], man[i]["gold_intent"], man[i]["gold_entities"])
                y.append(o["y_exec"])
                yi.append(o["y_intent"])
                typ.append(ans[i].get("type") or "INVALID")
            res[label] = (np.array(y), np.array(yi), np.array(typ, dtype=object))
        for label, (y, yi, typ) in res.items():
            b = np.array([y[ix].mean() for ix in boots])
            row = {"split": split, "model": label, "n": len(ids), "correct_plan_rate": round(y.mean(), 4),
                   "ci_lo": round(float(np.percentile(b, 2.5)), 4), "ci_hi": round(float(np.percentile(b, 97.5)), 4),
                   "intent_correct_rate": round(yi.mean(), 4),
                   **{f"{t.lower()}_rate": round(float(np.mean(typ == t)), 4) for t in ("PLAN", "REFUSE", "CLARIFY")},
                   "invalid_rate": round(float(np.mean(~np.isin(typ, ["PLAN", "REFUSE", "CLARIFY"]))), 4),
                   "wrong_plan_rate": round(float(np.mean((typ == "PLAN") & (y == 0))), 4)}
            if split == "test" and label in P3_NAME:      # must reproduce Paper 3 exactly
                ref = p3[(P3_NAME[label], "600")]
                for k in ("correct_plan_rate", "intent_correct_rate", "refuse_rate", "clarify_rate"):
                    if abs(row[k] - float(ref[k])) > 5e-4:
                        raise SystemExit(f"does not reproduce Paper 3: {label} {k} {row[k]} vs {ref[k]}")
                row["reproduces_paper3"] = "yes"
            rows.append(row)
        ft = res["7B fine-tuned"][0]
        for base in ("7B prompt", "3B prompt"):
            yb = res[base][0]
            d = np.array([ft[ix].mean() - yb[ix].mean() for ix in boots])
            p = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
            rows.append({"split": split, "model": f"7B fine-tuned minus {base}", "n": len(ids),
                         "correct_plan_rate": round(float(ft.mean() - yb.mean()), 4),
                         "ci_lo": round(float(np.percentile(d, 2.5)), 4), "ci_hi": round(float(np.percentile(d, 97.5)), 4),
                         "p_value": round(p, 4), "only_ft_right": int(((ft == 1) & (yb == 0)).sum()),
                         "only_base_right": int(((ft == 0) & (yb == 1)).sum())})
        for k, i in enumerate(ids):
            per_clip.append({"split": split, "id": i, "slurp_id": clusters[k],
                             **{f"y_{t.split()[0]}_{t.split()[1][:2]}": int(res[t][0][k]) for t in MODELS},
                             **{f"type_{t.split()[0]}_{t.split()[1][:2]}": res[t][2][k] for t in MODELS}})
    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / "tierb_compare.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "tierb_per_clip.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_clip[0]))
        w.writeheader()
        w.writerows(per_clip)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
