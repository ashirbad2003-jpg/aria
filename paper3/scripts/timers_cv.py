"""B4: speaker-disjoint 5-fold CV over ALL Timers and Such real clips (pooled).

    python scripts/timers_cv.py [--seeds 5]

All 2,151 transcribed real clips (95 speakers) are pooled and split into 5 folds by
speaker (seed 42). For each fold:
  * Tier A is re-induced from the training speakers' GOLD TEXT only (same settings
    as chosen on dev: delta, k from domains/timers/lexicon.json; Timers slot grammar
    and defaults from the fold's train), so no test speaker's text is ever seen;
  * features are recomputed with that Tier A;
  * the training speakers are split 80/20 by speaker (seed 42 + fold) into fit and
    calib; the router is fit on "fit", isotonic + tau on "calib" (inside the fold);
  * evaluated on the held-out fold.
Models: R0, R1, R2, R3 (5 seeds, averaged), R3nolp (5 seeds), and R1/R2 trained on
y_intent (scored on y_exec). Report mean +- std over folds.
Writes results/E1/timers_cv.csv (per fold) and results/E1/timers_cv_summary.csv.
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa: E402

import train_router as T  # noqa: E402
from aria.asr_whisper import GATE_NO_SPEECH  # noqa: E402
from aria.features import ALL11, clip_features  # noqa: E402
from aria.router_p3 import FEATURE_SETS, SEQ_CHANNELS, ece, silent_at_escalation  # noqa: E402
from aria.tier_a import (TierA, build_gazetteer, build_schema, mine_triggers, outcome,  # noqa: E402
                         prepare, timers_defaults, timers_vocab)

SEED = 42
FOLDS = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    lex_full = json.loads((ROOT / "domains" / "timers" / "lexicon.json").read_text(encoding="utf-8"))
    sch_full = json.loads((ROOT / "domains" / "timers" / "schema.json").read_text(encoding="utf-8"))
    risk = json.loads((ROOT / "domains" / "timers" / "risk.json").read_text())["classes"]
    rows = [json.loads(l) for l in open(ROOT / "data" / "manifests" / "timers.jsonl", encoding="utf-8")]
    asr = {d["id"]: d for d in map(json.loads, open(ROOT / "cache" / "asr" / "timers.jsonl", encoding="utf-8"))}
    rows = [r for r in rows if r["id"] in asr]
    speakers = sorted({r["speaker_id"] for r in rows})
    random.Random(SEED).shuffle(speakers)
    fold_of = {s: i % FOLDS for i, s in enumerate(speakers)}
    per_fold = []
    for f in range(FOLDS):
        test_rows = [r for r in rows if fold_of[r["speaker_id"]] == f]
        train_rows = [r for r in rows if fold_of[r["speaker_id"]] != f]
        tr_spk = sorted({r["speaker_id"] for r in train_rows})
        random.Random(SEED + f).shuffle(tr_spk)
        calib_spk = set(tr_spk[:max(1, round(0.2 * len(tr_spk)))])
        # Tier A from the fold's training text only
        prep, _ = prepare(train_rows)
        lex = mine_triggers(prep, lex_full["k"], lex_full["min_count"], lex_full["alpha0"], lex_full.get("stat", "z"))
        tier = TierA(lex, build_gazetteer(prep, lex_full["slotness"]), build_schema(prep, sch_full["required_frac"]),
                     filler="timers", timers={"vocab": timers_vocab(prep), "defaults": timers_defaults(prep)})
        feats, xs = [], {}
        for r in train_rows + test_rows:
            d = asr[r["id"]]
            p = tier.parse(d["text"])
            o = outcome(p, r["gold_intent"], r["gold_entities"])
            fe, X, _ = clip_features(d, p)
            split = "test" if fold_of[r["speaker_id"]] == f else ("calib" if r["speaker_id"] in calib_spk else "train")
            feats.append({"id": r["id"], "split": split, "cluster": r["speaker_id"], **o,
                          "gate_pass": int(bool(d["text"].strip()) and d["p_ns"] < GATE_NO_SPEECH),
                          "risk": risk.get(p.intent, "write"), **{k: fe[k] for k in ALL11}})
            xs[r["id"]] = X
        df = pd.DataFrame(feats)
        pop = df[(df.no_parse == 0) & (df.gate_pass == 1)]
        tr, ca, te = (pop[pop.split == s].reset_index(drop=True) for s in ("train", "calib", "test"))
        y = te.y_exec.to_numpy()
        base = {"fold": f, "n_train": len(tr), "n_calib": len(ca), "n_test": len(te),
                "test_speakers": int(te.cluster.nunique()), "test_y_exec": round(float(y.mean()), 4),
                "tierA_y_exec_all_test_clips": round(float(df[df.split == "test"].y_exec.mean()), 4)}
        variants = [("R0", "y_exec"), ("R1", "y_exec"), ("R2", "y_exec"), ("R3", "y_exec"),
                    ("R3nolp", "y_exec"), ("R1", "y_intent"), ("R2", "y_intent")]
        for model, label in variants:
            seeds = list(range(SEED, SEED + a.seeds)) if model.startswith("R3") else [SEED]
            aucs, briers, eces, sil20 = [], [], [], []
            for sd in seeds:
                if model.startswith("R3"):
                    xs_tr, xs_ca, xs_te = ([xs[i] for i in d_.id] for d_ in (tr, ca, te))
                    m = T.fit_r3(tr, xs_tr, label, 1.0, sd, FEATURE_SETS[model], SEQ_CHANNELS[model])
                    raw_ca, raw_te = T.score_r3(m, ca, xs_ca), T.score_r3(m, te, xs_te)
                else:
                    m = T.fit_lr(tr, FEATURE_SETS[model], label, 1.0, sd)
                    raw_ca, raw_te = T.score_lr(m, ca), T.score_lr(m, te)
                iso, s_ca, s_te, _ = T.calibrate_and_route(raw_ca, ca, raw_te, te, label)
                aucs.append(roc_auc_score(y, raw_te))
                briers.append(brier_score_loss(y, s_te))
                eces.append(ece(s_te, y))
                sil20.append(silent_at_escalation(raw_te, y, 0.2))
            name = model + ("" if label == "y_exec" else "_intentlabel")
            per_fold.append({**base, "model": name, "n_seeds": len(seeds),
                             "auc": round(float(np.mean(aucs)), 4), "auc_seed_std": round(float(np.std(aucs)), 4),
                             "brier": round(float(np.mean(briers)), 4), "ece": round(float(np.mean(eces)), 4),
                             "silent_at_esc20": round(float(np.mean(sil20)), 4)})
            print(f"fold {f} {name:16s} AUC {np.mean(aucs):.4f}", flush=True)
    out = ROOT / "results" / "E1"
    with open(out / "timers_cv.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_fold[0]))
        w.writeheader()
        w.writerows(per_fold)
    d = pd.DataFrame(per_fold)
    summ = d.groupby("model").agg(folds=("fold", "nunique"), auc_mean=("auc", "mean"), auc_std=("auc", "std"),
                                  brier_mean=("brier", "mean"), ece_mean=("ece", "mean"),
                                  silent_at_esc20_mean=("silent_at_esc20", "mean")).round(4).reset_index()
    # paired over folds: mean difference and how many folds agree in sign
    piv = d.pivot(index="fold", columns="model", values="auc")
    extra = []
    for a_, b_ in [("R0", "R1"), ("R1", "R2"), ("R2", "R3"), ("R2", "R3nolp"), ("R3nolp", "R3"),
                   ("R1_intentlabel", "R1"), ("R2_intentlabel", "R2")]:
        diff = piv[b_] - piv[a_]
        extra.append({"model": f"{a_} -> {b_}", "folds": len(diff), "auc_mean": round(float(diff.mean()), 4),
                      "auc_std": round(float(diff.std()), 4), "folds_b_better": int((diff > 0).sum())})
    summ = pd.concat([summ, pd.DataFrame(extra)], ignore_index=True)
    summ.to_csv(out / "timers_cv_summary.csv", index=False)
    print(summ.to_string(index=False))
    print("test y_exec per fold:", d.drop_duplicates("fold")[["fold", "test_speakers", "n_test", "test_y_exec"]].to_dict("records"))


if __name__ == "__main__":
    main()
