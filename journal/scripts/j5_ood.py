"""J5: Tier A out-of-domain check: NO_PARSE when only function words matched the trigger lexicon.

    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/j5_ood.py dev     # choose the variant (dev data only)
    "D:/voice rag/aria_p3/.venv/Scripts/python.exe" scripts/j5_ood.py test    # score the chosen variant once

Why: Tier A says NO_PARSE only if no token is a trigger lemma of any intent, and the lexicon holds function words.
Tier A itself is not changed here: the rule is applied after parse(), and a clip it fires on becomes NO_PARSE (the
route rule then sends it to Tier B).

Variants (2 x 2 x 2 = 8):
  words  pos   function word = spaCy POS in ADP AUX CCONJ DET PART PRON SCONJ INTJ PUNCT
         stop  function word = token or lemma in spaCy's English stop list (note: it holds "call", "show", "give")
  scope  any   a content word that is a trigger of ANY intent counts as a match
         pred  only triggers of the PREDICTED intent count
  slot   yes   a filled slot of the predicted intent also counts as a content match; no: triggers only
Data:
  in-domain      SLURP, large-v3 transcripts (runs/lv3_full); cost = share of clips whose correct plan (y_exec) is lost
  out-of-domain  HR    Paper 2's HR commands, text only: the 40 of data/ft/ft_meta.json for dev, the 17 held out for test
                 SVA   Svarah general Indian-English speech, small.en transcripts (gate applied): id-prefix groups, half
                       dev / half test (seed 42). Svarah has no domain labels, and some clips are assistant requests, so
                       this is a proxy for out-of-domain speech, not a labelled set.
Choice (fixed before looking at test): highest mean of the two dev OOD NO_PARSE rates among variants whose dev in-domain
y_exec loss is <= 0.005; ties -> lower loss. If none qualifies, no rule is adopted.
Writes results/J5/{dev_variants.csv, choice.json, test.csv, test_intents.csv}.
"""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aria.tier_a import TierA  # noqa: E402

LV3 = ROOT / "runs" / "lv3_full"
OUT = ROOT / "results" / "J5"
SEED, MAX_LOSS, GATE = 42, 0.005, 0.8
CLOSED = {"ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ", "INTJ", "PUNCT"}
VARIANTS = [(w, s, f) for w in ("pos", "stop") for s in ("any", "pred") for f in ("yes", "no")]


def stop_words():
    from spacy.lang.en.stop_words import STOP_WORDS
    return STOP_WORDS


STOP = stop_words()


def rule_fires(p, tier, words, scope, slot):
    """True if the parse rests on function words only (so it should be NO_PARSE)."""
    if p.no_parse:
        return False
    if slot == "yes" and p.slots:
        return False
    for tok, lem, pos in zip(p.tokens, p.lemmas, p.pos):
        hit = tier.weights.get(lem, {})
        if not (hit if scope == "any" else p.intent in hit):
            continue
        function = pos in CLOSED if words == "pos" else (tok in STOP or lem in STOP)
        if not function:
            return False
    return True


def hr(which):
    import runpy
    meta = json.loads((ROOT / "data/ft/ft_meta.json").read_text(encoding="utf-8"))
    ids = set(meta["hr_refuse_train_ids" if which == "dev" else "hr_refuse_heldout_ids"])
    cmds = runpy.run_path(str(ROOT / "data/command_inventory.py"))["COMMANDS"]
    return [c["text"] for c in cmds if c["id"] in ids]


def svarah(which):
    recs = [json.loads(l) for l in open(ROOT / "cache/asr/svarah.jsonl", encoding="utf-8")]
    recs = [r for r in recs if r["text"].strip() and r["p_ns"] < GATE]
    groups = sorted({r["id"].split("_")[0] for r in recs})
    random.Random(SEED).shuffle(groups)
    keep = set(groups[: len(groups) // 2] if which == "dev" else groups[len(groups) // 2:])
    return [r["text"] for r in recs if r["id"].split("_")[0] in keep], len(keep)


def slurp(which):
    d = pd.read_parquet(LV3 / "cache/features/slurp.parquet")
    return d[(d.split == which) & (d.gate_pass == 1)].reset_index(drop=True)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


def evaluate(tier, which, variants):
    dom = slurp(which)
    P = [tier.parse(t) for t in dom.asr_text]
    assert [p.no_parse for p in P] == (dom.no_parse == 1).tolist(), "parses differ from the cached features"
    y = dom.y_exec.to_numpy(int)
    sva, n_groups = svarah(which)
    ood = {"HR": [tier.parse(t) for t in hr(which)], "SVA": [tier.parse(t) for t in sva]}
    print(f"{which}: SLURP {len(P)}, HR {len(ood['HR'])}, Svarah {len(ood['SVA'])} ({n_groups} id groups)")
    rows = []
    for v in variants:
        f = np.zeros(len(P), bool) if v is None else np.array([rule_fires(p, tier, *v) for p in P])
        row = {"split": which, "words": v[0] if v else "none", "scope": v[1] if v else "none", "slot": v[2] if v else "none",
               "slurp_n": len(P), "slurp_y_exec_before": round(float(y.mean()), 4),
               "slurp_y_exec_after": round(float((y * ~f).mean()), 4),
               "slurp_y_exec_loss": round(float((y * f).mean()), 5),
               "slurp_fired": int(f.sum()), "slurp_fired_correct_plan_lost": int(y[f].sum()),
               "slurp_wrong_plans": int((y[~np.array([p.no_parse for p in P])] == 0).sum()),
               "slurp_fired_wrong_plan_stopped": int((y[f] == 0).sum())}
        for k, ps in ood.items():
            base = np.array([p.no_parse for p in ps])
            after = base | (np.zeros(len(ps), bool) if v is None else np.array([rule_fires(p, tier, *v) for p in ps]))
            row.update({f"{k}_n": len(ps), f"{k}_no_parse_before": round(float(base.mean()), 4),
                        f"{k}_no_parse_after": round(float(after.mean()), 4)})
        rows.append(row)
    return rows, P, ood


def main():
    tier = TierA.load(LV3 / "domains/slurp")
    if sys.argv[1] == "dev":
        rows, _, ood = evaluate(tier, "dev", [None] + VARIANTS)
        write_csv(OUT / "dev_variants.csv", rows)
        ok = [r for r in rows[1:] if r["slurp_y_exec_loss"] <= MAX_LOSS]
        best = max(ok, key=lambda r: ((r["HR_no_parse_after"] + r["SVA_no_parse_after"]) / 2,
                                      -r["slurp_y_exec_loss"])) if ok else None
        (OUT / "choice.json").write_text(json.dumps({"rule": "see scripts/j5_ood.py docstring", "max_loss": MAX_LOSS,
                                                     "chosen": best}, indent=1))
        for r in rows:
            print({k: v for k, v in r.items() if k not in ("split", "slurp_n", "HR_n", "SVA_n")})
        print("CHOSEN", best and (best["words"], best["scope"], best["slot"]))
        # diagnostic (dev): which content triggers keep out-of-domain text parsed
        c = Counter()
        for p in ood["SVA"]:
            c.update({l for l, q in zip(p.lemmas, p.pos) if tier.weights.get(l) and q not in CLOSED})
        print("top content triggers in Svarah dev:", c.most_common(25))
    else:
        ch = json.loads((OUT / "choice.json").read_text())["chosen"]
        v = (ch["words"], ch["scope"], ch["slot"]) if ch else None
        rows, _, ood = evaluate(tier, "test", [None] + ([v] if v else []))
        write_csv(OUT / "test.csv", rows)
        for r in rows:
            print(r)
        it = []
        for k, ps in ood.items():
            left = Counter(p.intent for p in ps if not p.no_parse and not (v and rule_fires(p, tier, *v)))
            it += [{"set": k, "intent": i, "n": n} for i, n in left.most_common()]
        write_csv(OUT / "test_intents.csv", it)
        print("intents still predicted for out-of-domain text:", [(r["set"], r["intent"], r["n"]) for r in it][:24])


if __name__ == "__main__":
    main()
