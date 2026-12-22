"""E3, ASR half: spoken vs dependency order on STOP parses recovered from ASR text.

    python scripts/e3_nested.py

1. Induce the nested-intent detector (aria/nested.py) from STOP TRAIN gold parses;
   tune k and theta on STOP DEV gold text (edge F1 of parent->child intent pairs,
   using the gold top intent so nested detection is tuned on its own).
   Saved as domains/stop/nested.json.
2. For every transcribed STOP clip (5,003): Tier A parses the ASR text (top intent
   + TRIG position), the detector adds nested intents with spoken positions.
   The same is done on the same clips' GOLD text for reference.
3. Per source: structure recovered (top intent and parent->child edges equal to
   gold); among predicted-nested commands, share whose spoken order violates the
   dependency order; executed correctly in spoken vs dependency order
   (aria.executor.run_plan with a mock handler that fails if an input is not
   ready), counted as correct only if the recovered structure equals gold.
   Rows appended to results/E3/order.csv.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aria.executor import Context, ExecutionError, run_plan  # noqa: E402
from aria.nested import NestedDetector, gold_structure  # noqa: E402
from aria.normalise import normalise  # noqa: E402
from aria.tier_a import TRIG, TierA  # noqa: E402

K_GRID = [5, 10, 20, 50, 100, 200, 500]
THETA_GRID = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
OUT = ROOT / "results" / "E3" / "order.csv"


def edge_f1(pairs):
    tp = fp = fn = 0
    for pred, gold in pairs:
        p, g = Counter(pred), Counter(gold)
        tp += sum((p & g).values())
        fp += sum((p - g).values())
        fn += sum((g - p).values())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return (2 * prec * rec / (prec + rec) if prec + rec else 0.0), prec, rec


def execute(nodes, order):
    """nodes: {id: [label, parent_id, pos]}. True iff every step's inputs are ready."""
    ids = sorted(nodes, key=lambda i: (nodes[i][2], i))           # spoken order by position
    prec = {i: {c for c, v in nodes.items() if v[1] == i} for i in nodes}
    done = set()

    def make(i):
        def h(ctx, ents):
            if prec[i] - done:
                raise RuntimeError("input not ready")
            done.add(i)
            return {"ok": True}
        return h
    try:
        run_plan(Context(df_full=None), ids, {}, {i: make(i) for i in ids}, order=order, precedence=prec)
        return True
    except ExecutionError:
        return False


def violates(nodes):
    return any(v[1] is not None and v[2] > nodes[v[1]][2] for v in nodes.values())


def main():
    rows = [json.loads(l) for l in open(ROOT / "data" / "manifests" / "stop.jsonl", encoding="utf-8")]
    seen, train, dev = set(), [], []
    for r in rows:
        if r["split"] in ("train", "dev") and r["utt_key"] not in seen:
            seen.add(r["utt_key"])
            (train if r["split"] == "train" else dev).append(r)
    print(f"train {len(train)} / dev {len(dev)} utterances", flush=True)

    # 1. tune on dev gold text (gold top intent)
    best, grid = None, []
    counts = NestedDetector.count([r["gold_parse"] for r in train])
    print("counted", flush=True)
    dev_items = [(gold_structure(r["gold_parse"]), normalise(r["gold_text"]).split()) for r in dev]
    for k in K_GRID:
        det = NestedDetector.from_counts(counts, k=k)
        for th in THETA_GRID:
            det.theta = th
            pairs = []
            for (top, gedges, _), toks in dev_items:
                pedges, _ = det.detect(toks, top, 0)
                pairs.append((pedges, gedges))
            f1, p, rc = edge_f1(pairs)
            grid.append({"k": k, "theta": th, "edge_f1": round(f1, 4), "precision": round(p, 4), "recall": round(rc, 4)})
            if best is None or f1 > best[0]:
                best = (f1, k, th)
        print(f"k={k}: best so far F1 {best[0]:.4f} (k={best[1]}, theta={best[2]})", flush=True)
    f1, k, th = best
    det = NestedDetector.from_counts(counts, k=k, theta=th)
    (ROOT / "domains" / "stop" / "nested.json").write_text(json.dumps(
        {**det.to_json(), "tuned_on": "STOP dev gold text, edge F1", "dev_edge_f1": round(f1, 4)}, indent=1))
    with open(ROOT / "results" / "E3" / "nested_tuning.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(grid[0]))
        w.writeheader()
        w.writerows(grid)
    print(f"chosen k={k} theta={th} (dev edge F1 {f1:.4f})", flush=True)

    # 2-3. ASR clips and their gold text
    tier = TierA.load(ROOT / "domains" / "stop")
    man = {r["id"]: r for r in rows if r["split"] == "test"}
    asr = {}
    for l in open(ROOT / "cache" / "asr" / "stop.jsonl", encoding="utf-8"):
        d = json.loads(l)
        asr[d["id"]] = d["text"]
    results = []
    for source, get_text in [("STOP ASR text: Tier A + nested detector", lambda cid: asr[cid]),
                             ("STOP gold text (same clips): Tier A + nested detector",
                              lambda cid: man[cid]["gold_text"])]:
        n_gold_nested = n_struct_ok_nested = n_pred_nested = n_violate = 0
        ok_spoken = ok_dep = 0
        n_all = n_struct_ok = 0
        for cid in asr:
            m = man[cid]
            gtop, gedges, _ = gold_structure(m["gold_parse"])
            p = tier.parse(get_text(cid))
            if p.intent is None:
                pedges, pnodes = [], {}
            else:
                tpos = next((i for i, r in enumerate(p.roles) if r == TRIG), 0)
                pedges, pnodes = det.detect(p.tokens, p.intent, tpos)
            struct_ok = p.intent == gtop and pedges == gedges
            n_all += 1
            n_struct_ok += int(struct_ok)
            if pedges:
                n_pred_nested += 1
                n_violate += int(violates(pnodes))
            if gedges:
                n_gold_nested += 1
                n_struct_ok_nested += int(struct_ok)
                ok_spoken += int(struct_ok and execute(pnodes, "spoken"))
                ok_dep += int(struct_ok and execute(pnodes, "dependency"))
        results.append({
            "source": source, "unit": "clip", "n_total": n_all, "n_nested": n_gold_nested,
            "share_spoken_ne_dependency": round(n_violate / n_pred_nested, 4) if n_pred_nested else None,
            "exec_correct_spoken": round(ok_spoken / n_gold_nested, 4),
            "exec_correct_dependency": round(ok_dep / n_gold_nested, 4),
            "by_n_intents": json.dumps({"predicted_nested": n_pred_nested,
                                        "structure_recovered_all": round(n_struct_ok / n_all, 4),
                                        "structure_recovered_gold_nested": round(n_struct_ok_nested / n_gold_nested, 4),
                                        "detector": f"k={k} theta={th} dev_edge_f1={f1:.4f}"})})
        print(results[-1], flush=True)

    old = []
    if OUT.exists():
        with open(OUT, newline="") as fh:
            old = [r for r in csv.DictReader(fh) if r["source"] not in {r["source"] for r in results}]
    fields = ["source", "unit", "n_total", "n_nested", "share_spoken_ne_dependency",
              "exec_correct_spoken", "exec_correct_dependency", "by_n_intents"]
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(old + results)


if __name__ == "__main__":
    main()
