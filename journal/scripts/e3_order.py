"""E3: spoken order vs dependency order.

    python scripts/e3_order.py gold        # STOP test gold parses + HR case study
    python scripts/e3_order.py asr         # STOP ASR parses (needs the STOP ASR pass + nested Tier A)

STOP: a nested parse [IN:A ... [SL:X [IN:B ...] ] ] means B's result is an input of A,
so B must run first (dependency order: children before parents). Spoken order =
intents sorted by the position of their first *own* word (a word under the intent
that is not inside a nested intent). A command's spoken order is "wrong" when it
puts some parent before one of its children.

Execution: each intent is a step in aria.executor.run_plan with a mock handler
that fails if any of its inputs (child intents) has not run yet. The command
executes correctly when every step succeeds. Both orders are run.

HR case study (Paper 2, demos/demo3 + tests/experiments.py E4 pool): the real HR
pipeline (typed text) in spoken vs dependency order, scored on the resulting rows.

Writes results/E3/order.csv (rows for the given source replaced).
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from aria.executor import Context, ExecutionError, run_plan  # noqa: E402
from build_manifests import parse_seqlogical  # noqa: E402

OUT = ROOT / "results" / "E3" / "order.csv"


def intent_nodes(tree):
    """Pre-order list of (node_id, label, first_own_word_index, parent_node_id)."""
    out, counter = [], defaultdict(int)
    pos = [0]

    def walk(node, parent):
        label = node[0]
        my_id = None
        if label.startswith("IN:"):
            counter[label] += 1
            my_id = f"{label}#{counter[label]}"
            out.append([my_id, label, None, parent])
        idx = len(out) - 1 if my_id else None
        for c in node[1]:
            if isinstance(c, tuple):
                walk(c, my_id if my_id else parent)
            else:
                # a word: it belongs to the nearest enclosing intent
                owner = my_id if my_id else parent
                if owner is not None:
                    rec = next(r for r in out if r[0] == owner)
                    if rec[2] is None:
                        rec[2] = pos[0]
                pos[0] += 1
        return idx

    walk(tree, None)
    for r in out:            # intent with no own words: use its first word overall
        if r[2] is None:
            r[2] = pos[0]
    return out


def analyse_parse(seqlogical):
    nodes = intent_nodes(parse_seqlogical(seqlogical))
    if len(nodes) < 2:
        return None
    ids = [n[0] for n in nodes]
    children = defaultdict(set)
    for nid, _, _, parent in nodes:
        if parent:
            children[parent].add(nid)
    spoken = [n[0] for n in sorted(nodes, key=lambda n: (n[2], ids.index(n[0])))]
    prec = {nid: set(children[nid]) for nid in ids}   # a node's inputs must run before it

    def execute(order):
        done = set()

        def make(nid):
            def handler(ctx, ents):
                missing = prec[nid] - done
                if missing:
                    raise RuntimeError(f"inputs not ready: {sorted(missing)}")
                done.add(nid)
                return {"ok": True}
            return handler
        handlers = {nid: make(nid) for nid in ids}
        try:
            run_plan(Context(df_full=None), spoken, {}, handlers, order=order, precedence=prec)
            return True
        except ExecutionError:
            return False

    wrong = any(spoken.index(c) > spoken.index(p) for p in ids for c in children[p])
    return {"n_intents": len(ids), "depth": max(1 + sum(1 for _ in _ancestors(n, nodes)) for n in nodes),
            "spoken_violates_dependency": int(wrong),
            "exec_ok_spoken": int(execute("spoken")), "exec_ok_dependency": int(execute("dependency"))}


def _ancestors(node, nodes):
    by = {n[0]: n for n in nodes}
    p = node[3]
    while p:
        yield p
        p = by[p][3]


def summarise(rows, source, unit):
    n = len(rows)
    out = {"source": source, "unit": unit, "n_nested": n,
           "share_spoken_ne_dependency": sum(r["spoken_violates_dependency"] for r in rows) / n if n else None,
           "exec_correct_spoken": sum(r["exec_ok_spoken"] for r in rows) / n if n else None,
           "exec_correct_dependency": sum(r["exec_ok_dependency"] for r in rows) / n if n else None}
    by_n = defaultdict(list)
    for r in rows:
        by_n[min(r["n_intents"], 4)].append(r)
    out["by_n_intents"] = json.dumps({f"{k}{'+' if k == 4 else ''}": {
        "n": len(v), "spoken_ne_dep": round(sum(x["spoken_violates_dependency"] for x in v) / len(v), 4)}
        for k, v in sorted(by_n.items())})
    return out


def stop_gold():
    rows = [json.loads(l) for l in open(ROOT / "data" / "manifests" / "stop.jsonl", encoding="utf-8")
            if '"split": "test"' in l]
    per_clip, per_utt, seen = [], [], set()
    n_all_utt = len({r["utt_key"] for r in rows})
    for r in rows:
        a = analyse_parse(r["gold_parse"])
        if a is None:
            continue
        per_clip.append(a)
        if r["utt_key"] not in seen:
            seen.add(r["utt_key"])
            per_utt.append(a)
    res = [summarise(per_utt, "STOP test gold parses", "utterance"),
           summarise(per_clip, "STOP test gold parses", "clip")]
    res[0]["n_total"] = n_all_utt
    res[1]["n_total"] = len(rows)
    return res


def hr_case():
    """Paper 2's HR pipeline on its multi-intent commands (typed text)."""
    import pandas as pd
    from aria.nlp_engine import parse
    from aria.executor import order_intents
    from aria.pipeline import Pipeline
    from aria.scoring import check_execution
    data = ROOT / "data" / "employees.csv"
    cases = json.load(open(ROOT / "tests" / "test_commands.json"))
    pool = [c for c in cases if len(c["expected_intents"]) > 1] + [
        {"text": "export it and filter sales", "expected_intents": ["filter_employees", "export_data"],
         "expected_execution": {"export_data.rows_exported": 11, "filter_employees.rows": 11}},
        {"text": "generate a report for the marketing team after you filter them",
         "expected_intents": ["filter_employees", "generate_report"],
         "expected_execution": {"generate_report.rows_covered": 5, "filter_employees.rows": 5}}]
    pipe = Pipeline(str(data))
    rows = []
    for c in pool:
        p = parse(c["text"])
        wrong = int(list(p.intents) != order_intents(list(p.intents)))
        ok = {}
        for order in ("spoken", "dependency"):
            pipe.reset()
            r = pipe.handle(c["text"], order=order)
            ok[order] = int(r.tier == "A" and check_execution(r.log, c["expected_execution"])[0])
        rows.append({"n_intents": len(p.intents), "spoken_violates_dependency": wrong,
                     "exec_ok_spoken": ok["spoken"], "exec_ok_dependency": ok["dependency"]})
    s = summarise(rows, "HR case study (Paper 2 pool, typed)", "command")
    s["n_total"] = len(pool)
    return [s]


def write(rows, sources):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    old = []
    if OUT.exists():
        with open(OUT, newline="") as fh:
            old = [r for r in csv.DictReader(fh) if r["source"] not in sources]
    fields = ["source", "unit", "n_total", "n_nested", "share_spoken_ne_dependency",
              "exec_correct_spoken", "exec_correct_dependency", "by_n_intents"]
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(old + rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    if sys.argv[1] == "gold":
        rows = stop_gold() + hr_case()
        write(rows, {r["source"] for r in rows})
    else:
        raise SystemExit("asr mode: to be added after the STOP ASR pass (needs nested Tier A)")
