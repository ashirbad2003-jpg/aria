#!/usr/bin/env python3
"""
DEMO 3 — Contribution 3: multi-intent, executed in dependency order.

Runs the same multi-intent commands twice:

  spoken order     — steps executed in the order the words came out,
                     which is what a system without an execution layer
                     does
  dependency order — topologically sorted against the precedence
                     relation (Algorithm 2)

Both report success. Only one produces the right table.

    python demos/demo3_dependency_order.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from aria.pipeline import Pipeline
from aria.scoring import collect_outputs

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "employees.csv")

# Commands where the words arrive in the wrong order for execution.
COMMANDS = [
    ("generate a report for the marketing team after you filter them",
     "report mentioned first, but it must be built AFTER the filter"),
    ("export it and filter sales",
     "export mentioned first — running it first exports all 60 records"),
    ("filter finance and generate report",
     "already in a workable order; both modes should agree"),
]


def run(pipe, text, order):
    pipe.reset()
    r = pipe.handle(text, order=order)
    return r


def main():
    pipe = Pipeline(DATA)

    print("=" * 78)
    print("DEMO 3 — spoken order vs dependency order")
    print("=" * 78)
    print()

    for cmd, note in COMMANDS:
        print(f'Command: "{cmd}"')
        print(f"  ({note})")

        spoken = run(pipe, cmd, "spoken")
        dep = run(pipe, cmd, "dependency")

        if spoken.tier != "A":
            print(f"  routed to {spoken.tier} — skipping comparison\n")
            continue

        print(f"\n  spoken order    : {' -> '.join(spoken.ordered_intents)}")
        for k, v in sorted(collect_outputs(spoken.log).items()):
            if k.endswith((".rows", ".rows_covered", ".rows_exported")):
                print(f"      {k:<34} {v}")
        print(f'      reply: "{spoken.message}"')

        print(f"\n  dependency order: {' -> '.join(dep.ordered_intents)}")
        for k, v in sorted(collect_outputs(dep.log).items()):
            if k.endswith((".rows", ".rows_covered", ".rows_exported")):
                print(f"      {k:<34} {v}")
        print(f'      reply: "{dep.message}"')

        s_out = collect_outputs(spoken.log)
        d_out = collect_outputs(dep.log)
        differing = [k for k in d_out
                      if k.endswith((".rows_covered", ".rows_exported"))
                      and s_out.get(k) != d_out.get(k)]
        if differing:
            print(f"\n  >>> DIFFERENT RESULTS. Both said 'Done'. "
                  f"Mismatch on: {', '.join(differing)}")
        else:
            print(f"\n  (no difference for this one)")
        print("\n" + "-" * 78 + "\n")

    print("Where the two columns differ, the spoken-order run packaged data that")
    print("had not been narrowed yet — a report describing the whole company, or")
    print("an export of all 60 records. No error was raised in either case.")


if __name__ == "__main__":
    main()
