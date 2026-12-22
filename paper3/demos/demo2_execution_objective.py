#!/usr/bin/env python3
"""
DEMO 2 — Contribution 2: grade the data, not the sentence.

Runs commands where the system reports success and the spoken reply
reads perfectly, while the table it produced is wrong. Anything scoring
the response text marks these as passes. Checking the rows catches them.

    python demos/demo2_execution_objective.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from aria.asr_sim import degrade
from aria.pipeline import Pipeline
from aria.scoring import check_execution

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data", "employees.csv")
CASES = os.path.join(HERE, "..", "tests", "test_commands.json")


def main():
    cases = json.load(open(CASES))
    pipe = Pipeline(DATA)

    print("=" * 78)
    print("DEMO 2 — what the reply says vs what the data shows")
    print("=" * 78)
    print()

    silent = []
    checked = 0

    for cond in ["clean", "noisy", "very_noisy"]:
        for case in cases:
            if case["expect_no_parse"] or not case["expected_execution"]:
                continue
            pipe.reset()
            heard = degrade(case["text"], cond)
            r = pipe.handle(heard, condition=cond)
            if r.tier != "A" or not r.ok:
                continue
            checked += 1
            ok, problems = check_execution(r.log, case["expected_execution"])
            if not ok:
                silent.append((cond, case["text"], heard, r.message, problems))

    print(f"Commands that ran on Tier A and reported success: {checked}")
    print(f"Of those, wrong in the data: {len(silent)}\n")

    for cond, said, heard, message, problems in silent:
        print(f"[{cond}]")
        print(f'  you said     : "{said}"')
        if heard != said:
            print(f'  system heard : "{heard}"')
        print(f'  system replied: "{message}"')
        print(f"  a text-quality metric scores this: PASS (fluent, confident, no error)")
        print(f"  the data says:")
        for p in problems:
            print(f"      {p}")
        print()

    if not silent:
        print("No silent failures in this run — try re-running after editing a")
        print("handler to drop a slot, and watch this demo catch it while the")
        print("spoken reply stays cheerful.")
        return

    print("-" * 78)
    print("Every case above answered the user with a confident sentence and wrote")
    print("the wrong table. That is why the routing objective is defined on")
    print("execution outcomes: the text signal cannot see any of this.")


if __name__ == "__main__":
    main()
