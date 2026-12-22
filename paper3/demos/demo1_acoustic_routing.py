#!/usr/bin/env python3
"""
DEMO 1 — Contribution 1: routing on the recognizer's own uncertainty.

Takes ONE command and runs it under three acoustic conditions. The
words you said are identical every time. What the recognizer hears, how
confident it reports itself to be, and therefore where the router sends
it, are not.

This is the "Monday quiet room / Tuesday noisy room" case: a text-only
router sees the same input in all three rows and cannot behave
differently. Ours can, because it has a signal text systems never get.

    python demos/demo1_acoustic_routing.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from aria.asr_sim import degrade, simulate
from aria.pipeline import Pipeline

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "employees.csv")

COMMANDS = [
    "filter finance and generate report",
    "show employees in it",
    "rank top 3 employees by performance",
]


def main():
    pipe = Pipeline(DATA)
    print("=" * 78)
    print("DEMO 1 — same spoken command, different acoustic conditions")
    print("=" * 78)
    print("Acoustic values are SIMULATED (see aria/asr_sim.py). They show the")
    print("mechanism working; they are not evidence about real speech.\n")

    for cmd in COMMANDS:
        print(f'You say: "{cmd}"')
        print(f"  {'condition':<12} {'avg_logprob':>12} {'no_speech':>10} "
              f"{'P(A ok)':>9} {'tier':>9}   heard")
        print("  " + "-" * 92)
        for cond in ["clean", "noisy", "very_noisy"]:
            pipe.reset()
            heard = degrade(cmd, cond)
            ac = simulate(cmd, cond)
            r = pipe.handle(heard, condition=cond)
            flag = "" if heard == cmd else "  <- mis-heard"
            print(f"  {cond:<12} {ac.avg_logprob:>12.3f} {ac.no_speech_prob:>10.3f} "
                  f"{r.confidence:>9.3f} {r.tier:>9}   {heard}{flag}")
        print()

    print("Read the tier column. The command never changed — the conditions did,")
    print("and the router responded to them. That decision is unavailable to any")
    print("system that only sees the transcript.")


if __name__ == "__main__":
    main()
