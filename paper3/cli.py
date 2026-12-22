#!/usr/bin/env python3
"""
ARIA prototype — command REPL.

    python cli.py                 # typed input, no acoustic signal
    python cli.py --condition noisy       # attach simulated recognizer noise
    python cli.py --condition very_noisy

Inside the REPL:
    :clean / :noisy / :very_noisy / :typed   switch condition mid-session
    :spoken / :dependency                     switch execution ordering
    :state                                    show current settings
    quit                                      exit

Commands are typed as if already transcribed. With a condition set, the
text is additionally passed through a SIMULATED recognizer that may
mis-hear words and reports confidence values — see aria/asr_sim.py.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from aria.asr_sim import degrade, simulate
from aria.pipeline import Pipeline

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "employees.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=["typed", "clean", "noisy", "very_noisy"],
                    default="typed", help="simulated acoustic condition")
    args = ap.parse_args()

    condition = None if args.condition == "typed" else args.condition
    order = "dependency"

    pipe = Pipeline(DATA_PATH)
    print("ARIA prototype. Type a command, ':state' for settings, 'quit' to exit.")
    print(f"condition={args.condition}  order={order}\n")

    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        low = text.lower()
        if low in ("quit", "exit"):
            break

        if low in (":clean", ":noisy", ":very_noisy"):
            condition = low[1:]
            print(f"  condition -> {condition}\n")
            continue
        if low == ":typed":
            condition = None
            print("  condition -> typed (no acoustic signal)\n")
            continue
        if low in (":spoken", ":dependency"):
            order = low[1:]
            print(f"  execution order -> {order}\n")
            continue
        if low == ":state":
            print(f"  condition={condition or 'typed'}  order={order}\n")
            continue

        heard = degrade(text, condition) if condition else text
        if heard != text:
            print(f'  (recognizer heard: "{heard}")')

        r = pipe.handle(heard, condition=condition, order=order)

        if r.acoustic:
            ac = r.acoustic
            print(f"  acoustic: avg_logprob={ac['avg_logprob']} "
                  f"min={ac['min_logprob']} no_speech={ac['no_speech_prob']}")
        print(f"  tier={r.tier}  P(Tier A ok)={r.confidence}  "
              f"intents={r.intents}  latency={r.latency_ms}ms"
              f"{'' if r.calibrated else '  [UNCALIBRATED]'}")
        for reason in r.reasons:
            print(f"    · {reason}")
        for step in r.log:
            print(f"    - {step['intent']}: {step['status']} ({step['detail']})")
        print(f"  ARIA: {r.message}\n")


if __name__ == "__main__":
    main()
