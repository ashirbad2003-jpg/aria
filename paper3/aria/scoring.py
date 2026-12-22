"""
Execution-outcome scoring — the measurement side of contribution 2.

Two different questions get asked about the same run:

  intent_ok    — did we recover the right set of intents?
  execution_ok — did the run produce the right ROWS?

They are not the same question, and the gap between them is the point.
A run can recover the right intents and still write the wrong table
(a dropped slot, a mis-ordered step), and it will report success while
doing it. Those are the silent failures: invisible to anything that
grades the response text, obvious once you check the data.
"""

from typing import Dict, List, Tuple


def collect_outputs(log: List[dict]) -> Dict[str, object]:
    """Flattens a run log into {"<intent>.<key>": value} for comparison."""
    seen: Dict[str, object] = {}
    for step in log:
        detail = step.get("detail")
        if isinstance(detail, dict):
            for k, v in detail.items():
                seen[f"{step['intent']}.{k}"] = v
    return seen


def check_execution(log: List[dict], expected: Dict) -> Tuple[bool, List[str]]:
    """Returns (ok, list of human-readable mismatches)."""
    if not expected:
        return True, []
    seen = collect_outputs(log)
    problems: List[str] = []
    for key, want in expected.items():
        if key not in seen:
            problems.append(f"{key}: never produced")
            continue
        got = seen[key]
        if isinstance(want, float) and isinstance(got, (int, float)):
            if abs(float(got) - want) > 0.011:
                problems.append(f"{key}: got {got}, expected {want}")
        elif got != want:
            problems.append(f"{key}: got {got}, expected {want}")
    return (len(problems) == 0), problems
