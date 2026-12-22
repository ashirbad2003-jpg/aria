"""Risk class per intent (D1): read = query/answer, write = anything that changes
state or triggers an action (brief Phase 6: set, create, remove, send, order
and similar). Rules are by the intent's action, listed explicitly.

    python scripts/risk_tags.py slurp timers [stop]

Writes domains/<corpus>/risk.json = {"rule": ..., "classes": {intent: read|write}}.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# SLURP: intent = scenario_action. Actions that only return information.
SLURP_READ_ACTIONS = {"query", "querycontact", "factoid", "definition", "currency", "maths",
                      "stock", "recipe", "convert", "greet", "joke", "quirky", "events",
                      "locations", "movies", "traffic"}
TIMERS = {"SetTimer": "write", "SetAlarm": "write", "SimpleMath": "read", "UnitConversion": "read"}
# STOP intents are IN:VERB_OBJECT; these verbs only return information.
STOP_READ_VERBS = ("GET", "QUESTION", "UNSUPPORTED")


def classes(corpus, intents):
    if corpus == "slurp":
        rule = ("read if the action (text after the scenario prefix) is one of "
                f"{sorted(SLURP_READ_ACTIONS)}; write otherwise (set, remove, add/create, "
                "send, post, order, taxi, ticket, iot device control, volume, music "
                "settings/likes, play_*)")
        return rule, {i: ("read" if i.split("_", 1)[1] in SLURP_READ_ACTIONS else "write")
                      for i in intents}
    if corpus == "timers":
        return "SetTimer/SetAlarm write; SimpleMath/UnitConversion read", {i: TIMERS[i] for i in intents}
    if corpus == "stop":
        rule = f"read if IN:<verb>_... has verb in {STOP_READ_VERBS}; write otherwise"
        return rule, {i: ("read" if i.split(":", 1)[-1].split("_")[0] in STOP_READ_VERBS else "write")
                      for i in intents}
    raise ValueError(corpus)


def main():
    for corpus in sys.argv[1:] or ["slurp", "timers"]:
        dom = ROOT / "domains" / corpus
        intents = sorted(json.loads((dom / "schema.json").read_text(encoding="utf-8"))["intents"])
        rule, cls = classes(corpus, intents)
        (dom / "risk.json").write_text(json.dumps({"rule": rule, "classes": cls}, indent=1),
                                       encoding="utf-8")
        n_w = sum(v == "write" for v in cls.values())
        print(f"{corpus}: {len(cls)} intents, {n_w} write, {len(cls) - n_w} read")
        print("  read:", sorted(i for i, v in cls.items() if v == "read"))


if __name__ == "__main__":
    main()
