"""
Spoken-feedback text generation — the design paper's Verification and
Feedback layer. Produces a short natural-language string; wiring it to
an offline TTS engine (e.g. pyttsx3) is one line at the call site and is
left out here so the prototype has no audio dependency.
"""

from typing import List


def for_success(intents: List[str], log: List[dict]) -> str:
    steps = ", then ".join(i.replace("_", " ") for i in intents)
    return f"Done — I {steps}."


def for_no_parse(reasons: List[str]) -> str:
    reason = reasons[0] if reasons else "I didn't recognise a command in that."
    return f"I couldn't map that to an action ({reason}). Could you rephrase it?"


def for_tier_b(message: str) -> str:
    return message


def for_failure(intents: List[str], error: str) -> str:
    return f"I started {', '.join(i.replace('_', ' ') for i in intents)} but stopped: {error}"
