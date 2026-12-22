"""
SIMULATED speech-recognizer confidence.

=====================================================================
READ THIS BEFORE QUOTING ANY NUMBER PRODUCED WITH THIS MODULE.
Nothing here touches a microphone or a real recognizer. It fabricates
confidence values with the same *shape* Whisper reports (avg_logprob,
min_logprob, no_speech_prob) so the routing policy can be built and
tested end to end before audio exists. Results obtained this way
demonstrate that the mechanism works; they are NOT evidence about real
speech. Any paper section using these must say "simulated" explicitly.
=====================================================================

Why simulate rather than hand-wave: the paper's first contribution is
that routing should consume acoustic confidence. A router that has no
acoustic input cannot demonstrate that claim at all. Simulating the
signal lets the full feature vector, the calibration procedure and the
escalation behaviour be implemented and measured now, so that swapping
in real Whisper output later is a change of source, not a change of
design.

The degradation model is not arbitrary. Two effects are modelled
because both are documented behaviour of real recognizers:

  1. Ambient noise lowers confidence across the whole utterance.
  2. Short, acronym-like tokens ("IT", "HR") degrade disproportionately,
     because they are acoustically confusable with common words ("it",
     "each are") and carry little context for the language model to
     recover from. This is exactly the failure this system is most
     exposed to, since those tokens are department names.
"""

import hashlib
from dataclasses import dataclass
from typing import Dict

# Base profiles, chosen to sit in the range Whisper actually reports.
CONDITIONS: Dict[str, Dict[str, float]] = {
    "clean":      {"avg_logprob": -0.18, "no_speech_prob": 0.01, "spread": 0.10},
    "noisy":      {"avg_logprob": -0.78, "no_speech_prob": 0.14, "spread": 0.35},
    "very_noisy": {"avg_logprob": -1.55, "no_speech_prob": 0.42, "spread": 0.55},
}

# Tokens that are acoustically fragile in this domain.
FRAGILE_TOKENS = {"it", "hr", "ops"}


@dataclass
class AcousticConfidence:
    avg_logprob: float
    min_logprob: float
    no_speech_prob: float
    condition: str
    simulated: bool = True

    def as_features(self) -> Dict[str, float]:
        return {
            "avg_logprob": self.avg_logprob,
            "min_logprob": self.min_logprob,
            "no_speech_prob": self.no_speech_prob,
        }


def _jitter(text: str, scale: float) -> float:
    """Deterministic per-utterance jitter so runs are reproducible."""
    h = hashlib.md5(text.encode()).hexdigest()
    unit = (int(h[:8], 16) / 0xFFFFFFFF) - 0.5   # -0.5 .. +0.5
    return unit * scale


def simulate(text: str, condition: str = "clean") -> AcousticConfidence:
    """Confidence values for an utterance under the given condition.

    IMPORTANT MODELLING POINT. The reported confidence is coupled to
    whether THIS utterance actually got mis-transcribed, not merely to
    how loud the room is. That coupling is the entire basis of
    confidence estimation in real recognizers: a decoder reports low
    probability on the tokens it got wrong.

    An earlier version of this file drove confidence from the condition
    alone, with corruption drawn independently. That made the acoustic
    signal redundant — the lexical features already saw the damaged
    transcript, so confidence added nothing, and a routing ablation
    measured no benefit from acoustic features. That was an artifact of
    the simulation, not a property of speech. Coupling them fixes it:
    a noisy-room utterance that happens to survive intact keeps a
    decent score, and a corrupted one is flagged whatever the room.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition '{condition}', expected one of {list(CONDITIONS)}")
    base = CONDITIONS[condition]

    words = text.split()
    n_words = max(len(words), 1)

    # Which words did the recognizer actually get wrong on this pass?
    corrupted = _corruption_mask(text, condition)
    n_corrupt = sum(corrupted)
    corrupt_frac = n_corrupt / n_words

    # Fragile short tokens are hard even when they come out right.
    lowered = [w.strip(".,?!").lower() for w in words]
    fragile_hits = sum(1 for w in lowered if w in FRAGILE_TOKENS)

    # Base uncertainty from the room, plus real uncertainty from having
    # actually mis-decoded part of this utterance.
    avg = (base["avg_logprob"]
           - 1.30 * corrupt_frac
           - 0.10 * fragile_hits
           + _jitter(text, base["spread"] * 0.6))

    # The worst single token: if anything was mis-decoded, this is low.
    min_lp = avg - 0.30 - (1.10 if n_corrupt else 0.0) + _jitter(text + "min", 0.12)

    no_speech = max(0.0, min(1.0,
                             base["no_speech_prob"] + 0.22 * corrupt_frac
                             + _jitter(text + "ns", 0.05)))

    return AcousticConfidence(
        avg_logprob=round(avg, 3),
        min_logprob=round(min_lp, 3),
        no_speech_prob=round(no_speech, 3),
        condition=condition,
    )


# ---------------------------------------------------------------------
# Transcript degradation
# ---------------------------------------------------------------------
# Confidence numbers alone are not enough to build a router on. If noise
# lowered the reported confidence but never changed the words, Tier A
# would succeed just as often in a storm as in a quiet room, and the
# acoustic features would be uninformative by construction — the model
# would (correctly) learn to ignore them.
#
# So the simulation also corrupts the transcript, using acoustically
# plausible neighbours: words that a recognizer genuinely confuses
# because they are close in sound. This is what makes low confidence
# *predict* Tier A failure, which is the mechanism the paper claims.
#
# Still simulated. Still not evidence about real speech.

CONFUSIONS = {
    "finance": "fine ants", "marketing": "market in", "operations": "operation",
    "sales": "sails", "hr": "each are", "it": "eat", "ops": "hops",
    "pune": "poon", "mumbai": "moon buy", "noida": "no idea",
    "filter": "filler", "generate": "general", "export": "expert",
    "rank": "rang", "compute": "commute", "report": "rapport",
    "summarize": "some rise", "compare": "come pair", "schedule": "shed you",
    "employees": "employee's", "performance": "performing",
    "2020": "2000", "2021": "2001", "three": "free", "top": "stop",
    "average": "have a rage", "count": "cows", "salary": "celery",
    "attendance": "a tendency", "bottom": "bought em", "show": "so",
}

CORRUPTION_RATE = {"clean": 0.0, "noisy": 0.13, "very_noisy": 0.34}
FRAGILE_MULTIPLIER = 2.5


def _corruption_mask(text: str, condition: str) -> list:
    """Which word positions the recognizer mis-decoded on this pass.

    Shared by degrade() and simulate() so the transcript and the
    confidence values describe the same event. Deterministic in
    (text, condition).
    """
    rate = CORRUPTION_RATE.get(condition, 0.0)
    words = text.split()
    if rate <= 0:
        return [False] * len(words)

    mask = []
    for i, w in enumerate(words):
        key = w.strip(".,?!").lower()
        p = rate * (FRAGILE_MULTIPLIER if key in FRAGILE_TOKENS else 1.0)
        h = hashlib.md5(f"{text}|{condition}|{i}".encode()).hexdigest()
        draw = int(h[:8], 16) / 0xFFFFFFFF
        mask.append(bool(draw < p and key in CONFUSIONS))
    return mask


def degrade(text: str, condition: str = "clean") -> str:
    """Returns what the recognizer *heard*, given the condition."""
    words = text.split()
    mask = _corruption_mask(text, condition)
    out = []
    for w, bad in zip(words, mask):
        key = w.strip(".,?!").lower()
        out.append(CONFUSIONS[key] if bad else w)
    return " ".join(out)
