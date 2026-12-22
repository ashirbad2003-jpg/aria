"""
Confidence-aware routing policy (Algorithm 1).

This is the paper's first two contributions in code.

Contribution 1 — the feature vector spans BOTH signal sources:
    acoustic (from the recognizer):  avg_logprob, min_logprob, no_speech_prob
    lexical  (from the parse):       trigger_coverage, conjunctions, anaphora, length
  Text-only cascade routers (FrugalGPT, RouteLLM) have no access to the
  first three, because typed input carries no uncertainty.

Contribution 2 — the model is trained against EXECUTION OUTCOMES. The
  label for each training example is "did Tier A actually produce the
  correct table", not "did the response read well". calibrate.py builds
  that training set by running commands and comparing results to ground
  truth. Logistic regression gives the score, isotonic regression makes
  the score an honest probability.

Until calibrate.py has been run, the router falls back to hand-set
weights and says so, because an uncalibrated threshold is precisely the
weakness the paper criticises.
"""

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .nlp_engine import ParsedCommand

FEATURE_ORDER = [
    "avg_logprob", "min_logprob", "no_speech_prob",
    "trigger_coverage", "n_conjunctions", "has_anaphora", "n_tokens_norm",
]

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "router_model.json")

# Fallback weights, used only when no calibrated model exists on disk.
# Signs are the ones the design argues for: higher (less negative)
# log-probability raises confidence, more no-speech probability lowers it.
FALLBACK_WEIGHTS = {
    "avg_logprob": 1.10, "min_logprob": 0.55, "no_speech_prob": -2.20,
    "trigger_coverage": 1.60, "n_conjunctions": -0.25, "has_anaphora": -0.60,
    "n_tokens_norm": -0.40,
}
FALLBACK_BIAS = 1.05

TIER_A_THRESHOLD = 0.55


@dataclass
class RoutingDecision:
    tier: str                    # "A", "B", or "NO_PARSE"
    confidence: float
    reasons: List[str] = field(default_factory=list)
    features: Dict[str, float] = field(default_factory=dict)
    calibrated: bool = False


def build_features(parsed: ParsedCommand, acoustic: Optional[Dict[str, float]]) -> Dict[str, float]:
    f = parsed.features
    # No acoustic source (typed input, no simulation): use neutral-clean
    # placeholders so the vector stays the same shape. Flagged downstream.
    ac = acoustic or {"avg_logprob": -0.18, "min_logprob": -0.53, "no_speech_prob": 0.01}
    return {
        "avg_logprob": ac["avg_logprob"],
        "min_logprob": ac["min_logprob"],
        "no_speech_prob": ac["no_speech_prob"],
        "trigger_coverage": float(f["trigger_coverage"]),
        "n_conjunctions": float(f["n_conjunctions"]),
        "has_anaphora": 1.0 if f["has_anaphora"] else 0.0,
        "n_tokens_norm": min(float(f["n_tokens"]) / 20.0, 1.5),
    }


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + np.exp(-z))


class RouterModel:
    """Loads a calibrated model if calibrate.py has produced one."""

    def __init__(self):
        self.calibrated = False
        self.weights = dict(FALLBACK_WEIGHTS)
        self.bias = FALLBACK_BIAS
        self.iso_x: Optional[List[float]] = None
        self.iso_y: Optional[List[float]] = None
        self._load()

    def _load(self):
        path = os.path.abspath(MODEL_PATH)
        if not os.path.exists(path):
            return
        try:
            with open(path) as fh:
                blob = json.load(fh)
            self.weights = blob["weights"]
            self.bias = blob["bias"]
            self.iso_x = blob.get("isotonic_x")
            self.iso_y = blob.get("isotonic_y")
            self.calibrated = True
        except Exception:
            self.calibrated = False

    def score(self, feats: Dict[str, float]) -> float:
        z = self.bias + sum(self.weights[k] * feats[k] for k in FEATURE_ORDER)
        p = float(_sigmoid(z))
        if self.iso_x and self.iso_y:
            p = float(np.interp(p, self.iso_x, self.iso_y))
        return round(p, 3)


_MODEL = RouterModel()


def reload_model():
    """Re-read the calibrated model from disk (used after calibration)."""
    global _MODEL
    _MODEL = RouterModel()
    return _MODEL


def route(parsed: ParsedCommand, acoustic: Optional[Dict[str, float]] = None) -> RoutingDecision:
    reasons: List[str] = []

    if len(parsed.intents) == 0:
        return RoutingDecision(tier="NO_PARSE", confidence=0.0,
                                reasons=["no recognised trigger lemma in the utterance"],
                                calibrated=_MODEL.calibrated)

    feats = build_features(parsed, acoustic)
    p = _MODEL.score(feats)

    if acoustic is None:
        reasons.append("no acoustic signal — neutral placeholder used")
    else:
        if feats["no_speech_prob"] > 0.30:
            reasons.append(f"high no-speech probability ({feats['no_speech_prob']})")
        if feats["min_logprob"] < -1.60:
            reasons.append(f"a token was recognised with low confidence ({feats['min_logprob']})")

    if parsed.features["has_anaphora"] and "explain_result" not in parsed.intents:
        reasons.append("anaphoric reference needs prior-turn context")

    tier = "A" if p >= TIER_A_THRESHOLD else "B"
    if tier == "B":
        reasons.append(f"P(Tier A succeeds) = {p} < {TIER_A_THRESHOLD}")

    if not _MODEL.calibrated:
        reasons.append("UNCALIBRATED router — run aria/calibrate.py")

    return RoutingDecision(tier=tier, confidence=p, reasons=reasons,
                            features=feats, calibrated=_MODEL.calibrated)
