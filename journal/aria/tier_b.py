"""
Tier B — generative interpretation (escalation path).

This is a pluggable stub, not a working LLM integration: this prototype
runs offline with no API key configured, and the point of Tier A/Tier B
separation is precisely that most commands should never reach here. To
wire in a real model, replace `call_tier_b` with a call to whatever
schema-constrained LLM endpoint you have credentials for (OpenAI,
Anthropic, a local model) and keep the same return shape so pipeline.py
doesn't need to change.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class TierBResult:
    handled: bool
    message: str


def call_tier_b(text: str) -> TierBResult:
    return TierBResult(
        handled=False,
        message=("Tier B would handle this (compound phrasing or low routing "
                  "confidence) but no LLM endpoint is configured in this "
                  "prototype — see aria/tier_b.py to wire one in."),
    )
