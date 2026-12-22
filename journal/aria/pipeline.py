"""
Ties the layers together: (simulated) ASR -> parse -> route -> Tier A
execute / Tier B stub / NO_PARSE -> feedback.

Mirrors Fig. 2 of the design paper, with the recognizer replaced by
asr_sim (see the warning at the top of that module) and the enterprise
record store replaced by a local CSV.
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

from . import feedback
from .asr_sim import simulate
from .executor import Context, ExecutionError, run_plan
from .handlers import HANDLERS
from .nlp_engine import parse
from .router import route


@dataclass
class PipelineResult:
    text: str
    tier: str
    confidence: float
    intents: List[str]
    entities: dict
    ordered_intents: List[str] = field(default_factory=list)
    log: List[dict] = field(default_factory=list)
    ok: bool = False
    message: str = ""
    latency_ms: float = 0.0
    reasons: List[str] = field(default_factory=list)
    acoustic: Optional[dict] = None
    condition: Optional[str] = None
    calibrated: bool = False


class Pipeline:
    def __init__(self, csv_path: str):
        self.df = pd.read_csv(csv_path)
        self.ctx = Context(df_full=self.df)

    def reset(self):
        self.ctx = Context(df_full=self.df)

    def handle(self, text: str, condition: Optional[str] = None,
               order: str = "dependency") -> PipelineResult:
        """condition: None for typed input (no acoustic signal), or one of
        'clean' / 'noisy' / 'very_noisy' to attach simulated recognizer
        confidence."""
        t0 = time.perf_counter()

        acoustic_obj = simulate(text, condition) if condition else None
        acoustic = acoustic_obj.as_features() if acoustic_obj else None

        parsed = parse(text)
        decision = route(parsed, acoustic)

        result = PipelineResult(
            text=text, tier=decision.tier, confidence=decision.confidence,
            intents=parsed.intents, entities=parsed.entities,
            reasons=decision.reasons, acoustic=acoustic, condition=condition,
            calibrated=decision.calibrated,
        )

        if decision.tier == "NO_PARSE":
            result.message = feedback.for_no_parse(decision.reasons)

        elif decision.tier == "B":
            from .tier_b import call_tier_b
            tb = call_tier_b(text)
            result.ok = tb.handled
            result.message = feedback.for_tier_b(tb.message)

        else:
            try:
                log = run_plan(self.ctx, parsed.intents, parsed.entities,
                                HANDLERS, order=order)
                result.log = log
                result.ordered_intents = [e["intent"] for e in log]
                result.ok = True
                result.message = feedback.for_success(result.ordered_intents, log)
            except ExecutionError as exc:
                result.ok = False
                result.message = feedback.for_failure(parsed.intents, str(exc))

        result.latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        self.ctx.history.append({"text": text, "tier": decision.tier, "ok": result.ok})
        return result
