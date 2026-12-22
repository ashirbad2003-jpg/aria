"""
Dependency-ordered multi-intent execution (Algorithm 2).

Builds a DAG over the intents actually present in one utterance,
restricted to PRECEDENCE edges between pairs that are both present,
topologically sorts it, and executes handlers in that order against a
shared Context. A cycle (which the fixed precedence table cannot
actually produce, but a future edit to it could) is reported rather
than silently broken. A failing step aborts the remaining plan.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from .intents import PRECEDENCE


class ExecutionError(Exception):
    pass


@dataclass
class Context:
    df_full: pd.DataFrame
    df_working: Optional[pd.DataFrame] = None
    last_summary: Optional[dict] = None
    last_rank: Optional[pd.DataFrame] = None
    last_metric: Optional[dict] = None
    last_report: Optional[str] = None
    last_export_path: Optional[str] = None
    history: List[dict] = field(default_factory=list)


def order_intents(intents: List[str], precedence: Optional[Dict[str, set]] = None) -> List[str]:
    """precedence: per-command dependencies (Paper 3, STOP nested parses:
    an inner intent must run before the intent whose slot contains it);
    defaults to the HR table PRECEDENCE."""
    precedence = PRECEDENCE if precedence is None else precedence
    present = set(intents)
    graph = {i: [d for d in precedence.get(i, set()) if d in present] for i in intents}

    ordered: List[str] = []
    visited, in_stack = set(), set()

    def visit(node: str):
        if node in visited:
            return
        if node in in_stack:
            raise ExecutionError(f"dependency cycle detected at intent '{node}'")
        in_stack.add(node)
        for dep in graph[node]:
            visit(dep)
        in_stack.discard(node)
        visited.add(node)
        ordered.append(node)

    for i in intents:
        visit(i)
    return ordered


def run_plan(ctx: Context, intents: List[str], entities: Dict, handlers: Dict,
              order: str = "dependency", precedence: Optional[Dict[str, set]] = None) -> List[dict]:
    """Executes intents and returns a per-step log; aborts (raises
    ExecutionError) on the first handler failure, per the design's
    'step failure -> abort, report failing step' rule.

    order="dependency" (default) topologically sorts against the
    precedence relation. order="spoken" runs them in the order the words
    were said, which is what a system without an execution layer does —
    kept so the two can be compared directly (see demos/demo3).
    """
    ordered = list(intents) if order == "spoken" else order_intents(intents, precedence)
    log = []
    for intent in ordered:
        handler = handlers.get(intent)
        if handler is None:
            raise ExecutionError(f"no handler registered for intent '{intent}'")
        try:
            result = handler(ctx, entities)
            log.append({"intent": intent, "status": "ok", "detail": result})
        except Exception as exc:
            log.append({"intent": intent, "status": "failed", "detail": str(exc)})
            raise ExecutionError(f"step '{intent}' failed: {exc}") from exc
    return log
