"""
The ten-intent inventory and precedence relation from the design paper
(Table II: Intent Inventory and Precedence Constraints).

PRECEDENCE[x] lists the intents that must execute before x *if they are
also present in the same utterance*. This is the relation Algorithm 2
(dependency-ordered multi-intent execution) sorts against.
"""

from typing import Dict, List, Set

INTENT_TRIGGERS: Dict[str, List[str]] = {
    "load_data":        ["load", "import", "open", "read", "fetch"],
    "filter_employees":  ["filter", "narrow", "show", "find", "list", "select"],
    "summarize_data":    ["summarize", "summarise", "summary", "aggregate", "overview"],
    "compare_groups":    ["compare", "versus", "contrast"],
    "rank_employees":    ["rank", "sort", "order", "top", "bottom"],
    "compute_metric":    ["average", "mean", "total", "sum", "count", "compute", "calculate"],
    "generate_report":   ["generate", "create", "build", "prepare", "produce", "draft"],
    "export_data":       ["export", "download", "save"],
    "schedule_task":     ["schedule", "recur", "automate", "repeat"],
    "explain_result":    ["explain", "justify", "clarify", "why"],
}

PRECEDENCE: Dict[str, Set[str]] = {
    "load_data":        set(),
    "filter_employees":  {"load_data"},
    "summarize_data":    {"load_data", "filter_employees"},
    "compare_groups":    {"load_data", "filter_employees"},
    "rank_employees":    {"load_data", "filter_employees"},
    "compute_metric":    {"load_data", "filter_employees"},
    "generate_report":   {"load_data", "filter_employees", "summarize_data",
                           "compare_groups", "rank_employees", "compute_metric"},
    "export_data":       {"load_data", "filter_employees", "summarize_data",
                           "compare_groups", "rank_employees", "compute_metric",
                           "generate_report"},
    "schedule_task":     {"load_data", "filter_employees", "summarize_data",
                           "compare_groups", "rank_employees", "compute_metric",
                           "generate_report", "export_data"},
    # explain_result is deliberately absent from same-utterance precedence:
    # it needs a *prior turn's* result in context, not a dependency inside
    # the current utterance. Tier A cannot satisfy this alone (see router.py).
    "explain_result":    set(),
}

ALL_INTENTS = list(INTENT_TRIGGERS.keys())
