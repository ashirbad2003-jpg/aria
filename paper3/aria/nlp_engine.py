"""
Tier A — deterministic interpretation.

Lemma-based multi-intent matching (spaCy tokenizer + lemmatizer, no LLM)
plus rule-based slot extraction. This is the on-device path from the
design paper: no network call, no model inference beyond a small
pretrained tagger/lemmatizer, returns NO_PARSE rather than guessing when
nothing matches.

NOTE ON SCOPE: the design paper's routing features include acoustic
confidence from the speech recognizer (mean/min log-probability, token
entropy, no-speech probability). This prototype takes typed text as
input, standing in for an already-transcribed command, so only the
lexical half of the feature set is real; the acoustic half is stubbed
at a neutral placeholder in router.py. Wiring a real ASR (e.g. Whisper)
in front of this module is the natural next step and is called out in
the README rather than faked here.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import spacy

from .intents import INTENT_TRIGGERS

_NLP = spacy.load("en_core_web_sm")

DEPARTMENTS = {"finance", "hr", "operations", "ops", "sales", "it", "marketing"}
DEPT_NORMALIZE = {"ops": "Operations", "hr": "HR", "it": "IT"}
LOCATIONS = {"bengaluru", "bangalore", "noida", "pune", "hyderabad", "mumbai"}
LOC_NORMALIZE = {"bangalore": "Bengaluru"}

ALL_TRIGGER_LEMMAS = {w for ws in INTENT_TRIGGERS.values() for w in ws}


@dataclass
class ParsedCommand:
    text: str
    tokens: List[str]
    lemmas: List[str]
    intents: List[str]
    entities: Dict[str, object] = field(default_factory=dict)
    features: Dict[str, object] = field(default_factory=dict)


def parse(text: str) -> ParsedCommand:
    doc = _NLP(text)
    lemmas = [t.lemma_.lower() for t in doc if not t.is_punct and not t.is_space]
    tokens = [t.text for t in doc]

    # Intents are returned in the order their trigger word was SPOKEN, not
    # in declaration order. This matters: the execution layer's job is to
    # reorder spoken order into dependency order, so spoken order has to be
    # recorded faithfully or there is nothing to reorder.
    first_pos = {}
    for pos, tok in enumerate(doc):
        lem = tok.lemma_.lower()
        for intent, triggers in INTENT_TRIGGERS.items():
            if lem in triggers and intent not in first_pos:
                first_pos[intent] = pos
    intents: List[str] = sorted(first_pos, key=lambda i: first_pos[i])

    entities = _extract_entities(doc)
    features = _lexical_features(doc, intents)

    return ParsedCommand(text=text, tokens=tokens, lemmas=lemmas,
                          intents=intents, entities=entities, features=features)


def _extract_entities(doc) -> Dict[str, object]:
    ents: Dict[str, object] = {}
    text_lower = doc.text.lower()

    # Short acronym departments ("it", "hr") double as ordinary English
    # words — "export it" is a pronoun, not the IT department. These
    # require a contextual cue; longer names like "finance" do not.
    # This is the text-side version of the acoustic confusability the
    # routing policy is built to catch.
    AMBIGUOUS = {"it"}   # only "it" collides with an English pronoun
    for dep in DEPARTMENTS:
        if not re.search(rf"\b{dep}\b", text_lower):
            continue
        if dep in AMBIGUOUS:
            cued = re.search(
                rf"\b(?:in|from|of|the)\s+{dep}\b|\b{dep}\s+(?:department|team|dept)\b",
                text_lower)
            if not cued:
                continue
        ents["department"] = DEPT_NORMALIZE.get(dep, dep.capitalize())
        break

    m = re.search(r"(?:after|since)\s+(\d{4})", text_lower)
    if m:
        ents["join_after"] = int(m.group(1))
    m = re.search(r"before\s+(\d{4})", text_lower)
    if m:
        ents["join_before"] = int(m.group(1))

    m = re.search(r"(?:score|performance)[^\d]{0,20}(?:above|over|greater than)\s+([\d.]+)", text_lower)
    if m:
        ents["min_score"] = float(m.group(1))

    m = re.search(r"(?:top|bottom|first|last|lowest|highest)\s+(\d+)", text_lower)
    if m:
        ents["top_n"] = int(m.group(1))

    for loc in LOCATIONS:
        if re.search(rf"\b{loc}\b", text_lower):
            ents["location"] = LOC_NORMALIZE.get(loc, loc.capitalize())
            break

    m = re.search(r"salary\s*(?:above|over|greater than|more than)\s*([\d,]+)", text_lower)
    if m:
        ents["min_salary"] = int(m.group(1).replace(",", ""))

    for f, key in [("salary", "salary"), ("attendance", "attendance"),
                    ("leave", "leaves"), ("headcount", "headcount"),
                    ("performance", "performance"), ("count", "headcount")]:
        if f in text_lower:
            ents["metric_field"] = key
            break

    if re.search(r"\b(bottom|lowest|worst|least)\b", text_lower):
        ents["rank_ascending"] = True

    return ents


def _lexical_features(doc, intents: List[str]) -> Dict[str, object]:
    real_tokens = [t for t in doc if not t.is_punct and not t.is_space]
    n_tokens = len(real_tokens)
    n_conj = sum(1 for t in doc if t.pos_ == "CCONJ" or t.lemma_.lower() in ("then", "also"))
    trigger_hits = sum(1 for t in doc if t.lemma_.lower() in ALL_TRIGGER_LEMMAS)
    trigger_coverage = trigger_hits / max(n_tokens, 1)
    has_anaphora = any(t.lemma_.lower() in ("it", "that", "this", "they", "their", "them")
                        for t in doc)
    return {
        "n_tokens": n_tokens,
        "n_conjunctions": n_conj,
        "trigger_coverage": round(trigger_coverage, 3),
        "n_intents_detected": len(intents),
        "has_anaphora": has_anaphora,
    }
