"""
Tier B with a real model behind it (replaces the stub for Paper 3).

Until now an escalated command went nowhere and was scored as a failure,
which made the reported numbers pessimistic and left the value of
escalation unmeasured. That is the second substitution the design paper
set out: with a model answering, a false escalation costs a model call
but buys a correct result, so the threshold sweep becomes a real
cost-benefit curve instead of a pure error count.

The model runs locally. That is not a performance choice — it is the
privacy claim in Section I. An API call would send the employee table
off the machine and the paper could no longer argue that operational
data never leaves the device.

Tested against Ollama's OpenAI-compatible endpoint:
    ollama serve
    ollama pull qwen2.5:7b-instruct        # or llama3.1:8b-instruct
Any server exposing /v1/chat/completions works; point ARIA_TIERB_URL at it.

Schema constraint
-----------------
The output is validated against the same intent and parameter structure
Tier A produces, before anything executes. A model that returns an
unknown intent, a malformed parameter, or prose instead of JSON is
treated as a refusal rather than being run. This is what keeps the two
tiers comparable: both must produce a plan the executor will accept, or
produce nothing.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .intents import ALL_INTENTS

DEFAULT_URL = os.environ.get("ARIA_TIERB_URL", "http://localhost:11434/v1/chat/completions")
DEFAULT_MODEL = os.environ.get("ARIA_TIERB_MODEL", "qwen2.5:7b-instruct")
DEFAULT_TIMEOUT = float(os.environ.get("ARIA_TIERB_TIMEOUT", "30"))

VALID_INTENTS = sorted(ALL_INTENTS)

SYSTEM_PROMPT = """You convert a spoken enterprise command into a plan.

Return ONLY a JSON object, no prose, no code fence:
{"intents": [{"name": "<intent>", "params": {...}}]}

Valid intents: %s

Rules:
- List every intent the command asks for, in the order the user said them.
  Execution order is decided downstream; do not reorder.
- Use only parameters the command actually states. Never invent a
  department, a number or a date.
- If the command asks for something outside the intent list, return
  {"intents": []}.
""" % ", ".join(VALID_INTENTS)


@dataclass
class TierBResult:
    intents: List[Dict] = field(default_factory=list)
    raw: str = ""
    latency_s: float = 0.0
    ok: bool = False
    reason: str = ""

    @property
    def refused(self) -> bool:
        return self.ok and not self.intents


class LocalTierB:
    def __init__(self, url: str = DEFAULT_URL, model: str = DEFAULT_MODEL,
                 timeout: float = DEFAULT_TIMEOUT, temperature: float = 0.0):
        self.url, self.model = url, model
        self.timeout, self.temperature = timeout, temperature

    def available(self) -> bool:
        """True when the endpoint answers. Call before an experiment run."""
        try:
            import urllib.request
            base = self.url.split("/v1/")[0]
            with urllib.request.urlopen(base, timeout=3):
                return True
        except Exception:
            return False

    def plan(self, transcript: str) -> TierBResult:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": transcript},
            ],
        }
        started = time.time()
        try:
            import urllib.request
            req = urllib.request.Request(
                self.url, data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode())
            raw = body["choices"][0]["message"]["content"]
        except Exception as exc:
            return TierBResult(latency_s=time.time() - started, ok=False,
                               reason=f"endpoint error: {exc}")

        latency = time.time() - started
        intents, why = self._validate(raw)
        if intents is None:
            return TierBResult(raw=raw, latency_s=latency, ok=False, reason=why)
        return TierBResult(intents=intents, raw=raw, latency_s=latency,
                           ok=True, reason=why)

    # -- schema constraint ------------------------------------------------
    def _validate(self, raw: str):
        """Parse and check. Returns (intents, reason) or (None, why_rejected)."""
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-z]*\n?|```$", "", text, flags=re.M).strip()
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return None, "no JSON object in response"
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            return None, f"malformed JSON: {exc}"

        if not isinstance(obj, dict) or "intents" not in obj:
            return None, "missing 'intents' key"
        raw_intents = obj["intents"]
        if not isinstance(raw_intents, list):
            return None, "'intents' is not a list"

        cleaned = []
        for item in raw_intents:
            if not isinstance(item, dict) or "name" not in item:
                return None, "intent entry is not an object with a name"
            name = str(item["name"]).strip()
            if name not in VALID_INTENTS:
                return None, f"unknown intent '{name}'"
            params = item.get("params", {})
            if not isinstance(params, dict):
                return None, f"params for '{name}' is not an object"
            cleaned.append({"name": name, "params": params})

        return cleaned, "out of scope" if not cleaned else "ok"


# ======================================================================
# Paper 3: schema-constrained Tier B over a corpus's D1 schema
# ======================================================================
# Output is exactly one of
#   {"type": "PLAN", "intent": <intent>, "slots": {<slot>: <value>, ...}}
#   {"type": "REFUSE"}
#   {"type": "CLARIFY", "question": <text>}
# Decoding is constrained with Ollama structured outputs (`format` = JSON
# schema built from D1), temperature 0, seed 42. `_validate_plan` re-checks
# every answer against D1 before anything may execute, as `_validate` does
# for the HR format above.

OLLAMA_CHAT = os.environ.get("ARIA_OLLAMA_CHAT", "http://localhost:11434/api/chat")


def build_plan_schema(domain_dir, allow_clarify: bool = True, max_categorical: int = 25,
                      per_intent: bool = False) -> Dict:
    """JSON schema for Tier B answers from D1: allowed intents, slot names and,
    for categorical slots (<= max_categorical distinct train values), the
    values seen in train."""
    from pathlib import Path
    d = Path(domain_dir)
    sch = json.loads((d / "schema.json").read_text(encoding="utf-8"))
    lex = json.loads((d / "lexicon.json").read_text(encoding="utf-8"))
    intents = sorted(sch["intents"])
    slot_types = sorted({t for v in sch["intents"].values() for t in v["slot_types"]})
    # Categorical = a closed set in train: at most max_categorical distinct
    # values, each type seen >= 5x as often as it has distinct values, and
    # not numeric. Open-class slots (movie_name, email_address, ...) stay free text.
    occurrences = {t: sum(v["slot_types"].get(t, 0) for v in sch["intents"].values()) for t in slot_types}
    values: Dict[str, set] = {t: set() for t in slot_types}
    tv = (sch.get("timers") or {}).get("vocab") or {}   # Timers: units/ops come from its vocab
    if tv:
        for t in ("unit1", "unit2"):
            values[t] = set(tv["units"])
        values["op"] = set(tv["ops"])
        values["am_or_pm"] = {"AM", "PM"}
    else:
        for val, g in lex.get("gazetteer", {}).items():
            for t in g["types"]:
                if t in values and not re.fullmatch(r"[\d.: ]+", val):
                    values[t].add(val)
    slot_props = {}
    categorical = {}
    for t in slot_types:
        n = len(values[t])
        if 0 < n <= max_categorical and (tv or occurrences[t] >= 5 * n):
            slot_props[t] = {"type": "string", "enum": sorted(values[t])}
            categorical[t] = sorted(values[t])
        else:
            slot_props[t] = {"type": "string"}
    kinds = ["PLAN", "REFUSE"] + (["CLARIFY"] if allow_clarify else [])
    if per_intent:
        # v3: one branch per intent, each allowing only that intent's D1 slots, so the
        # decoder cannot emit a slot the intent does not take.
        branches = []
        for i in intents:
            allowed = sorted(sch["intents"][i]["slot_types"])
            branches.append({"type": "object",
                             "properties": {"type": {"type": "string", "enum": ["PLAN"]},
                                            "intent": {"type": "string", "enum": [i]},
                                            "slots": {"type": "object",
                                                      "properties": {t: slot_props[t] for t in allowed},
                                                      "additionalProperties": False}},
                             "required": ["type", "intent", "slots"], "additionalProperties": False})
        branches.append({"type": "object", "properties": {"type": {"type": "string", "enum": ["REFUSE"]}},
                         "required": ["type"], "additionalProperties": False})
        if allow_clarify:
            branches.append({"type": "object",
                             "properties": {"type": {"type": "string", "enum": ["CLARIFY"]},
                                            "question": {"type": "string"}},
                             "required": ["type", "question"], "additionalProperties": False})
        js = {"anyOf": branches}
        return {"json_schema": js, "intents": intents,
                "slots_by_intent": {i: sorted(v["slot_types"]) for i, v in sch["intents"].items()},
                "categorical": categorical, "allow_clarify": allow_clarify,
                "defaults": (sch.get("timers") or {}).get("defaults", {}),
                "lexicon_version": sch.get("lexicon_version"), "per_intent": True}
    js = {"type": "object",
          "properties": {"type": {"type": "string", "enum": kinds},
                         "intent": {"type": "string", "enum": intents},
                         "slots": {"type": "object", "properties": slot_props,
                                   "additionalProperties": False},
                         "question": {"type": "string"}},
          "required": ["type"]}
    return {"json_schema": js, "intents": intents,
            "slots_by_intent": {i: sorted(v["slot_types"]) for i, v in sch["intents"].items()},
            "categorical": categorical, "allow_clarify": allow_clarify,
            "defaults": (sch.get("timers") or {}).get("defaults", {}),
            "lexicon_version": sch.get("lexicon_version")}


def build_prompt(plan_schema: Dict, examples: Dict[str, str], version: str = "v1",
                 worked: Optional[List[Dict]] = None, required: Optional[Dict[str, List[str]]] = None) -> str:
    """System prompt for Tier B. Versions (Phase 7, tuned on SLURP dev only):
      v1  first version (over-refused in-scope commands in the latency test)
      v2  explicit decision rules (PLAN whenever the user's intent is clear;
          REFUSE only when clearly outside all intents; CLARIFY only for an
          unusable transcript or a missing required slot) + worked examples
          from TRAIN.
      v3  v2 + tighter slot instructions (see build_prompt_v3)."""
    if version == "v1":
        return _prompt_v1(plan_schema, examples)
    return _prompt_v2(plan_schema, examples, worked or [], required or {}, v3=(version == "v3"))


def _prompt_v2(ps: Dict, examples: Dict[str, str], worked: List[Dict], required: Dict[str, List[str]],
               v3: bool = False) -> str:
    lines = [
        "You map one spoken command to a plan for a voice assistant. The command is an automatic",
        "speech-recognition transcript: it may contain mis-heard words, so read it for what the",
        "speaker most likely meant.",
        "",
        "Reply with ONE JSON object and nothing else:",
        'PLAN     {"type":"PLAN","intent":"<intent>","slots":{"<slot>":"<value>"}}',
        'REFUSE   {"type":"REFUSE"}']
    if ps["allow_clarify"]:
        lines.append('CLARIFY  {"type":"CLARIFY","question":"<short question>"}')
    lines += [
        "",
        "How to decide:",
        "1. Nearly every command fits one of the intents below. If you can tell what the user wants,",
        "   answer PLAN with the best-fitting intent, even when the wording is informal, indirect,",
        "   or contains recognition errors.",
        "2. REFUSE only when the request is clearly outside all of the intents below."]
    if ps["allow_clarify"]:
        lines.append("3. CLARIFY only when the transcript is unusable (too garbled to tell what is wanted) "
                     "or a required slot (marked *) is missing.")
    lines.append(f"{4 if ps['allow_clarify'] else 3}. Slots: use only slots listed for the chosen intent and only "
                 "values that are actually in the command. Copy the words as spoken. Leave out slots "
                 "that are not mentioned; an empty {} is fine.")
    if v3:
        n0 = 5 if ps["allow_clarify"] else 4
        lines += [
            f"{n0}. Add a slot ONLY if its value is literally in the command. Never guess or add a value "
            "that was not said (no default dates, times or settings). Most commands have zero, one or "
            "two slots.",
            f"{n0 + 1}. Copy the value exactly as it appears in the command, in the same words and spelling "
            "(\"new york city\", not \"New York\"; \"rock\", not \"rock music\"). A value is the "
            "shortest span that names the thing, without words like \"the\", \"for\", \"at\", \"on\" "
            "around it."]
    if ps.get("defaults"):
        d = "; ".join(f"{i}: " + ", ".join(f"{k}={v}" for k, v in dv.items())
                      for i, dv in ps["defaults"].items() if dv)
        if d:
            lines.append(f"Defaults when a value is not spoken: {d}.")
    lines += ["", "Intents (allowed slots; * = required) and an example command:"]
    for i in ps["intents"]:
        req = set(required.get(i, []))
        slots = ", ".join(s + ("*" if s in req else "") for s in ps["slots_by_intent"].get(i, [])) or "none"
        lines.append(f"- {i} ({slots}) e.g. \"{examples.get(i, '')}\"")
    if ps["categorical"]:
        lines += ["", "Slots with a fixed set of values:"]
        for t, vs in ps["categorical"].items():
            lines.append(f"- {t}: {', '.join(vs)}")
    if worked:
        lines += ["", "Worked examples:"]
        for w in worked:
            lines.append(f"Command: \"{w['text']}\"")
            lines.append(f"Answer: {json.dumps(w['answer'], ensure_ascii=False)}")
    return "\n".join(lines)


def _prompt_v1(plan_schema: Dict, examples: Dict[str, str]) -> str:
    """The first prompt, kept unchanged for the record."""
    lines = ["You turn one spoken command (an automatic transcript, which may contain "
             "recognition errors) into a plan for an assistant.",
             "Answer with a single JSON object and nothing else.",
             "",
             'PLAN:    {"type":"PLAN","intent":<one intent below>,"slots":{<slot>:<value>}}',
             "         Use only slots listed for that intent, and only values the command states.",
             "         Copy slot values as spoken (words from the transcript).",
             'REFUSE:  {"type":"REFUSE"}  when the command is outside every intent below.']
    if plan_schema["allow_clarify"]:
        lines.append('CLARIFY: {"type":"CLARIFY","question":<short question>}  when the '
                     "command is too garbled or ambiguous to pick one intent and its slots safely.")
    if plan_schema.get("defaults"):
        d = "; ".join(f"{i}: " + ", ".join(f"{k}={v}" for k, v in dv.items())
                      for i, dv in plan_schema["defaults"].items() if dv)
        if d:
            lines.append(f"Defaults when a value is not spoken: {d}.")
    lines += ["", "Intents (slots it may carry) - example:"]
    for i in plan_schema["intents"]:
        slots = ", ".join(plan_schema["slots_by_intent"].get(i, [])) or "none"
        ex = examples.get(i, "")
        lines.append(f"- {i} ({slots}) - \"{ex}\"")
    if plan_schema["categorical"]:
        lines += ["", "Slots with a fixed set of values:"]
        for t, vs in plan_schema["categorical"].items():
            lines.append(f"- {t}: {', '.join(vs)}")
    return "\n".join(lines)


def _validate_plan(obj, plan_schema: Dict):
    """Second check after constrained decoding. Returns (answer, reason) or
    (None, why_rejected). A PLAN must name a known intent and only slots D1
    allows for that intent."""
    if not isinstance(obj, dict) or obj.get("type") not in ("PLAN", "REFUSE", "CLARIFY"):
        return None, "no valid 'type'"
    t = obj["type"]
    if t == "CLARIFY" and not plan_schema["allow_clarify"]:
        return None, "CLARIFY not allowed in this condition"
    if t != "PLAN":
        return {"type": t, "question": obj.get("question")}, "ok"
    intent = obj.get("intent")
    if intent not in plan_schema["intents"]:
        return None, f"unknown intent '{intent}'"
    slots = obj.get("slots") or {}
    if not isinstance(slots, dict):
        return None, "slots is not an object"
    allowed = set(plan_schema["slots_by_intent"].get(intent, []))
    bad = [k for k in slots if k not in allowed]
    if bad:
        return None, f"slot(s) {bad} not allowed for {intent}"
    clean = {k: v for k, v in slots.items() if v not in (None, "")}
    return {"type": "PLAN", "intent": intent, "slots": clean}, "ok"


def _extract_json(raw: str):
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?|```$", "", text, flags=re.M).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


class SchemaTierB:
    """Tier B for one corpus: Ollama chat with structured output."""

    def __init__(self, plan_schema: Dict, system_prompt: str, model: str = "qwen2.5:3b-instruct",
                 constrained: bool = True, url: str = OLLAMA_CHAT, timeout: float = 120.0,
                 seed: int = 42):
        self.ps, self.system = plan_schema, system_prompt
        self.model, self.constrained, self.url = model, constrained, url
        self.timeout, self.seed = timeout, seed

    def plan(self, transcript: str) -> Dict:
        payload = {"model": self.model, "stream": False, "keep_alive": "60m",
                   "options": {"temperature": 0, "seed": self.seed},
                   "messages": [{"role": "system", "content": self.system},
                                {"role": "user", "content": transcript}]}
        if self.constrained:
            payload["format"] = self.ps["json_schema"]
        started = time.time()
        try:
            import urllib.request
            req = urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode())
            raw = body["message"]["content"]
        except Exception as exc:
            return {"type": "ERROR", "reason": f"endpoint error: {exc}", "raw": "",
                    "latency_s": round(time.time() - started, 3)}
        latency = time.time() - started
        obj = _extract_json(raw)
        ans, why = _validate_plan(obj, self.ps) if obj is not None else (None, "no JSON in response")
        out = ans if ans is not None else {"type": "INVALID"}
        out.update({"reason": why, "raw": raw, "latency_s": round(latency, 3),
                    "eval_count": body.get("eval_count"),
                    "prompt_eval_count": body.get("prompt_eval_count"),
                    "total_duration_s": round(body.get("total_duration", 0) / 1e9, 3)})
        return out


def smoke_test() -> None:
    tb = LocalTierB()
    if not tb.available():
        print(f"No endpoint at {tb.url}.")
        print("Start one with:  ollama serve   (then: ollama pull %s)" % tb.model)
        return
    for cmd in ["filter employees in finance who joined after 2020 and rank top 2",
                "compute average performance",
                "book me a flight to Goa"]:
        r = tb.plan(cmd)
        print(f"\n{cmd!r}")
        print(f"  ok={r.ok}  refused={r.refused}  {r.latency_s:.2f}s  {r.reason}")
        for i in r.intents:
            print(f"    {i['name']}  {i['params']}")


if __name__ == "__main__":
    smoke_test()
