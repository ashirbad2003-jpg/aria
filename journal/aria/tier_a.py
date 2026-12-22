"""
Per-corpus Tier A (Paper 3, layer L2 + L4): deterministic parse from text.

Everything here is induced from a corpus's TRAIN split only and stored as
the corpus's D1 files (domains/<corpus>/lexicon.json, schema.json):

  * trigger lexicon: for each gold intent, the top-k lemmas by log-odds ratio
    (informative Dirichlet prior, Monroe et al. 2008) against all other
    intents, min count 5, mined from non-argument tokens of gold text;
  * gazetteer: slot values seen in train, per slot type, kept when the
    string is annotated as a slot at least `slotness` of the times it occurs;
  * patterns from the number/time normaliser (clock times, month+day dates);
  * required slots: present in >= 90% of an intent's train examples.

Parse (text -> Parse): normalise; lemmatise (spaCy, tokenisation preserved);
intent = argmax of summed trigger weights (NO_PARSE if no trigger matched);
slots = longest non-overlapping gazetteer/pattern matches whose type the
predicted intent allows; token roles TRIG / ARG / FUNC; missing = required
slots of the predicted intent that were not filled (u = 1 if any).

Optional out-of-domain check (journal J5, off by default): TierA.load(dir,
ood_check=True) also returns NO_PARSE when no slot was filled and every
matched trigger is a function word (spaCy's English stop list, chosen on dev
in scripts/j5_ood.py).
"""
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .normalise import normalise, normalise_value

TRIG, ARG, FUNC = "TRIG", "ARG", "FUNC"
ANAPHORA = {"it", "that", "this", "they", "their", "them"}   # Paper 2 list
MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"}
MAX_SPAN = 8

_NLP = None


def nlp():
    global _NLP
    if _NLP is None:
        import spacy
        _NLP = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    return _NLP


def analyse(tokens: List[str]):
    """Lemmas and POS for an already-tokenised (normalised) utterance, keeping
    the token boundaries exactly. Cached: the same text is analysed once."""
    if not tokens:            # empty transcript: nothing to analyse
        return [], []
    lem, pos = _analyse(tuple(tokens))
    return list(lem), list(pos)


@lru_cache(maxsize=200000)
def _analyse(tokens):
    from spacy.tokens import Doc
    n = nlp()
    doc = Doc(n.vocab, words=list(tokens) or [""])
    for _, proc in n.pipeline:
        doc = proc(doc)
    if not tokens:
        return [], []
    return [t.lemma_.lower() for t in doc], [t.pos_ for t in doc]


def value_key(v) -> str:
    """Comparison key for a slot value: normalised, then spaces and ':' dropped
    so '7:30' and '7 30' compare equal."""
    return re.sub(r"[\s:]", "", normalise_value(v))


def slot_multiset(pairs) -> Counter:
    return Counter((t, value_key(v)) for t, v in pairs)


def find_span(tokens: List[str], value_tokens: List[str], used: set) -> Optional[Tuple[int, int]]:
    """First occurrence of value_tokens in tokens not overlapping `used` positions."""
    L = len(value_tokens)
    if L == 0:
        return None
    for i in range(len(tokens) - L + 1):
        if tokens[i:i + L] == value_tokens and not any(j in used for j in range(i, i + L)):
            return i, i + L
    return None


@dataclass
class Parse:
    text: str
    norm: str
    tokens: List[str]
    lemmas: List[str]
    pos: List[str]
    roles: List[str]
    intents: List[Dict] = field(default_factory=list)  # [{name, trig_i, arg_span, slots}]
    no_parse: bool = True
    missing: List[str] = field(default_factory=list)
    scores: Dict[str, float] = field(default_factory=dict)

    @property
    def intent(self) -> Optional[str]:
        return self.intents[0]["name"] if self.intents else None

    @property
    def slots(self) -> List[List[str]]:
        return self.intents[0]["slots"] if self.intents else []

    def lexical_features(self) -> Dict[str, float]:
        """The five lexical routing features (brief L2): cov, n_conj, anaph, len, u."""
        n = len(self.tokens)
        n_trig = sum(r == TRIG for r in self.roles)
        n_conj = sum(1 for t, p in zip(self.tokens, self.pos) if p == "CCONJ" or t in ("then", "also"))
        return {
            "cov": round(n_trig / n, 4) if n else 0.0,
            "n_conj": float(n_conj),
            "anaph": 1.0 if any(t in ANAPHORA for t in self.tokens) else 0.0,
            "len": min(n / 20.0, 1.5),
            "u": 1.0 if self.missing else 0.0,
        }


# ----------------------------------------------------------------------
# Induction from train (D1)
# ----------------------------------------------------------------------
def prepare(rows: List[Dict]) -> List[Dict]:
    """rows: {gold_text, gold_intent, gold_entities}. Adds tokens, lemmas and the
    token positions covered by gold slot values (ARG) in the normalised text."""
    out, not_found = [], 0
    for r in rows:
        norm = normalise(r["gold_text"])
        toks = norm.split()
        used, spans = set(), []
        for t, v in r["gold_entities"]:
            vt = normalise(str(v)).split()
            sp = find_span(toks, vt, used)
            if sp is None:
                not_found += 1
                continue
            used.update(range(*sp))
            spans.append((t, sp, tuple(vt)))
        lem, _ = analyse(toks)
        out.append({**r, "tokens": toks, "lemmas": lem, "arg_pos": used, "spans": spans})
    return out, not_found


def mine_triggers(prep: List[Dict], k: int, min_count: int = 5, alpha0: float = 1000.0,
                  stat: str = "z"):
    """Top-k lemmas per intent by log-odds ratio with an informative Dirichlet
    prior (Monroe et al. 2008). stat="delta" ranks and weights by the log-odds
    ratio itself; stat="z" by its z-score (which grows with frequency). Counts
    are per sentence (a lemma counts once per sentence)."""
    per_intent = defaultdict(Counter)
    total = Counter()
    for r in prep:
        lem = {l for j, l in enumerate(r["lemmas"]) if j not in r["arg_pos"] and l.strip()}
        per_intent[r["gold_intent"]].update(lem)
        total.update(lem)
    n_all = sum(total.values())
    prior = {w: alpha0 * c / n_all for w, c in total.items()}
    lex = {}
    for intent, cnt in per_intent.items():
        n_i = sum(cnt.values())
        n_o = n_all - n_i
        scored = []
        for w, y_i in cnt.items():
            if y_i < min_count:
                continue
            a = prior[w]
            y_o = total[w] - y_i
            d = (math.log((y_i + a) / (n_i + alpha0 - y_i - a))
                 - math.log((y_o + a) / (n_o + alpha0 - y_o - a)))
            z = d / math.sqrt(1.0 / (y_i + a) + 1.0 / (y_o + a))
            if z > 0:
                scored.append((w, round(z if stat == "z" else d, 4), y_i))
        # ties broken by the lemma, so the top-k cut does not depend on set/hash
        # order (Python randomises str hashing per process)
        scored.sort(key=lambda x: (-x[1], x[0]))
        lex[intent] = scored[:k]
    return lex


def build_gazetteer(prep: List[Dict], slotness: float = 0.5):
    type_counts = defaultdict(Counter)       # value tokens -> slot type -> count
    for r in prep:
        for t, _, vt in r["spans"]:
            type_counts[vt][t] += 1
    occ = Counter()                           # how often each value string occurs at all
    maxlen = max((len(v) for v in type_counts), default=1)
    for r in prep:
        toks = r["tokens"]
        for i in range(len(toks)):
            for L in range(1, min(maxlen, len(toks) - i) + 1):
                vt = tuple(toks[i:i + L])
                if vt in type_counts:
                    occ[vt] += 1
    gaz = {}
    for vt, tc in type_counts.items():
        s = sum(tc.values()) / max(occ[vt], 1)
        if s >= slotness:
            gaz[" ".join(vt)] = {"types": dict(tc), "slotness": round(s, 3)}
    return gaz


def build_schema(prep: List[Dict], required_frac: float = 0.9):
    n_int = Counter(r["gold_intent"] for r in prep)
    types = defaultdict(Counter)
    present = defaultdict(Counter)
    for r in prep:
        ts = [t for t, _ in r["gold_entities"]]
        types[r["gold_intent"]].update(ts)
        present[r["gold_intent"]].update(set(ts))
    schema = {}
    for i, n in n_int.items():
        schema[i] = {
            "n_train": n,
            "slot_types": dict(types[i]),
            "required": sorted(t for t, c in present[i].items() if c / n >= required_frac),
        }
    return schema


# ----------------------------------------------------------------------
# Parser
# ----------------------------------------------------------------------
class TierA:
    def __init__(self, lexicon: Dict, gazetteer: Dict, schema: Dict,
                 filler: str = "gazetteer", timers: Optional[Dict] = None,
                 ood_check: bool = False):
        self.lexicon = lexicon          # intent -> [[lemma, z, count], ...]
        self.gaz = gazetteer            # "value tokens" -> {types, slotness}
        self.schema = schema            # intent -> {n_train, slot_types, required}
        self.filler = filler            # "gazetteer" (SLURP) or "timers"
        self.timers = timers or {}      # {"vocab": ..., "defaults": ...}
        self.ood_check = ood_check      # J5: NO_PARSE if only function words matched
        self.weights = defaultdict(dict)  # lemma -> {intent: z}
        for intent, trig in lexicon.items():
            for w, z, _ in trig:
                self.weights[w][intent] = z
        self.prior = {i: s["n_train"] for i, s in schema.items()}
        self.maxlen = max((len(v.split()) for v in gazetteer), default=1)

    @classmethod
    def load(cls, domain_dir, ood_check: bool = False):
        d = Path(domain_dir)
        lex = json.loads((d / "lexicon.json").read_text(encoding="utf-8"))
        sch = json.loads((d / "schema.json").read_text(encoding="utf-8"))
        return cls(lex["triggers"], lex["gazetteer"], sch["intents"],
                   filler=sch.get("filler", "gazetteer"), timers=sch.get("timers"),
                   ood_check=ood_check)

    def _pattern_candidates(self, toks):
        """Values the gazetteer may not hold, from the normaliser's canonical forms."""
        c = []
        for i, t in enumerate(toks):
            if re.fullmatch(r"\d{1,2}:\d{2}", t):
                c.append((i, i + 1, "time"))
            if t in MONTHS:
                if i + 1 < len(toks) and toks[i + 1].isdigit() and int(toks[i + 1]) <= 31:
                    c.append((i, i + 2, "date"))
                if i >= 2 and toks[i - 1] == "of" and toks[i - 2].isdigit() and int(toks[i - 2]) <= 31:
                    c.append((i - 2, i + 1, "date"))
        return c

    def parse(self, text: str) -> Parse:
        p = self._parse(text)
        if self.ood_check and not p.no_parse and self._only_function_words(p):
            return Parse(text=p.text, norm=p.norm, tokens=p.tokens, lemmas=p.lemmas, pos=p.pos,
                         roles=[FUNC] * len(p.tokens), scores=p.scores)
        return p

    def _only_function_words(self, p: Parse) -> bool:
        """J5: no slot filled, and every token that is a trigger of some intent is a stop word."""
        from spacy.lang.en.stop_words import STOP_WORDS
        return not p.slots and all(t in STOP_WORDS or l in STOP_WORDS
                                   for t, l in zip(p.tokens, p.lemmas) if self.weights.get(l))

    def _parse(self, text: str) -> Parse:
        norm = normalise(text)
        toks = norm.split()
        lem, pos = analyse(toks)
        scores = Counter()
        for l in lem:
            for intent, z in self.weights.get(l, {}).items():
                scores[intent] += z
        p = Parse(text=text, norm=norm, tokens=toks, lemmas=lem, pos=pos,
                  roles=[FUNC] * len(toks), scores=dict(scores))
        if not scores:
            return p
        intent = max(scores, key=lambda i: (scores[i], self.prior.get(i, 0)))
        if self.filler == "timers":
            return self._finish_timers(p, intent, text, toks, lem)
        allowed = self.schema.get(intent, {}).get("slot_types", {})

        # candidate slot spans: gazetteer values + normaliser patterns
        cands = []
        for i in range(len(toks)):
            for L in range(1, min(self.maxlen, len(toks) - i) + 1):
                g = self.gaz.get(" ".join(toks[i:i + L]))
                if g:
                    ok = {t: c for t, c in g["types"].items() if t in allowed}
                    if ok:
                        cands.append((i, i + L, max(ok, key=lambda t: (ok[t], allowed[t]))))
        cands += [(a, b, t) for a, b, t in self._pattern_candidates(toks) if t in allowed]
        cands.sort(key=lambda c: (-(c[1] - c[0]), c[0]))   # longest match wins
        used, slots, spans = set(), [], []
        for a, b, t in cands:
            if any(j in used for j in range(a, b)):
                continue
            used.update(range(a, b))
            spans.append((a, b, t))
        spans.sort()
        for a, b, t in spans:
            slots.append([t, " ".join(toks[a:b])])
            for j in range(a, b):
                p.roles[j] = ARG
        trig = self.lexicon.get(intent, [])
        trig_set = {w for w, _, _ in trig}
        for j, l in enumerate(lem):
            if p.roles[j] != ARG and l in trig_set:
                p.roles[j] = TRIG
        trig_pos = [j for j, r in enumerate(p.roles) if r == TRIG]
        filled = {t for t, _ in slots}
        p.missing = [t for t in self.schema.get(intent, {}).get("required", []) if t not in filled]
        p.intents = [{"name": intent,
                      "trig_i": trig_pos[0] if trig_pos else None,
                      "arg_span": [[a, b] for a, b, _ in spans],
                      "slots": slots}]
        p.no_parse = False
        return p

    def _finish_timers(self, p, intent, text, toks, lem):
        slots, spans, found = fill_timers(intent, text, toks, lem,
                                          self.timers["vocab"], self.timers["defaults"])
        for a, b in spans:
            for j in range(a, b):
                p.roles[j] = ARG
        trig_set = {w for w, _, _ in self.lexicon.get(intent, [])}
        for j, l in enumerate(lem):
            if p.roles[j] != ARG and l in trig_set:
                p.roles[j] = TRIG
        trig_pos = [j for j, r in enumerate(p.roles) if r == TRIG]
        dflt = self.timers["defaults"].get(intent, {})
        # A slot filled only by its default is missing if nothing at all was
        # found in the text ("set a timer" with no duration).
        p.missing = [t for t in self.schema.get(intent, {}).get("required", [])
                     if t not in found and (t not in dflt or not found)]
        p.intents = [{"name": intent, "trig_i": trig_pos[0] if trig_pos else None,
                      "arg_span": [[a, b] for a, b in sorted(spans)], "slots": slots}]
        p.no_parse = False
        return p


# ----------------------------------------------------------------------
# Timers and Such: numeric slot grammar (corpus-specific slot filler)
# ----------------------------------------------------------------------
# Its slots are structured numbers (hours/minutes/seconds; 12 h alarm_hour +
# alarm_minute + am_or_pm; number1 op number2; amount unit1 unit2), so a
# value gazetteer alone cannot assign them: the slot type of "5" depends on
# the unit word after it. Intents still come from the induced lexicon; the
# unit and operator vocabularies and the defaults come from train.
_NUM = re.compile(r"^\d+(?:\.\d+)?$")
_CLOCK = re.compile(r"^(\d{1,2}):(\d{2})$")
TIME_UNITS = {"hour": "hours", "hr": "hours", "minute": "minutes", "min": "minutes",
              "second": "seconds", "sec": "seconds"}


def _num(s: str):
    v = float(s)
    return int(v) if v.is_integer() else v


def timers_defaults(prep: List[Dict], min_share: float = 0.9, min_n: int = 5) -> Dict[str, Dict]:
    """Per intent: the value a slot takes when it is NOT spoken, if train is
    consistent about it (the mode covers >= min_share of the >= min_n unspoken
    cases). E.g. SetTimer: "46 seconds" has hours 0 and minutes 0. "Spoken"
    means the value's digit string is a token of the normalised text."""
    unspoken = defaultdict(lambda: defaultdict(Counter))
    for r in prep:
        for t, v in r["gold_entities"]:
            if find_span(r["tokens"], normalise_value(v).split(), set()) is None:
                unspoken[r["gold_intent"]][t][normalise_value(v)] += 1
    out = {}
    for i, per in unspoken.items():
        out[i] = {}
        for t, c in per.items():
            v, k = c.most_common(1)[0]
            n = sum(c.values())
            if n >= min_n and k / n >= min_share:
                out[i][t] = v
    return out


def timers_vocab(prep: List[Dict]) -> Dict[str, List[str]]:
    """Unit names and operators seen in train (normalised, as lemma strings)."""
    units, ops = set(), set()
    for r in prep:
        for t, v in r["gold_entities"]:
            if t in ("unit1", "unit2"):
                units.add(normalise(str(v)))
            elif t == "op":
                ops.add(normalise(str(v)))
    return {"units": sorted(units), "ops": sorted(ops)}


def fill_timers(intent: str, raw: str, toks: List[str], lem: List[str],
                vocab: Dict, defaults: Dict) -> Tuple[List[List], List[Tuple[int, int]], List[str]]:
    """Returns (slots incl. defaults, arg spans, slot types found in the text)."""
    slots, spans = {}, []
    nums = [i for i, t in enumerate(toks) if _NUM.match(t)]
    lower = raw.lower()
    ampm = ("PM" if re.search(r"\bp\.?\s?m\b|\dpm\b", lower) else
            "AM" if re.search(r"\ba\.?\s?m\b|\dam\b", lower) else None)

    def match_seq(start, vocab_list, words):
        """Longest vocabulary entry (lemma sequence) starting at `start`."""
        best = None
        for entry in vocab_list:
            e = entry.split()
            if words[start:start + len(e)] == e and (best is None or len(e) > len(best)):
                best = e
        return best

    if intent == "SetTimer":
        for i, t in enumerate(toks):
            nxt = lem[i + 1] if i + 1 < len(toks) else None
            if _NUM.match(t) and nxt in TIME_UNITS:
                slots.setdefault(TIME_UNITS[nxt], _num(t))
                spans.append((i, i + 2))
            elif t in ("a", "an") and nxt in TIME_UNITS and TIME_UNITS[nxt] not in slots:
                slots[TIME_UNITS[nxt]] = 1
                spans.append((i, i + 2))
    elif intent == "SetAlarm":
        for i, t in enumerate(toks):
            m = _CLOCK.match(t)
            if m:
                h, mi = int(m.group(1)), int(m.group(2))
                if ampm == "PM" or h > 12:
                    ampm = "PM"
                    h = h - 12 if h > 12 else h
                elif h == 0:
                    ampm, h = "AM", 12
                slots.update(alarm_hour=h, alarm_minute=mi)
                spans.append((i, i + 1))
                break
            if _NUM.match(t) and float(t).is_integer() and 1 <= int(float(t)) <= 12:
                slots["alarm_hour"] = int(float(t))
                j = i + 1
                if j < len(toks) and toks[j].isdigit() and int(toks[j]) <= 59:
                    slots["alarm_minute"] = int(toks[j])
                    j += 1
                spans.append((i, j))
                break
        if ampm:
            slots["am_or_pm"] = ampm
    elif intent == "SimpleMath":
        found = []
        for i in nums:
            neg = i > 0 and toks[i - 1] == "minus" and (not found or found[-1][1] != i - 1) and (
                i == 1 or not _NUM.match(toks[i - 2]))
            found.append((i, i, -_num(toks[i]) if neg else _num(toks[i])))
        if len(found) >= 2:
            (a, _, x), (b, _, y) = found[0], found[1]
            slots.update(number1=x, number2=y)
            spans += [(a, a + 1), (b, b + 1)]
            for j in range(a + 1, b):
                e = match_seq(j, vocab["ops"], toks)
                if e:
                    slots["op"] = " ".join(e)
                    spans.append((j, j + len(e)))
                    break
    elif intent == "UnitConversion":
        amount_i = None
        if nums:
            amount_i = i = nums[0]
            v = _num(toks[i])
            if i > 0 and toks[i - 1] == "minus":
                v = -v
                spans.append((i - 1, i))
            slots["amount"] = v
            spans.append((i, i + 1))
        units_found = []
        j = 0
        while j < len(toks):
            e = match_seq(j, vocab["units"], lem)
            if e:
                units_found.append((j, j + len(e), " ".join(e)))
                j += len(e)
            else:
                j += 1
        # "convert 5 cups to liters": source after the amount, target after it.
        # "how many liters are in 5 cups": the target is named BEFORE the amount.
        before = [u for u in units_found if amount_i is not None and u[1] <= amount_i]
        after = [u for u in units_found if amount_i is None or u[0] > amount_i]
        if before and after:
            chosen = [after[0], before[0]]
        else:
            chosen = (after or before)[:2]
        for (a, b, u), name in zip(chosen, ("unit1", "unit2")):
            slots[name] = u
            spans.append((a, b))

    found = set(slots)
    for t, v in defaults.get(intent, {}).items():
        if t not in slots:
            slots[t] = v
    return [[t, v] for t, v in slots.items()], spans, found


def outcome(parse: Parse, gold_intent: str, gold_entities) -> Dict[str, int]:
    """y_intent and y_exec for a Tier A parse (brief section 3)."""
    y_int = int(parse.intent is not None and parse.intent == gold_intent)
    y_exec = int(y_int and slot_multiset(parse.slots) == slot_multiset(gold_entities))
    return {"y_intent": y_int, "y_exec": y_exec, "no_parse": int(parse.no_parse)}
