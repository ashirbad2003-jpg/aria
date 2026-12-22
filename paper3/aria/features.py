"""
Routing features (layer L2) for one clip: ASRResult x Tier A Parse.

  global (3)   avg_lp, min_lp, p_ns                       from the recogniser
  aligned (3)  a_TRIG, a_ARG, a_FUNC = min log p over the recogniser words
               aligned to parser tokens of that role (0 if the role is absent)
  lexical (5)  cov, n_conj, anaph, len, u                  from the parse
  extras       speaking rate (words/s), mean word duration  logged, not modelled
  sequence     X (n_words x 6) = [log p, word duration, gap before word,
               is_TRIG, is_ARG, is_FUNC]

Alignment (brief Phase 5): each recogniser word is normalised on its own,
giving a token sequence with a word index per token; this is matched against
the parser's tokens (the whole transcript normalised) with difflib. Equal
blocks map one-to-one; a "replace" block maps every parser token in it to
all recogniser words in the matching range (e.g. parser "17:00" <- words
"5", "p.m."). A parser token left with no word is an alignment failure: its
role then falls back to min_lp, and the failure is counted.
"""
import difflib
import math
from typing import Dict, List, Tuple

import numpy as np

from .normalise import normalise
from .tier_a import ARG, FUNC, TRIG, Parse

MIN_P = 1e-4   # same clamp as asr_whisper
GLOBAL = ["avg_lp", "min_lp", "p_ns"]
ALIGNED = ["a_TRIG", "a_ARG", "a_FUNC"]
LEXICAL = ["cov", "n_conj", "anaph", "len", "u"]
ALL11 = LEXICAL + GLOBAL + ALIGNED
EXTRAS = ["speak_rate", "mean_word_dur"]


def logp(p: float) -> float:
    return math.log(max(float(p), MIN_P))


def align(words: List[Dict], tokens: List[str]) -> Tuple[List[List[int]], int, int]:
    """For each parser token, the indices of recogniser words it came from.
    Returns (token -> word indices, unaligned tokens, tokens aligned only
    through a many-to-many "replace" block)."""
    wtoks, widx = [], []
    for k, w in enumerate(words):
        for t in normalise(w["w"]).split():
            wtoks.append(t)
            widx.append(k)
    mapping: List[List[int]] = [[] for _ in tokens]
    approx = 0
    sm = difflib.SequenceMatcher(a=tokens, b=wtoks, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for d in range(i2 - i1):
                mapping[i1 + d] = [widx[j1 + d]]
        elif op == "replace":
            ws = sorted({widx[j] for j in range(j1, j2)})
            for i in range(i1, i2):
                mapping[i] = ws
            approx += i2 - i1
        # "delete": parser tokens with no recogniser word -> stay unaligned
    failed = sum(1 for m in mapping if not m)
    return mapping, failed, approx


def clip_features(asr: Dict, parse: Parse) -> Tuple[Dict[str, float], np.ndarray, Dict]:
    """asr: a cache line (text, words, avg_lp, min_lp, p_ns, dur_s)."""
    words = asr.get("words") or []
    f = {"avg_lp": float(asr["avg_lp"]), "min_lp": float(asr["min_lp"]), "p_ns": float(asr["p_ns"])}
    f.update(parse.lexical_features())

    mapping, failed, approx = align(words, parse.tokens)
    word_role = [FUNC] * len(words)
    rank = {ARG: 2, TRIG: 1, FUNC: 0}
    per_role = {TRIG: [], ARG: [], FUNC: []}
    role_failed = {TRIG: False, ARG: False, FUNC: False}
    for j, (role, ws) in enumerate(zip(parse.roles, mapping)):
        if not ws:
            role_failed[role] = True
            continue
        for k in ws:
            per_role[role].append(logp(words[k]["p"]))
            if rank[role] > rank[word_role[k]]:
                word_role[k] = role
    for role, name in [(TRIG, "a_TRIG"), (ARG, "a_ARG"), (FUNC, "a_FUNC")]:
        present = role in parse.roles
        if not present:
            f[name] = 0.0
        elif per_role[role]:
            f[name] = min(per_role[role])
            if role_failed[role]:
                f[name] = min(f[name], f["min_lp"])
        else:
            f[name] = f["min_lp"]   # role present but none of its tokens aligned

    n = len(words)
    dur = max(float(asr.get("dur_s") or 0.0), 1e-6)
    wd = [max(w["t1"] - w["t0"], 0.0) for w in words]
    f["speak_rate"] = n / dur if n else 0.0
    f["mean_word_dur"] = float(np.mean(wd)) if n else 0.0

    X = np.zeros((n, 6), dtype=np.float32)
    prev_end = 0.0
    for k, w in enumerate(words):
        X[k, 0] = logp(w["p"])
        X[k, 1] = wd[k]
        X[k, 2] = max(w["t0"] - prev_end, 0.0)
        X[k, 3 + {TRIG: 0, ARG: 1, FUNC: 2}[word_role[k]]] = 1.0
        prev_end = w["t1"]
    info = {"n_tokens": len(parse.tokens), "n_words": n, "align_failed_tokens": failed,
            "align_approx_tokens": approx,
            "align_failed": int(failed > 0)}
    return f, X, info
