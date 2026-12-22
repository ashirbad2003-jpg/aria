"""
Nested-intent detection for STOP (Tier A extension for E3; approved 2026-09-26).

Tier A predicts the top-level intent T. This module adds the intents nested
inside T's slots ("what's the weather at [IN:GET_LOCATION_HOME home]"), with the
position where each is spoken, so spoken order can be compared with dependency
order on ASR text. Everything is induced from STOP TRAIN gold parses:

  * nested lexicon: for each intent type N that occurs nested, the words spoken
    under N (not inside a deeper intent) vs all other words, ranked by the
    log-odds ratio with an informative Dirichlet prior (same method as the
    top-level lexicon), min count 5, top k;
  * allowed nesting: parent -> child intent pairs seen >= MIN_EDGE times in train.

Detection: children of T = allowed N whose summed lexicon weight over the
utterance's tokens is >= theta (one per label); grandchildren likewise under
each predicted child (depth <= 3). Position of a nested intent = its first token
with positive weight; position of T = its first TRIG token (0 if none).
k and theta are tuned on STOP dev gold text (edge F1).
"""
import math
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

from .normalise import normalise

MIN_EDGE = 5


@lru_cache(maxsize=None)
def _parse(s):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_manifests import parse_seqlogical
    return parse_seqlogical(s)


@lru_cache(maxsize=None)
def _norm_word(w):
    return tuple(normalise(w).split())


def gold_structure(seqlogical: str):
    """(top label, [(parent label, child label)], {node_id: (label, parent_id, first_word_idx)})."""
    tree = _parse(seqlogical)
    nodes, counter, pos = {}, Counter(), [0]

    def walk(node, parent):
        my = parent
        if node[0].startswith("IN:"):
            counter[node[0]] += 1
            my = f"{node[0]}#{counter[node[0]]}"
            nodes[my] = [node[0], parent, None]
        for c in node[1]:
            if isinstance(c, tuple):
                walk(c, my)
            else:
                for _ in _norm_word(c) or ("",):
                    if my is not None and nodes[my][2] is None:
                        nodes[my][2] = pos[0]
                    pos[0] += 1

    walk(tree, None)
    edges = [(nodes[p][0], lab) for lab, p, _ in nodes.values() if p]
    return tree[0], sorted(edges), nodes


def own_words(seqlogical: str) -> Dict[str, List[List[str]]]:
    """label -> list of token lists spoken directly under each NESTED intent node."""
    tree = _parse(seqlogical)
    out = defaultdict(list)

    def walk(node, owner, depth):
        if node[0].startswith("IN:"):
            if depth > 0:
                out[node[0]].append([])
                owner = (node[0], len(out[node[0]]) - 1)
            else:
                owner = None
            depth += 1
        for c in node[1]:
            if isinstance(c, tuple):
                walk(c, owner, depth)
            elif owner is not None:
                out[owner[0]][owner[1]].extend(_norm_word(c))

    walk(tree, None, 0)
    return out


class NestedDetector:
    def __init__(self, lexicon: Dict[str, Dict[str, float]], allowed: Dict[str, Dict[str, int]],
                 theta: float, k: int):
        self.lexicon, self.allowed, self.theta, self.k = lexicon, allowed, theta, k

    @staticmethod
    def count(train_parses: List[str]):
        """One pass over train: words under each nested intent, background words,
        parent -> child edge counts. Independent of k and theta."""
        per, bg, allowed = defaultdict(Counter), Counter(), defaultdict(Counter)

        def words(n):
            for c in n[1]:
                if isinstance(c, tuple):
                    yield from words(c)
                else:
                    yield from _norm_word(c)
        for s in train_parses:
            _, edges, _ = gold_structure(s)
            for p_, c in edges:
                allowed[p_][c] += 1
            nested_tokens = set()
            for lab, occs in own_words(s).items():
                for toks in occs:
                    per[lab].update(set(toks))
                    nested_tokens |= set(toks)
            bg.update(set(words(_parse(s))) - nested_tokens)
        return per, bg, allowed

    @classmethod
    def from_counts(cls, counts, k: int = 20, theta: float = 2.0, min_count: int = 5,
                    alpha0: float = 1000.0):
        per, bg, allowed = counts
        lex = {}
        n_bg = sum(bg.values())
        for lab, cnt in per.items():
            n_i = sum(cnt.values())
            n_all = n_i + n_bg
            scored = []
            for w, y_i in cnt.items():
                if y_i < min_count:
                    continue
                a = alpha0 * (y_i + bg[w]) / n_all
                y_o = bg[w]
                d = (math.log((y_i + a) / (n_i + alpha0 - y_i - a))
                     - math.log((y_o + a) / (n_bg + alpha0 - y_o - a)))
                if d > 0:
                    scored.append((w, round(d, 4)))
            scored.sort(key=lambda x: (-x[1], x[0]))
            lex[lab] = dict(scored[:k])
        allowed = {p_: {c: n for c, n in cs.items() if n >= MIN_EDGE} for p_, cs in allowed.items()}
        return cls(lex, {p_: cs for p_, cs in allowed.items() if cs}, theta, k)

    @classmethod
    def induce(cls, train_parses: List[str], k: int = 20, theta: float = 2.0,
               min_count: int = 5, alpha0: float = 1000.0):
        return cls.from_counts(cls.count(train_parses), k, theta, min_count, alpha0)

    def _score(self, label, tokens):
        w = self.lexicon.get(label, {})
        s = sum(w.get(t, 0.0) for t in tokens)
        first = next((i for i, t in enumerate(tokens) if w.get(t, 0) > 0), None)
        return s, first

    def detect(self, tokens: List[str], top: str, top_pos: int) -> Tuple[List[Tuple[str, str]], Dict]:
        """Returns (edges, nodes) in the same form as gold_structure."""
        nodes = {f"{top}#1": [top, None, top_pos]}
        frontier = [(f"{top}#1", top, 1)]
        counter = Counter({top: 1})
        while frontier:
            pid, plab, depth = frontier.pop(0)
            if depth >= 3:
                continue
            for c in sorted(self.allowed.get(plab, {})):
                s, first = self._score(c, tokens)
                if s >= self.theta and first is not None:
                    counter[c] += 1
                    cid = f"{c}#{counter[c]}"
                    nodes[cid] = [c, pid, first]
                    frontier.append((cid, c, depth + 1))
        edges = sorted((nodes[p][0], lab) for lab, p, _ in nodes.values() if p)
        return edges, nodes

    def to_json(self):
        return {"k": self.k, "theta": self.theta, "min_edge": MIN_EDGE,
                "lexicon": self.lexicon, "allowed": self.allowed}
