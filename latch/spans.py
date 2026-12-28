"""A code-switched query as token types and switched spans."""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .lexicon import Direction, is_function_span, is_native_script, rank_prior

FRAME, SWITCHED, PUNCT, SPACE, SPECIAL = range(5)       # language of a source token


@dataclass
class Span:
    start: int                      # character offsets in the query
    end: int
    tokens: list                    # token positions of the span
    neighbours: list                # nearest frame token on each side
    candidates: list                # every dictionary candidate (at most lexicon_cap)
    n_slots: int = 0                # candidates that own a slot (0 = the span owns none)
    native_tokens: Optional[list] = None    # tokens of the native expression in the native twin (training)

    @property
    def covered(self):
        return bool(self.candidates)

    @property
    def prior(self):
        return rank_prior(self.n_slots)


@dataclass
class ParsedQuery:
    text: str
    positions: list                 # token positions that enter the representation
    types: list                     # token type per entry of `positions`
    distances: list                 # signed distance to the nearest language boundary, clipped to [-4, 4]
    spans: list = field(default_factory=list)

    @property
    def slot_spans(self):
        return [s for s in self.spans if s.n_slots]

    @property
    def particles(self):
        """Uncovered spans made only of function characters."""
        return [s for s in self.spans if not s.covered and is_function_span(self.text[s.start:s.end])]

    @property
    def switched_share(self):
        n = sum(t in (FRAME, SWITCHED) for t in self.types)
        return sum(t == SWITCHED for t in self.types) / max(n, 1)


def token_type(text, offset, direction, lang):
    if offset is None or offset[1] <= offset[0]:
        return SPECIAL
    piece = text[offset[0]:offset[1]]
    native = any(is_native_script(c, lang) for c in piece)
    if native:
        return SWITCHED if direction is Direction.FOREIGN else FRAME
    if not piece.strip():
        return SPACE
    if not any(c.isalnum() for c in piece):
        return PUNCT
    if direction is Direction.ENGLISH:
        return SWITCHED if any(c.isalpha() for c in piece) else FRAME
    return FRAME


def boundary_distances(types):
    n, boundaries, previous = len(types), [], None
    for i, t in enumerate(types):
        if t in (FRAME, SWITCHED):
            if previous is not None and t != previous:
                boundaries.append(i)
            previous = t
    if not boundaries:
        return [4] * n
    b = np.asarray(boundaries)
    return [int(np.clip(i - b[np.abs(i - b).argmin()], -4, 4)) for i in range(n)]


def parse_query(text, positions, offsets, lexicon, max_spans, n_candidates):
    """`positions`: token positions of the representation; `offsets`: their character offsets (None = special)."""
    types = [token_type(text, o, lexicon.direction, lexicon.lang) for o in offsets]
    parsed = ParsedQuery(text, list(positions), types, boundary_distances(types))
    for start, end, candidates in lexicon.find_spans(text):
        tok = [j for j, o in enumerate(offsets) if o is not None and o[1] > o[0] and o[0] < end and o[1] > start]
        if not tok:                 # beyond the query length
            continue
        left = next((j for j in range(tok[0] - 1, -1, -1) if types[j] == FRAME), None)
        right = next((j for j in range(tok[-1] + 1, len(types)) if types[j] == FRAME), None)
        parsed.spans.append(Span(start, end, [positions[j] for j in tok],
                                 [positions[j] for j in (left, right) if j is not None], candidates))
    for span in [s for s in parsed.spans if s.covered][:max_spans]:
        span.n_slots = min(len(span.candidates), n_candidates)
    return parsed


def attach_native(parsed, switched, native_offsets):
    """Training only: give every span the tokens of its native expression in the native twin.
    `switched`: [{'surface': text in the switched query, 'native': (start, end) in the native twin}]."""
    for span in parsed.spans:
        tokens = set()
        for sw in switched or []:
            at = parsed.text.find(sw['surface'])
            while at >= 0:
                if at < span.end and at + len(sw['surface']) > span.start:
                    a, b = sw['native']
                    tokens |= {j for j, o in enumerate(native_offsets)
                               if o is not None and o[1] > o[0] and o[0] < b and o[1] > a}
                at = parsed.text.find(sw['surface'], at + 1)
        span.native_tokens = sorted(tokens) or None
