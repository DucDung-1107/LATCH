"""Bilingual lexicon: MUSE entries, alignment-derived entries, segmentation and rank prior.

Two directions are supported.  ``Direction.FOREIGN`` is CSR-L: an English frame with Chinese or
Japanese spans whose candidates are English.  ``Direction.ENGLISH`` is MiLQ: a Chinese, Persian or
Russian frame with English spans whose candidates are native renderings.
"""
import json
import random
import re
import unicodedata
from collections import Counter, OrderedDict, defaultdict
from enum import Enum

MAX_ENTRY_CHARS = 8                 # longest entry tried by forward maximum matching (characters)
MAX_ENTRY_WORDS = 4                 # the same for English phrases (words)

# alignment-derived entries: minimum count, minimum share; stricter for one-character entries
MIN_COUNT, MIN_SHARE = 3, 0.10
SINGLE_CHAR_COUNT, SINGLE_CHAR_SHARE = 20, 0.30

FUNCTION_CHARS = set('的了吗呢吧啊是在和与并及或被把对从到也都就还很会能可这那中上下个按则且否之')
STOPWORDS = set(
    'a an the of to in on at for and or is are was were be been being it its this that these those with by from '
    'as not no do does did how what which who whom whose when where why can could should would will may might '
    'must have has had than then there their they them he she his her we our you your i me my'.split())
_JA_PUNCT = set('、。・「」『』々ー〜〃〆')
_LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'’\-]*")


class Direction(str, Enum):
    FOREIGN = 'foreign-in-english'
    ENGLISH = 'english-in-native'


# ---------------------------------------------------------------- scripts
def is_han(ch):
    o = ord(ch)
    return 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x2A6DF


def is_kana(ch):
    o = ord(ch)
    return 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xFF66 <= o <= 0xFF9F


def is_cjk(ch):
    return is_han(ch) or is_kana(ch) or ch in _JA_PUNCT


def is_native_script(ch, lang):
    """Characters of a non-English language `lang`."""
    if lang in ('zh', 'ja'):
        return is_cjk(ch)
    if lang == 'ru':
        return 0x0400 <= ord(ch) <= 0x052F
    if lang == 'fa':
        o = ord(ch)
        return 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0x08A0 <= o <= 0x08FF
    raise ValueError(f'unsupported language: {lang}')


def has_native_script(text, lang):
    return any(is_native_script(c, lang) for c in text)


def is_function_span(text):
    """True for a span made only of particles / function characters."""
    chars = [c for c in text if is_cjk(c)]
    return bool(chars) and all(c in FUNCTION_CHARS for c in chars)


def normalise_native(token, lang):
    """Surface normalisation of a whitespace token (Russian, Persian); Chinese and Japanese are unchanged."""
    if lang in ('zh', 'ja'):
        return str(token).strip()
    t = unicodedata.normalize('NFC', str(token)).strip()
    while t and unicodedata.category(t[0])[0] in 'PSN':
        t = t[1:]
    while t and unicodedata.category(t[-1])[0] in 'PSN':
        t = t[:-1]
    if lang == 'ru':
        return t.casefold()
    t = t.replace('ي', 'ی').replace('ك', 'ک').replace('ى', 'ی')
    return ''.join(c for c in t if unicodedata.category(c) != 'Mn' and c != 'ـ')


def english_stems(word):
    """Stems whose candidates an uncovered inflected English word may take."""
    out = []

    def add(x):
        if len(x) >= 3 and x != word and x not in out:
            out.append(x)

    if word.endswith('ies'):
        add(word[:-3] + 'y')
    if word.endswith('es'):
        add(word[:-2])
    if word.endswith('s') and not word.endswith('ss'):
        add(word[:-1])
    for suffix in ('ing', 'ed'):
        if word.endswith(suffix):
            base = word[:-len(suffix)]
            add(base)
            add(base + 'e')
            if len(base) > 2 and base[-1] == base[-2]:
                add(base[:-1])
    if word.endswith('ly'):
        add(word[:-2])
    if word.endswith('ness'):
        add(word[:-4])
    return out


# ---------------------------------------------------------------- lexicon
class Lexicon:
    """surface form of the switched language -> candidates in the native language, best first."""

    def __init__(self, entries, direction, lang, cap=5):
        self.direction, self.lang, self.cap = Direction(direction), lang, cap
        self.entries = {k: list(v) for k, v in entries.items() if v}        # capped at look-up

    def __len__(self):
        return len(self.entries)

    def __contains__(self, key):
        return key in self.entries

    # ---- construction ----
    @classmethod
    def from_muse(cls, path, direction, lang, cap=5, max_entries=5000):
        """Read a MUSE dictionary `source target` (foreign->English or English->native)."""
        direction = Direction(direction)
        rows = OrderedDict()
        with open(path, encoding='utf8') as f:
            for line in f:
                parts = line.strip().split('\t', 1) if '\t' in line else line.split(maxsplit=1)
                if len(parts) != 2:
                    continue
                key, value = (x.strip() for x in parts)
                if direction is Direction.ENGLISH:
                    key = key.casefold()
                    if key in STOPWORDS or not has_native_script(value, lang):
                        continue
                if not key or not value or any(c.isspace() for c in key):
                    continue
                if key not in rows and len(rows) >= max_entries:
                    break
                values = rows.setdefault(key, [])
                if value not in values:
                    values.append(value)
        return cls(rows, direction, lang, cap)

    def add_alignments(self, mixed_path, exclude_qids):
        """Add the word pairs Awesome-Align found in the parallel queries, ranked by count and followed by the
        MUSE candidates.  `exclude_qids`: source queries used for training, selector fitting and calibration."""
        foreign, exclude = self.direction is Direction.FOREIGN, set(map(str, exclude_qids))
        counts, freq, seen = defaultdict(Counter), Counter(), set()
        with open(mixed_path, encoding='utf8') as f:
            for line in f:
                row = json.loads(line)
                qid = str(row['qid'])
                if qid in exclude or row.get('aligner') != 'awesome-align':
                    continue
                if not foreign and self.lang not in ('zh', 'ja') and qid not in seen:
                    seen.add(qid)
                    freq.update(w for w in (normalise_native(t, self.lang) for t in row['query_target'].split()) if w)
                for sw in row.get('switched') or []:
                    native = normalise_native(sw.get('target', ''), self.lang)
                    english = re.sub(r'[^a-z0-9\- ]', '', str(sw.get('source', '')).casefold()).strip()
                    if not native or ' ' in native or not has_native_script(native, self.lang):
                        continue
                    if len(english) < 2 or english in STOPWORDS:
                        continue
                    key, value = (native, english) if foreign else (english, native)
                    counts[key][value] += 1

        def by_frequency(values):       # MUSE lists the surface forms of Russian and Persian in no useful order
            return sorted(values, key=lambda v: -freq[normalise_native(v, self.lang)]) if freq else list(values)

        aligned = set()
        for key, c in counts.items():
            total, kept = sum(c.values()), []
            for value, n in c.most_common(self.cap + 2):
                if n < MIN_COUNT or n / total < MIN_SHARE:
                    continue
                strict = len(key if foreign else value) == 1
                if strict and not (n >= SINGLE_CHAR_COUNT and n / total >= SINGLE_CHAR_SHARE):
                    if foreign and not kept:
                        break           # a one-character entry is judged by its best candidate
                    if not foreign:
                        continue
                kept.append(value)
            if not kept:
                continue
            have = {normalise_native(v, self.lang) for v in kept}
            rest = [v for v in self.entries.get(key, []) if normalise_native(v, self.lang) not in have]
            self.entries[key] = (kept[:self.cap] + by_frequency(rest))[:self.cap]
            aligned.add(key)
        for key in self.entries:
            if key not in aligned:
                self.entries[key] = by_frequency(self.entries[key])
        return self

    def drop(self, share, seed):
        """A copy without a random `share` of the entries."""
        rng = random.Random(seed)
        kept = {k: v for k, v in self.entries.items() if rng.random() >= share}
        return Lexicon(kept, self.direction, self.lang, self.cap)

    # ---- lookup ----
    def candidates(self, surface):
        """At most `cap` candidates of a span; an English word without an entry takes those of its stem."""
        if self.direction is Direction.FOREIGN:
            return self.entries.get(surface, [])[:self.cap]
        key = ' '.join(surface.casefold().replace('’', "'").split())
        if key not in self.entries and ' ' not in key:
            key = next((s for s in english_stems(key) if s in self.entries), key)
        return self.entries.get(key, [])[:self.cap]

    # ---- segmentation ----
    def _segment_run(self, text, start, end):
        """Forward maximum matching; characters that start no entry are merged into one uncovered span."""
        def longest(i):
            for n in range(min(MAX_ENTRY_CHARS, end - i), 0, -1):
                if text[i:i + n] in self.entries:
                    return n
            return 0

        i, out = start, []
        while i < end:
            n = longest(i)
            if n:
                out.append((i, i + n))
                i += n
                continue
            j = i + 1
            while j < end and not longest(j):
                j += 1
            out.append((i, j))
            i = j
        return out

    def find_spans(self, text):
        """[(start, end, candidates)] of the switched spans, left to right.  Empty candidates = uncovered."""
        spans = []
        if self.direction is Direction.FOREIGN:
            i = 0
            while i < len(text):
                if not (is_han(text[i]) or is_kana(text[i])):
                    i += 1
                    continue
                j = i + 1
                while j < len(text) and (is_han(text[j]) or is_kana(text[j])):
                    j += 1
                spans += self._segment_run(text, i, j)
                i = j
        else:
            words, i = list(_LATIN_WORD.finditer(text)), 0
            while i < len(words):
                n = 1
                for k in range(min(MAX_ENTRY_WORDS, len(words) - i), 1, -1):
                    adjacent = all(not text[words[t].end():words[t + 1].start()].strip() for t in range(i, i + k - 1))
                    if adjacent and ' '.join(w.group().casefold() for w in words[i:i + k]) in self.entries:
                        n = k
                        break
                spans.append((words[i].start(), words[i + n - 1].end()))
                i += n
        return [(a, b, self.candidates(text[a:b])) for a, b in spans]


def rank_prior(n):
    """pi_k proportional to 1/k over n candidates."""
    raw = [1.0 / (k + 1) for k in range(n)]
    total = sum(raw)
    return [x / total for x in raw]
