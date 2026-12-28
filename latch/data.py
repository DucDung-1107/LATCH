"""Switched training queries, the three splits, and the training collection.

An aligned row (scripts/build_mixed_queries.py) holds an English query, its translation, a word-level
switched query and the aligned word pairs behind it.  It yields the switched variants of one source query:

    word        the stored word-level query (about half of the words switched)
    term        one or two content terms switched, as natural code-switched queries do
    distractor  one term switched to a word of another query; label unchanged, no span supervision
    generated   dictionary substitutions, only to fill up to `n_variants`

For MiLQ the roles are swapped: the native query is the translation and the switched words are English."""
import csv
import gzip
import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .lexicon import STOPWORDS, Direction, has_native_script

N_TERM, N_DISTRACTOR = 2, 1


@dataclass
class Variant:
    text: str
    style: str
    switched: list = field(default_factory=list)    # [{'surface': str, 'native': (start, end) in the native query}]


@dataclass
class Example:
    qid: str
    native: str                     # q^nat
    positive: str                   # judged passage
    variants: list

    def style(self, name):
        return next((v for v in self.variants if v.style == name), None)


def clean(text):
    return ' '.join(str(text or '').split())


def split_of(qid, cfg):
    """SHA-256 of the source query id -> 'selector' (25%), 'calibration' (8%) or 'train' (67%)."""
    u = int(hashlib.sha256(str(qid).encode()).hexdigest()[:8], 16) % 1000 / 1000
    if u < cfg.selector_share:
        return 'selector'
    return 'calibration' if u < cfg.selector_share + cfg.calibration_share else 'train'


def _rng(*key):
    return random.Random(int(hashlib.sha256('|'.join(map(str, key)).encode()).hexdigest()[:16], 16))


# ---------------------------------------------------------------- aligned rows
def read_aligned_rows(path, lang):
    """Usable rows of the mixed-query file, one per source query (the last one, if it has several)."""
    rows = {}
    with open(path, encoding='utf8') as f:
        for line in f:
            r = json.loads(line)
            pairs = [s for s in r.get('switched') or [] if str(s.get('target', '')).strip()]
            targets, mixed = [s['target'].strip() for s in pairs], clean(r.get('query_mixed'))
            if r.get('aligner') != 'awesome-align' or not pairs or len(set(targets)) != len(targets):
                continue
            if not (re.search('[A-Za-z]', mixed) and any(ord(c) > 127 for c in mixed)):
                continue                        # nothing was really switched
            if not (clean(r.get('query_en')) and has_native_script(r.get('query_target', ''), lang)):
                continue
            rows[str(r['qid'])] = {'en': clean(r['query_en']), 'target': clean(r['query_target']),
                                   'mixed': mixed, 'pairs': pairs}
    return rows


def _content(word):
    w = re.sub(r"[^A-Za-z0-9'\-]", '', word)
    return w if len(w) >= 3 and w.casefold() not in STOPWORDS else None


class VariantBuilder:
    def __init__(self, rows, lexicon, cfg):
        self.lang, self.direction, self.cfg = lexicon.lang, lexicon.direction, cfg
        self.foreign = self.direction is Direction.FOREIGN
        words = set()
        for r in rows.values():
            for s in r['pairs']:
                if not self.foreign:
                    words.add(_content(str(s.get('source', ''))))
                elif 2 <= len(clean(s['target'])) <= 6 and has_native_script(s['target'], self.lang):
                    words.add(clean(s['target']))
        words.discard(None)
        self.pool = sorted(words)               # switched-language words of the distractors
        self.reverse = {}                       # English word -> foreign words, for `generated`
        if self.foreign:
            for surface, candidates in lexicon.entries.items():
                for c in candidates:
                    if ' ' not in c:
                        self.reverse.setdefault(c.casefold(), []).append(surface)

    def native(self, row):
        return row['en'] if self.foreign else row['target']

    def _slots(self, row):
        """Aligned content words: [(native span (start, end), switched surface)]."""
        words, out = [(m.start(), m.end()) for m in re.finditer(r'\S+', row['en'])], []
        for s in row['pairs']:
            i, target = s.get('source_index'), clean(s['target'])
            if i is None or not 0 <= i < len(words) or not has_native_script(target, self.lang):
                continue
            english = _content(row['en'][slice(*words[i])])
            if not english:
                continue
            if self.foreign:
                out.append((words[i], target))
            else:
                at = row['target'].find(target)
                if at >= 0:
                    out.append(((at, at + len(target)), english))
        return out

    def _switch(self, native, picks, style, supervise=True):
        picks, kept, end = sorted(picks), [], 0
        for (a, b), surface in picks:
            if a >= end:
                kept.append(((a, b), surface))
                end = b
        text = native
        for (a, b), surface in reversed(kept):
            text = f'{text[:a]} {surface} {text[b:]}'
        switched = [{'surface': s, 'native': span} for span, s in kept] if supervise else []
        return Variant(clean(text), style, switched)

    def build(self, qid, row):
        cfg, native, slots, out = self.cfg, self.native(row), self._slots(row), []

        def add(v):
            mixed = v and has_native_script(v.text, self.lang) and re.search('[A-Za-z]', v.text)
            if mixed and v.text != native and v.text not in {x.text for x in out}:
                out.append(v)

        rng = _rng(cfg.seed, qid, 'word')
        if self.foreign:
            words = [(m.start(), m.end()) for m in re.finditer(r'\S+', row['en'])]
            add(Variant(row['mixed'], 'word', [{'surface': clean(s['target']), 'native': words[s['source_index']]}
                                               for s in row['pairs'] if s['source_index'] < len(words)]))
        elif slots:
            add(self._switch(native, [s for s in slots if rng.random() < 0.5] or [rng.choice(slots)], 'word'))
        if slots:
            rng = _rng(cfg.seed, qid, 'term')
            for _ in range(4 * N_TERM):
                if sum(v.style == 'term' for v in out) < N_TERM:
                    add(self._switch(native, rng.sample(slots, min(len(slots), rng.choice([1, 1, 2]))), 'term'))
            rng = _rng(cfg.seed, qid, 'distractor')
            for _ in range(3 * N_DISTRACTOR):
                if sum(v.style == 'distractor' for v in out) < N_DISTRACTOR and self.pool:
                    add(self._switch(native, [(rng.choice(slots)[0], rng.choice(self.pool))], 'distractor', False))
        rng = _rng(cfg.seed, qid, 'generated')
        for _ in range(8 * cfg.n_variants):
            if out and len(out) < cfg.n_variants and self.foreign:
                add(self._generate(native, rng))
        return out[:cfg.n_variants]

    def _generate(self, native, rng):
        """Dictionary substitution of a random subset, a short span, the head or the tail of the query."""
        words = list(re.finditer(r'\S+', native))
        known = [i for i, m in enumerate(words) if m.group().casefold().strip('.,?!;:') in self.reverse]
        if not known:
            return None
        pattern, at = rng.choice(('word', 'span', 'head', 'tail')), rng.choice(known)
        rate, width = rng.uniform(0.2, 0.8), rng.randint(2, 4)
        keep = {'word': lambda i: rng.random() < rate, 'span': lambda i: at <= i < at + width,
                'head': lambda i: i <= at, 'tail': lambda i: i >= at}[pattern]
        chosen = [i for i in known if keep(i)] or [at]
        return self._switch(native, [((words[i].start(), words[i].end()),
                                      rng.choice(self.reverse[words[i].group().casefold().strip('.,?!;:')]))
                                     for i in chosen], 'generated', False)


# ---------------------------------------------------------------- collection
def iter_passages(path):
    """(id, text) from .jsonl, .tsv (either may be gzipped) or .parquet files, or a directory of them."""
    path = Path(path)
    kind = lambda p: Path(p.stem).suffix if p.suffix == '.gz' else p.suffix
    files = [path] if path.is_file() else sorted(p for p in path.rglob('*')
                                                 if kind(p) in ('.jsonl', '.tsv', '.parquet'))
    assert files, f'no passages under {path}'
    for file in files:
        if kind(file) == '.parquet':
            import pyarrow.parquet as pq
            for batch in pq.ParquetFile(file).iter_batches(10_000):
                yield from map(_passage, batch.to_pylist())
        else:
            with (gzip.open if file.suffix == '.gz' else open)(file, 'rt', encoding='utf8') as f:
                for line in f:
                    if not line.strip():
                        continue
                    if kind(file) == '.jsonl':
                        yield _passage(json.loads(line))
                    else:
                        doc_id, text = line.rstrip('\n').split('\t', 1)
                        yield doc_id, clean(text)


def _passage(row):
    doc_id = next(row[k] for k in ('_id', 'doc_id', 'docid', 'pid', 'id') if k in row)
    return str(doc_id), clean(f"{row.get('title') or ''} {row.get('text') or row.get('passage') or ''}")


def read_qrels(path):
    """{qid: {doc id: grade}} from BEIR (qid, doc, grade) or TREC (qid, 0, doc, grade) files."""
    out = {}
    with open(path, encoding='utf8') as f:
        for row in csv.reader((' '.join(line.split()) for line in f), delimiter=' '):
            if len(row) < 3 or not re.fullmatch(r'-?\d+(\.\d+)?', row[-1]):
                continue            # header
            out.setdefault(row[0], {})[row[-2]] = float(row[-1])
    return out


def load_training_data(mixed_path, qrels_path, passages_path, lexicon, cfg):
    """(examples, docs).  The lexicon is extended with alignment entries that exclude all selected queries."""
    rows, qrels = read_aligned_rows(mixed_path, lexicon.lang), read_qrels(qrels_path)
    positive = {q: next(d for d, g in qrels[q].items() if g > 0)
                for q in rows if any(g > 0 for g in qrels.get(q, {}).values())}
    order, builder, examples = sorted(positive), VariantBuilder(rows, lexicon, cfg), []
    random.Random(cfg.seed).shuffle(order)
    for q in order:
        variants = builder.build(q, rows[q])
        if variants:
            examples.append(Example(q, builder.native(rows[q]), positive[q], variants))
        if len(examples) == cfg.n_queries:
            break
    lexicon.add_alignments(mixed_path, {e.qid for e in examples})

    needed, docs, free = {e.positive for e in examples}, {}, cfg.n_train_docs
    free -= len(needed)
    for doc_id, text in iter_passages(passages_path):
        if doc_id in needed:
            docs[doc_id] = text
            needed.discard(doc_id)
        elif free > 0 and doc_id not in docs:
            docs[doc_id] = text
            free -= 1
        if not needed and free <= 0:
            break
    examples = [e for e in examples if e.positive in docs]
    print(f'{len(examples)} source queries, {sum(len(e.variants) for e in examples)} variants '
          f'{dict(Counter(v.style for e in examples for v in e.variants))}, {len(docs)} passages, '
          f'{len(lexicon)} lexicon entries')
    return examples, list(docs.items())
