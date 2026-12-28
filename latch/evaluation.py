"""Metrics and benchmark readers (CSR-L, FollowIR on CSR-L, MiLQ).

A run is {query id: {document id: score}}, the format of MTEB and pytrec_eval, so a saved run can be scored
by either of them.  Both metrics are reported in percent:

    ndcg    trec_eval `ndcg_cut_k`: linear gains, log2(rank + 1) discount, ideal over all judged documents
    p_mrr   FollowIR p-MRR, as `calculate_pmrr` and `rank_score` in mteb/_evaluators/retrieval_metrics.py
"""
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import clean, iter_passages, read_qrels


# ---------------------------------------------------------------- metrics
def ranked(scores):
    """Documents by decreasing score; equal scores by decreasing id, as trec_eval does."""
    return sorted(scores, key=lambda d: (scores[d], d), reverse=True)


def ndcg_of_gains(gains, ideal, k):
    """nDCG@k with linear gains; `ideal`: the grades of every judged document."""
    discount = 1 / np.log2(np.arange(2, k + 2))
    dcg = lambda g: float((np.asarray(g, dtype=float)[:k] * discount[:len(g)]).sum())
    best = dcg(sorted(ideal, reverse=True))
    return dcg(gains) / best if best > 0 else 0.0


def ndcg(run, qrels, k=10):
    """Mean nDCG@k over the queries of `qrels` ({query: {document: grade}}); every one of them must be in `run`."""
    values = []
    for q, grades in qrels.items():
        gains = [max(grades.get(d, 0.0), 0.0) for d in ranked(run[q])[:k]]
        values.append(ndcg_of_gains(gains, [max(g, 0.0) for g in grades.values()], k))
    return 100 * float(np.mean(values))


def p_mrr(run, changed):
    """FollowIR p-MRR.  Each topic is searched twice, with the original instruction ('<topic>-og') and with the
    changed one ('<topic>-changed'); `changed[topic]` lists the documents that the change makes irrelevant.
    For such a document with ranks a (original) and b (changed),

        score = b / a - 1   if a >= b    (it moved up or stayed: score <= 0)
                1 - a / b   otherwise    (it moved down, as the instruction asks: score > 0).

    Scores are averaged over the documents of a topic, then over topics.  A document missing from a list
    takes the rank after its last document."""
    topics = []
    for topic, documents in changed.items():
        before, after = ({d: r for r, d in enumerate(ranked(run[f'{topic}-{side}']), 1)}
                         for side in ('og', 'changed'))
        scores = []
        for d in documents:
            a, b = before.get(d, len(before) + 1), after.get(d, len(after) + 1)
            scores.append(b / a - 1 if a >= b else 1 - a / b)
        if scores:
            topics.append(np.mean(scores))
    return 100 * float(np.mean(topics))


# ---------------------------------------------------------------- benchmarks
@dataclass
class Benchmark:
    docs: list                      # [(id, text)]
    queries: dict                   # {id: text}
    qrels: dict = None              # {query id: {document id: grade}}, for exactly the queries above
    candidates: dict = None         # {query id: documents to re-rank} (FollowIR)
    changed: dict = None            # {topic: documents} (FollowIR)


def _table(folder, name):
    import pandas as pd
    file = Path(folder) / f'{name}.jsonl'
    if file.is_file():
        with open(file, encoding='utf8') as f:
            return [json.loads(line) for line in f if line.strip()]
    files = sorted((Path(folder) / name).glob('*.parquet'))
    assert files, f'{name} not found under {folder}'
    return [r for f in files for r in pd.read_parquet(f).to_dict('records')]


def _row_id(row):
    return str(row['_id'] if '_id' in row else row['id'])


def _corpus(folder):
    """[(id, title + text)], one entry per id."""
    return list({_row_id(r): clean(f"{r.get('title') or ''} {r.get('text') or ''}")
                 for r in _table(folder, 'corpus')}.items())


def load_csrl(folder, lang):
    """HumanEval, TREC-COVID or Touche-2020; `lang`: 'zh' or 'ja'.  Search over the whole corpus."""
    folder, qrels = Path(folder), {}
    source = next(n for n in ('qrels/test', 'qrels', 'data') if (folder / f'{n}.jsonl').is_file()
                  or any((folder / n).glob('*.parquet')))
    for r in _table(folder, source):
        if float(r['score']) > 0:
            qrels.setdefault(str(r['query-id']), {})[str(r['corpus-id'])] = float(r['score'])
    queries = {_row_id(r): clean(r['text']) for r in _table(folder, f'queries_{lang}_en')}
    queries = {q: t for q, t in queries.items() if q in qrels}
    return Benchmark(_corpus(folder), queries, {q: qrels[q] for q in queries})


def load_followir(folder, lang):
    """Core17, News21 or Robust04 with instructions.  Every query re-ranks the candidates supplied for it
    (`top_ranked`); instruction and query are joined as in our runs, 'Instruct: ...\\nQuery: ...'."""
    changed = {str(r['query-id']): list(map(str, r['corpus-ids'])) for r in _table(folder, 'qrel_diff')}
    instruction = {str(r['query-id']): clean(r['instruction']) for r in _table(folder, f'instructions_{lang}_en')}
    text = {_row_id(r): clean(r['text']) for r in _table(folder, f'queries_{lang}_en')}
    supplied = {str(r['query-id']): list(map(str, r['corpus-ids'])) for r in _table(folder, 'top_ranked')}
    queries, candidates = {}, {}
    for topic, documents in sorted(changed.items()):
        for q in (f'{topic}-og', f'{topic}-changed'):
            queries[q], candidates[q] = f'Instruct: {instruction[q]}\nQuery: {text[q]}', supplied[q]
            assert len(set(supplied[q])) == len(supplied[q]), f'{q}: a candidate is listed twice'
            assert set(documents) <= set(supplied[q]), f'{q}: a changed document is not among the candidates'
    return Benchmark(_corpus(folder), queries, candidates=candidates, changed=changed)


def load_milq(title_tsv, description_tsv, passages, qrels, n_random=20_000, seed=42):
    """MiLQ on NeuCLIR 2022, one language: the query is the code-switched title followed by the description.
    The collection holds every judged document and `n_random` others drawn from the NeuCLIR file
    (None: the full collection, which is what the MiLQ paper searches)."""
    def read(path):
        with open(path, encoding='utf8') as f:
            return dict(line.rstrip('\n').split('\t', 1) for line in f if line.strip())
    title, description, judged = read(title_tsv), read(description_tsv), read_qrels(qrels)
    assert title.keys() == description.keys(), 'titles and descriptions cover different topics'
    queries = {q: clean(f'{title[q]} {description[q]}') for q in title}
    without = [q for q in queries if not any(g > 0 for g in judged.get(q, {}).values())]
    assert not without, f'topics without a relevant document: {without}'
    judged = {q: judged[q] for q in queries}

    needed, kept, others, seen = {d for grades in judged.values() for d in grades}, {}, [], 0
    rng = random.Random(seed)
    for doc_id, text in iter_passages(passages):
        if doc_id in needed:
            kept[doc_id] = text
            continue
        seen += 1
        if n_random is None or len(others) < n_random:
            others.append((doc_id, text))
        else:                                   # reservoir sampling
            j = rng.randrange(seen)
            if j < n_random:
                others[j] = (doc_id, text)
    assert len(kept) == len(needed), f'{len(needed) - len(kept)} judged documents are not in {passages}'
    return Benchmark(sorted(kept.items()) + others, queries, judged)
