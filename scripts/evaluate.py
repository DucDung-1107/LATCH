"""Score a trained LATCH checkpoint: nDCG@10 on CSR-L, p-MRR on FollowIR, nDCG@20 on MiLQ.

    python scripts/evaluate.py --checkpoint runs/me5_zh.pt --benchmark csrl --lang zh \
        --data CSR-L/HumanEvalRetrieval-CSR-L CSR-L/trec-covid-CSR-L CSR-L/webis-touche2020-v3-CSR-L
    python scripts/evaluate.py --checkpoint runs/me5_zh.pt --benchmark followir --lang zh \
        --data CSR-L/core17-instructions-mteb-CSR-L CSR-L/news21-instructions-mteb-CSR-L \
               CSR-L/robust04-instructions-mteb-CSR-L
    python scripts/evaluate.py --checkpoint runs/me5_ru.pt --benchmark milq --titles <titles> \
        --descriptions <descriptions> --passages <documents> --qrels <qrels>

Prints one score per data set and their mean.  --raw scores the frozen retriever alone (the Base row);
--save-runs writes {query: {document: score}} files that pytrec_eval and MTEB read.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from latch.evaluation import load_csrl, load_followir, load_milq, ndcg, p_mrr
from latch.search import LatchSearcher


def search(searcher, data, batch_size, raw):
    index, run, ids = searcher.model.retriever.build_index(data.docs), {}, list(data.queries)
    for s in range(0, len(ids), batch_size):
        batch = ids[s:s + batch_size]
        candidates = [data.candidates[q] for q in batch] if data.candidates else None
        run.update(zip(batch, searcher.rank([data.queries[q] for q in batch], index, candidates=candidates, raw=raw)))
    return run


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--model', help='retriever directory, if it moved since training')
    p.add_argument('--benchmark', choices=('csrl', 'followir', 'milq'), required=True)
    p.add_argument('--data', nargs='+', help='CSR-L or FollowIR directories')
    p.add_argument('--lang', choices=('zh', 'ja'))
    for name in ('titles', 'descriptions', 'passages', 'qrels'):
        p.add_argument('--' + name, help='MiLQ')
    p.add_argument('--n-random', type=int, default=20_000,
                   help='MiLQ: unjudged documents in the collection, -1 for the full collection')
    p.add_argument('--raw', action='store_true')
    p.add_argument('--save-runs', type=Path)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    if args.benchmark == 'milq':
        if not all((args.titles, args.descriptions, args.passages, args.qrels)):
            p.error('milq needs --titles, --descriptions, --passages and --qrels')
    elif not (args.data and args.lang):
        p.error(f'{args.benchmark} needs --data and --lang')

    searcher = LatchSearcher.load(args.checkpoint, args.device, args.model)
    if args.benchmark == 'followir':
        searcher.model.retriever.query_length = searcher.model.retriever.spec.long_query_length
    k = 20 if args.benchmark == 'milq' else 10
    metric, scores = 'p-MRR' if args.benchmark == 'followir' else f'nDCG@{k}', []
    for source in args.data if args.benchmark != 'milq' else [args.passages]:
        if args.benchmark == 'csrl':
            data = load_csrl(source, args.lang)
        elif args.benchmark == 'followir':
            data = load_followir(source, args.lang)
        else:
            data = load_milq(args.titles, args.descriptions, args.passages, args.qrels,
                             None if args.n_random < 0 else args.n_random)
        run = search(searcher, data, args.batch_size, args.raw)
        scores.append(p_mrr(run, data.changed) if data.changed else ndcg(run, data.qrels, k))
        name = Path(source).name
        print(f'{name}: {metric} {scores[-1]:.2f} ({len(data.queries)} queries, {len(data.docs)} documents)')
        if args.save_runs:
            args.save_runs.mkdir(parents=True, exist_ok=True)
            (args.save_runs / f'{name}.json').write_text(json.dumps(run), encoding='utf8')
    if len(scores) > 1:
        print(f'mean: {metric} {sum(scores) / len(scores):.2f}')


if __name__ == '__main__':
    main()
