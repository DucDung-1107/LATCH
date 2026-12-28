"""Train LATCH on a frozen retriever: latent encoder and SlotBridge (two stages), then the selector.

    python scripts/train.py --retriever me5 --lang zh --dictionary zh-en.0-5000.txt \
        --mixed-queries mixed_zh.jsonl --qrels msmarco/qrels/train.tsv --passages msmarco/corpus.jsonl \
        --output runs/me5_zh.pt

MiLQ (English spans in a native-language query): add --direction english-in-native, an English-to-native
dictionary and the neuMARCO passages of that language.
"""
import argparse
import sys
from dataclasses import fields
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from latch.config import RETRIEVERS, LatchConfig
from latch.data import load_training_data
from latch.lexicon import Direction, Lexicon
from latch.retrievers import load_retriever
from latch.search import LatchSearcher
from latch.selector import Selector, collect_records
from latch.training import World, train
from latch.views import Latch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--retriever', choices=RETRIEVERS, required=True)
    p.add_argument('--model', help='hub id or directory, if not the default of the retriever')
    p.add_argument('--doc-model', help='separate document encoder of a fine-tuned single-vector retriever')
    p.add_argument('--lang', choices=('zh', 'ja', 'fa', 'ru'), required=True)
    p.add_argument('--direction', choices=[d.value for d in Direction], default=Direction.FOREIGN.value)
    p.add_argument('--dictionary', required=True, help='MUSE dictionary, switched language -> native language')
    p.add_argument('--mixed-queries', required=True, help='output of scripts/build_mixed_queries.py')
    p.add_argument('--qrels', required=True)
    p.add_argument('--passages', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    for f in fields(LatchConfig):
        p.add_argument('--' + f.name.replace('_', '-'), type=type(f.default), default=f.default)
    args = p.parse_args()

    cfg = LatchConfig(**{f.name: getattr(args, f.name) for f in fields(LatchConfig)})
    spec = RETRIEVERS[args.retriever]
    spec.model, spec.doc_model = args.model or spec.model, args.doc_model
    lexicon = Lexicon.from_muse(args.dictionary, args.direction, args.lang, cfg.lexicon_cap)
    examples, docs = load_training_data(args.mixed_queries, args.qrels, args.passages, lexicon, cfg)

    torch.manual_seed(cfg.seed)
    retriever = load_retriever(spec, args.device, (args.lang, 'en'))
    model = Latch(retriever, lexicon, cfg).to(args.device)
    world = World(retriever, examples, docs, cfg)
    train(model, world)

    selector = Selector(cfg).fit(collect_records(model, world, 'selector'))
    print('calibration:', selector.calibrate(collect_records(model, world, 'calibration')))
    LatchSearcher(model, selector).save(args.output)


if __name__ == '__main__':
    main()
