"""Build the switched training queries from parallel MS MARCO / mMARCO queries.

    python scripts/build_mixed_queries.py --lang zh --english english_queries.train.tsv \
        --target chinese_queries.train.tsv --labelled triples.train.ids.small.tsv \
        --aligner bert-base-multilingual-cased --output mixed_zh.jsonl

1. Persian has no mMARCO queries: pass --nllb and the English queries are translated first.
2. Awesome-Align (softmax extraction) aligns every query with its translation.
3. Aligned words are switched.  Chinese, Japanese: one row per query, every aligned word with probability 0.5.
   Russian, Persian: up to four rows per query, each with 70-80% of the English words switched.
Each output row keeps the query, its translation and the switched word pairs, from which latch.data derives
the term-level variants and, for MiLQ, the variants with English words inside the translation.
"""
import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from latch.lexicon import has_native_script

SEED = 42
SWITCH_PROBABILITY = 0.5                                        # zh, ja
HEAVY_RATIO, HEAVY_ROWS = (0.70, 0.80), 4                       # ru, fa
HEAVY_LANGUAGES = {'ru': 'russian', 'fa': 'persian'}
PROTECTED = re.compile(r'https?://\S+|`[^`]+`|\b(?=[A-Za-z0-9_]*\d)[A-Za-z0-9_]+\b|\b[A-Za-z_]+_[A-Za-z0-9_]+\b')
ENGLISH_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")
CJK = re.compile('[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff]+')


def read_queries(path):
    with open(path, encoding='utf8') as f:
        return dict(line.rstrip('\n').split('\t', 1) for line in f if '\t' in line)


def labelled_ids(path, known, limit):
    """First `limit` query ids of the training triples or qrels that have both queries."""
    out = {}
    with open(path, encoding='utf8') as f:
        for line in f:
            qid = line.split('\t', 1)[0]
            if qid in known:
                out[qid] = None
                if len(out) == limit:
                    break
    return list(out)


def translate(queries, model_name, code='pes_Arab', batch_size=48):
    """NLLB-200 translation of {qid: English query}."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(model_name, src_lang='eng_Latn')
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device).eval()
    ids, out = list(queries), {}
    for s in range(0, len(ids), batch_size):
        batch = ids[s:s + batch_size]
        x = tok([queries[q] for q in batch], return_tensors='pt', padding=True, truncation=True, max_length=128)
        with torch.inference_mode():
            y = model.generate(**x.to(device), forced_bos_token_id=tok.convert_tokens_to_ids(code),
                               max_new_tokens=128, num_beams=4)
        out.update(zip(batch, (t.strip() for t in tok.batch_decode(y, skip_special_tokens=True))))
    return out


def tokenizer(lang):
    if lang == 'zh':
        import jieba
        return lambda text: [t for t in jieba.lcut(text) if t.strip()]
    if lang == 'ja':
        import fugashi
        import unidic_lite
        tagger = fugashi.Tagger(f'-d "{unidic_lite.DICDIR}"')
        return lambda text: [w.surface for w in tagger(text) if w.surface.strip()]
    return str.split


def align(records, model, folder, batch_size=32):
    """Word pairs [(source index, target index)] per record."""
    parallel, output = folder / 'parallel.txt', folder / 'alignment.pharaoh'
    with open(parallel, 'w', encoding='utf8', newline='\n') as f:
        f.writelines(' '.join(r['source']) + ' ||| ' + ' '.join(r['target']) + '\n' for r in records)
    subprocess.run(['awesome-align', '--data_file', str(parallel), '--output_file', str(output),
                    '--model_name_or_path', model, '--extraction', 'softmax', '--batch_size', str(batch_size)],
                   check=True)
    lines = output.read_text(encoding='utf8').splitlines()
    assert len(lines) == len(records), (len(lines), len(records))
    return [[tuple(map(int, p.split('-'))) for p in line.split()] for line in lines]


def join(tokens):
    """Spaces between words, none between two Chinese or Japanese tokens."""
    text = ''
    for t in tokens:
        text += t if not text or (CJK.fullmatch(t) and CJK.fullmatch(text[-1])) else ' ' + t
    return text


def _random(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)


def switch(record, pairs, lang):
    """The word-level switched rows of one query (none if too few words are aligned)."""
    source, target, mapping = record['source'], record['target'], {}
    if lang not in HEAVY_LANGUAGES:
        for i, j in pairs:
            mapping.setdefault(i, j)
        rng = random.Random(SEED ^ _random(record['qid']))
        chosen = [i for i, j in sorted(mapping.items()) if not PROTECTED.fullmatch(source[i])
                  and not PROTECTED.fullmatch(target[j]) and rng.random() < SWITCH_PROBABILITY]
        return [_row(record, mapping, chosen, join)] if chosen else []

    lexical = {i for i, w in enumerate(source) if ENGLISH_WORD.fullmatch(w) and not PROTECTED.fullmatch(w)}
    for i, j in pairs:
        if i in lexical and has_native_script(target[j], lang):
            mapping.setdefault(i, j)
    rows = []
    for v in range(HEAVY_ROWS):
        rng = random.Random(_random(f'{SEED}|{HEAVY_LANGUAGES[lang]}|{record["qid"]}|{v}'))
        n = round(rng.uniform(*HEAVY_RATIO) * len(lexical))
        # rounding can leave the 70-80% range in short queries; such rows are dropped
        if 1 <= n <= len(mapping) and HEAVY_RATIO[0] <= n / len(lexical) <= HEAVY_RATIO[1]:
            rows.append(_row(record, mapping, sorted(rng.sample(sorted(mapping), n)), ' '.join))
    return rows


def _row(record, mapping, chosen, join_tokens):
    source, target, mixed = record['source'], record['target'], list(record['source'])
    for i in chosen:
        mixed[i] = target[mapping[i]]
    return {'qid': record['qid'], 'query_en': ' '.join(source), 'query_target': record['text'],
            'query_mixed': join_tokens(mixed), 'aligner': 'awesome-align',
            'switched': [{'source_index': i, 'target_index': mapping[i], 'source': source[i],
                          'target': target[mapping[i]]} for i in chosen]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--lang', choices=('zh', 'ja', 'ru', 'fa'), required=True)
    p.add_argument('--english', required=True, help='TSV: query id, English query')
    p.add_argument('--target', help='TSV: query id, translated query')
    p.add_argument('--nllb', help='NLLB-200 checkpoint, used when --target is missing')
    p.add_argument('--labelled', required=True, help='training triples or qrels (query id in the first column)')
    p.add_argument('--aligner', required=True, help='multilingual BERT for Awesome-Align')
    p.add_argument('--limit', type=int, default=500_000)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    if not args.target and not args.nllb:
        p.error('give --target or --nllb')

    english = read_queries(args.english)
    target = read_queries(args.target) if args.target else None
    known = english.keys() & target.keys() if target else english.keys()
    ids = labelled_ids(args.labelled, known, args.limit)
    if target is None:
        target = translate({q: english[q] for q in ids}, args.nllb, {'fa': 'pes_Arab', 'ru': 'rus_Cyrl',
                                                                     'zh': 'zho_Hans', 'ja': 'jpn_Jpan'}[args.lang])
    split, records = tokenizer(args.lang), []
    for q in ids:
        r = {'qid': q, 'text': target[q], 'source': english[q].split(), 'target': split(target[q])}
        if r['source'] and r['target']:
            records.append(r)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with open(output, 'w', encoding='utf8', newline='\n') as f:
        for r, pairs in zip(records, align(records, args.aligner, output.parent)):
            rows = switch(r, pairs, args.lang)
            f.writelines(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
            kept += bool(rows)
    print(f'{kept} of {len(records)} queries switched -> {output}')


if __name__ == '__main__':
    main()
