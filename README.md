# LATCH: Context-Conditioned Query Adaptation for Frozen Code-Switched Retrieval

Code-switched queries keep an expression from one language inside a request written in another, as in
`COVID-19 complications associated with 高血压`. A frozen retriever then has to keep the expression as typed,
translate it, or read it in context. LATCH infers how well each dictionary candidate fits the switched span,
builds one query view for each of these three options, and learns from retrieval reward how to combine them for
each query. The retriever and the document index stay frozen, and no LLM is called at query time.

![Overview of LATCH](assets/overview.png)

*Overview of LATCH for each code-switched query. Snowflakes mark frozen modules, flames mark trained ones.*

## Method

1. **Spans and candidates.** Forward maximum matching in a [bilingual lexicon](#bilingual-lexicon) splits every
   switched run into spans and gives each span its candidate translations, with a rank prior proportional to 1/k.
2. **Latent encoder.** A small role-masked transformer reads the frozen encoder's states and the candidates. It
   returns a distribution α over the candidates of each span, and latents for language match and residual
   uncertainty.
3. **Three views.**
   - *Raw*: the query as typed.
   - *Translated*: up to K = 3 whole-query rewrites, weighted by the product of their α.
   - *Masked*: every covered span becomes a mask token, and **SlotBridge**, a gated cross-attention at one third
     and two thirds of the encoder depth, supplies the candidates in hidden space with log α as attention bias.
4. **Selector.** An MLP ensemble predicts the reward of 15 fixed mixtures of the views from a 10-dimensional
   context. Documents are ranked with the best predicted mixture. Losses against the raw query count twice.

## Results

Mean nDCG@10 on CSR-L (HumanEval, TREC-COVID, Touché 2020) with human-written code-switched queries:

| Retriever | Zh: base | Zh: LATCH | Ja: base | Ja: LATCH |
|---|---:|---:|---:|---:|
| mE5-large | 57.87 | **63.64** | 55.74 | **64.24** |
| ColBERT-X (PLAID-X) | 48.85 | **51.60** | 44.89 | **46.84** |
| LateOn | 66.19 | **69.60** | 57.10 | **65.03** |
| E5-large-v2 | 48.72 | **61.44** | 46.87 | **58.26** |
| MiniLM-L12 | 39.39 | **50.30** | 39.66 | **49.35** |

nDCG@20 on the code-switched queries of [MiLQ](https://aclanthology.org/2025.emnlp-main.1153/):

| Retriever | Zh: base | Zh: LATCH | Fa: base | Fa: LATCH | Ru: base | Ru: LATCH |
|---|---:|---:|---:|---:|---:|---:|
| mE5-large | 38.64 | **40.78** | 31.38 | **33.06** | 34.75 | **42.41** |
| ColBERT-X (PLAID-X) | 49.41 | **50.59** | 44.91 | **49.06** | 47.95 | **50.43** |

These are the scores reported in the paper. This repository is a clean implementation of the method with the
paper's hyperparameters, not the code that produced the tables, so retrained checkpoints can score differently.

## Installation

```bash
pip install torch transformers==4.57.6 safetensors numpy pandas pyarrow huggingface_hub
pip install pylate==1.6.0                                   # only for LateOn
pip install awesome-align jieba fugashi unidic-lite         # only to build the training queries
```

The third line can live in a separate environment: `scripts/build_mixed_queries.py` only needs `torch` and
`transformers` when it translates queries with NLLB. A GPU is recommended for training and indexing.

## Data

| Resource | Used for | Source |
|---|---|---|
| MUSE dictionaries | candidate translations | [facebookresearch/MUSE](https://github.com/facebookresearch/MUSE) |
| mMARCO | parallel queries, English passages | [unicamp-dl/mmarco](https://huggingface.co/datasets/unicamp-dl/mmarco) |
| MS MARCO qrels | training labels | [qrels.train.tsv](https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.train.tsv) |
| neuMARCO | Chinese, Persian and Russian training passages | [neuclir/neumarco](https://huggingface.co/datasets/neuclir/neumarco) |
| CSR-L | evaluation, Zh and Ja | [UTokyo-Yokoya-Lab](https://huggingface.co/UTokyo-Yokoya-Lab) (six `*-CSR-L` datasets) |
| MiLQ | evaluation, Zh, Fa, Ru | not distributed here; see the [original paper](https://aclanthology.org/2025.emnlp-main.1153/) |

Each resource keeps its own licence. The commands below assume this layout:

```bash
mkdir -p data/muse data/marco
for pair in zh-en ja-en en-zh en-fa en-ru; do
  wget -P data/muse https://dl.fbaipublicfiles.com/arrival/dictionaries/$pair.0-5000.txt
done
wget -P data/marco https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.train.tsv
hf download unicamp-dl/mmarco --repo-type dataset --local-dir data/mmarco \
  data/triples.train.ids.small.tsv data/google/collections/english_collection.tsv \
  data/google/queries/train/{english,chinese,japanese,russian}_queries.train.tsv
for name in HumanEvalRetrieval trec-covid webis-touche2020-v3 \
            core17-instructions-mteb news21-instructions-mteb robust04-instructions-mteb; do
  hf download UTokyo-Yokoya-Lab/$name-CSR-L --repo-type dataset --local-dir data/csrl/$name-CSR-L
done
```

## Bilingual lexicon

The lexicon maps a surface form of the switched language to its candidates in the query's native language. It is
built inside `scripts/train.py` and stored in the checkpoint, so evaluation needs no dictionary file.

- **MUSE entries.** Every source word of `<switched>-<native>.0-5000.txt` (5,000 for Chinese): `zh-en` and `ja-en` for CSR-L,
  `en-zh`, `en-fa` and `en-ru` for MiLQ.
- **Alignment entries.** Word pairs that Awesome-Align finds in the parallel training queries. A pair needs a count
  of at least 3 and at least 10% of the alignments of its entry; one-character words need 20 and 30%.
  Aligned candidates come first, ranked by count, and MUSE candidates follow.
- **No overlap with the training queries.** Alignments of the queries used for training, selector fitting and
  calibration are left out.
- **Size.** The Chinese-English lexicon of the paper has 19,922 entries: 5,000 from MUSE and 14,922 from alignments.
  `train.py` prints the size of yours, which depends on the alignments.
- **Look-up.** At most 5 candidates per entry; the first 3 own slots in the latent encoder. An English word without
  an entry takes the candidates of its stem. A span without candidates keeps its original form, except that spans
  made only of Chinese function characters are removed from the rewrites.

The selector is fitted with the full lexicon and with 35% of its entries removed, so that it also sees queries with
poor coverage.

## Building the training queries

`scripts/build_mixed_queries.py` aligns each English MS MARCO query with its translation using Awesome-Align and
replaces aligned words. Chinese and Japanese switch every aligned word with probability 0.5. Russian and Persian
switch 70-80% of the English words, in up to four versions per query. Persian has no mMARCO queries, so they are
translated with NLLB-200 first.

```bash
Q=data/mmarco/data/google/queries/train
T=data/mmarco/data/triples.train.ids.small.tsv

python scripts/build_mixed_queries.py --lang zh --english $Q/english_queries.train.tsv \
  --target $Q/chinese_queries.train.tsv --labelled $T \
  --aligner google-bert/bert-base-multilingual-cased --output data/mixed_zh/queries.jsonl

python scripts/build_mixed_queries.py --lang fa --english $Q/english_queries.train.tsv \
  --nllb facebook/nllb-200-distilled-600M --labelled $T \
  --aligner google-bert/bert-base-multilingual-cased --output data/mixed_fa/queries.jsonl
```

Use `japanese_queries.train.tsv` with `--lang ja` and `russian_queries.train.tsv` with `--lang ru`. Give each
language its own output folder, because the alignment files are written next to the output.

From these rows, training derives four variants per source query: the word-level query, queries with one or two
switched terms, one distractor with an unrelated word, and dictionary substitutions where fewer are available.
A SHA-256 hash of the query id sends each source query, with all its variants, to one split: 67% for the latent
encoder and SlotBridge, 25% for the selector, 8% for calibration.

## Training

```bash
# CSR-L: English queries with Chinese spans
python scripts/train.py --retriever me5 --lang zh --dictionary data/muse/zh-en.0-5000.txt \
  --mixed-queries data/mixed_zh/queries.jsonl --qrels data/marco/qrels.train.tsv \
  --passages data/mmarco/data/google/collections/english_collection.tsv --output runs/me5_zh.pt

# MiLQ: Russian queries with English spans, one model per language
python scripts/train.py --retriever me5 --lang ru --direction english-in-native \
  --dictionary data/muse/en-ru.0-5000.txt --mixed-queries data/mixed_ru/queries.jsonl \
  --qrels data/marco/qrels.train.tsv --passages <Russian neuMARCO passages, TSV> --output runs/me5_ru.pt
```

One run trains the latent encoder, then SlotBridge with it, then fits and calibrates the selector. The checkpoint
holds the trained modules, the lexicon and the selector, and refers to the frozen retriever by name.

| Group | Setting | Value |
|---|---|---|
| Latent encoder | width, blocks, heads | 192, 2, 4 |
| SlotBridge | layers; heads; initial gate | ⌊L/3⌋ and ⌊2L/3⌋; 4; 0.5 |
| Training | data | 5,000 queries × 4 variants |
| | optimiser | AdamW, learning rate 2e-4 |
| | batch; steps (stage 1 + stage 2) | 8; 800 + 4,000 |
| | loss weights (con, unc, lang, util, kd, ce) | 1, 0.3, 0.5, 0.5, 1, 0.5 |
| | temperature | 0.2 |
| Selector | mixtures | 15 (grid step 1/4) |
| | network | 8 MLPs, 2 × 64, GELU |
| | optimiser; objective | AdamW, 3e-3; smooth L1, λ = 1 |

`latch/config.py` holds these and the remaining settings. Each one is also a flag of `train.py`, for example
`--tau 0.1 --batch-size 16`.

### Retrievers

| `--retriever` | Checkpoint | Type |
|---|---|---|
| `me5` | [intfloat/multilingual-e5-large](https://huggingface.co/intfloat/multilingual-e5-large) | single-vector |
| `e5` | [intfloat/e5-large-v2](https://huggingface.co/intfloat/e5-large-v2) | single-vector |
| `minilm` | [sentence-transformers/all-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2) | single-vector |
| `colbertx` | [hltcoe/plaidx-large-eng-tdist-mt5xxl-engeng](https://huggingface.co/hltcoe/plaidx-large-eng-tdist-mt5xxl-engeng) | multi-vector |
| `translate-distill-zh` | [hltcoe/plaidx-large-zho-tdist-mt5xxl-engzho](https://huggingface.co/hltcoe/plaidx-large-zho-tdist-mt5xxl-engzho) | multi-vector |
| `mixed-distill-zh` | [jonghwi/ColBERT-XLMR-Mixed-Distill-enzh-zh](https://huggingface.co/jonghwi/ColBERT-XLMR-Mixed-Distill-enzh-zh) | multi-vector |
| `translate-distill-ja`, `mixed-distill-ja` | local checkpoint, given with `--model` | multi-vector |
| `colbert-xm` | [antoinelouis/colbert-xm](https://huggingface.co/antoinelouis/colbert-xm) | multi-vector |
| `lateon` | [lightonai/LateOn](https://huggingface.co/lightonai/LateOn) | multi-vector |

`--model` replaces the checkpoint of any entry, for example with a fine-tuned retriever.

## Evaluation

```bash
# nDCG@10
python scripts/evaluate.py --checkpoint runs/me5_zh.pt --benchmark csrl --lang zh \
  --data data/csrl/HumanEvalRetrieval-CSR-L data/csrl/trec-covid-CSR-L data/csrl/webis-touche2020-v3-CSR-L

# p-MRR
python scripts/evaluate.py --checkpoint runs/me5_zh.pt --benchmark followir --lang zh \
  --data data/csrl/core17-instructions-mteb-CSR-L data/csrl/news21-instructions-mteb-CSR-L \
         data/csrl/robust04-instructions-mteb-CSR-L

# nDCG@20
python scripts/evaluate.py --checkpoint runs/me5_ru.pt --benchmark milq \
  --titles <titles> --descriptions <descriptions> --passages <documents> --qrels <qrels>
```

The script prints one score per dataset and their mean. `--raw` scores the frozen retriever alone.
`--save-runs DIR` writes every ranking as `{query: {document: score}}`, the format of `pytrec_eval` and
[MTEB](https://github.com/embeddings-benchmark/mteb).

- **nDCG@k** follows `trec_eval`: linear gains and an ideal ranking over all judged documents.
- **p-MRR** follows FollowIR as implemented in MTEB. Each query re-ranks its supplied candidates twice, with the
  original and with the changed instruction. The score is averaged over the documents whose relevance changed, then
  over topics; it is positive when they move down. The encoder reads `Instruct: {instruction}\nQuery: {query}`.
- **MiLQ** is scored on every judged document plus 20,000 random documents of its collection; `--n-random -1`
  searches the full collection. Please obtain the benchmark through its
  [original paper](https://aclanthology.org/2025.emnlp-main.1153/).

### Use on your own documents

```python
from latch.search import LatchSearcher

searcher = LatchSearcher.load('runs/me5_zh.pt')
index = searcher.model.retriever.build_index([('d1', 'Hypertension and COVID-19 outcomes ...'),
                                              ('d2', 'Dietary advice for diabetes ...')])
searcher.rank(['COVID-19 complications associated with 高血压'], index, depth=10)
# one {document id: score} per query, best first
```

## Repository structure

```
latch/
  config.py       hyperparameters and supported retrievers
  lexicon.py      bilingual lexicon, segmentation, rank prior
  spans.py        switched spans and their token positions
  retrievers.py   frozen single-vector, ColBERT-X and LateOn encoders
  index.py        exact document index
  latent.py       role-masked latent encoder and its heads
  slotbridge.py   gated cross-attention into the frozen encoder
  views.py        raw, translated and masked views; selector context
  data.py         training variants, splits, passages
  losses.py       objectives of both stages
  training.py     two-stage training
  selector.py     mixtures, reward, MLP ensemble, calibration
  search.py       ranking with the selected mixture; checkpoints
  evaluation.py   nDCG, p-MRR and benchmark readers
scripts/
  build_mixed_queries.py   code-switched training queries
  train.py                 training
  evaluate.py              CSR-L, FollowIR and MiLQ
```

## Citation

```bibtex
@misc{latch,
  title  = {{LATCH}: Context-Conditioned Query Adaptation for Frozen Code-Switched Retrieval},
  author = {Anonymous},
  note   = {Under review}
}
```
