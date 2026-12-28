"""Settings of the released configuration and the retrievers it runs on."""
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class LatchConfig:
    # ---- spans and candidates ----
    lexicon_cap: int = 5            # dictionary candidates kept per entry
    n_candidates: int = 3           # candidates per span that own a slot
    n_rewrites: int = 3             # K, whole-query rewrites of the translated view
    max_spans: int = 4              # spans per query that own slots (covered spans first)

    # ---- latent encoder ----
    d_z: int = 192
    n_blocks: int = 2
    n_heads: int = 4

    # ---- SlotBridge (layers floor(L/3) and floor(2L/3)) ----
    bridge_heads: int = 4
    gate_init: float = 0.5
    out_init_std: float = 0.02

    # ---- training data ----
    n_queries: int = 5000
    n_variants: int = 4
    n_train_docs: int = 20000
    selector_share: float = 0.25    # selector-fitting split
    calibration_share: float = 0.08
    lexicon_dropout: float = 0.35   # share of entries removed in the second lexicon condition

    # ---- optimisation ----
    lr: float = 2e-4
    batch_size: int = 8             # source queries per step
    variants_per_query: int = 2     # switched variants of each source query per step
    stage1_steps: int = 800
    stage2_steps: int = 4000
    warmup_share: float = 0.05
    min_lr_share: float = 0.1
    grad_clip: float = 1.0
    ema_decay: float = 0.999        # stage 2

    # ---- objectives: nu_con, nu_unc, nu_lang, nu_util, nu_kd, nu_ce ----
    w_con: float = 1.0
    w_unc: float = 0.3
    w_lang: float = 0.5
    w_util: float = 0.5
    w_kd: float = 1.0
    w_ce: float = 0.5
    tau: float = 0.2                # tau_s, student and teacher
    pool_depth: int = 100           # top documents per scorer in the pool P
    n_negatives: int = 16           # sampled negatives in the pool P
    lang_sample_docs: int = 2000    # documents behind the token-match statistics

    # ---- selector ----
    grid_steps: int = 4             # simplex step 1/4 -> 15 mixtures
    risk: float = 1.0               # lambda
    standardise_depth: int = 100
    record_depth: int = 300         # documents cached per view for the reward
    members: int = 8
    hidden: int = 64
    selector_lr: float = 3e-3
    selector_weight_decay: float = 1e-2
    selector_dropout: float = 0.1
    selector_epochs: int = 300
    selector_batch: int = 256
    selector_patience: int = 25
    huber_beta: float = 0.05
    context_margin: float = 0.01    # nDCG@10 the context must add over one global mixture

    seed: int = 42

    def to_dict(self):
        return asdict(self)


@dataclass
class RetrieverSpec:
    name: str
    kind: str                       # 'dense' | 'colbertx' | 'lateon'
    model: str                      # hub id or local directory
    query_length: int
    doc_length: int
    long_query_length: int          # queries that carry an instruction (FollowIR)
    query_prefix: str = ''
    doc_prefix: str = ''
    single_pass: bool = False       # fold the mixture into the query token weights
    posterior_first: bool = False   # first rewrite takes the most probable candidate
    doc_model: Optional[str] = None  # separate document tower, if the retriever has one
    marker: str = 'placeholder'     # colbertx: 'placeholder' or 'insert'
    windows: Optional[tuple] = None  # colbertx: (content tokens, stride) of the passages


def _colbertx(name, model, **kw):
    base = dict(query_length=64, doc_length=180, long_query_length=256, windows=(172, 90))
    base.update(kw)
    return RetrieverSpec(name=name, kind='colbertx', model=model, **base)


RETRIEVERS = {s.name: s for s in [
    RetrieverSpec('me5', 'dense', 'intfloat/multilingual-e5-large', 256, 512, 512,
                  'query: ', 'passage: ', posterior_first=True),
    RetrieverSpec('e5', 'dense', 'intfloat/e5-large-v2', 256, 512, 512,
                  'query: ', 'passage: ', posterior_first=True),
    RetrieverSpec('minilm', 'dense', 'sentence-transformers/all-MiniLM-L12-v2', 256, 256, 256,
                  posterior_first=True),
    _colbertx('colbertx', 'hltcoe/plaidx-large-eng-tdist-mt5xxl-engeng'),
    _colbertx('translate-distill-zh', 'hltcoe/plaidx-large-zho-tdist-mt5xxl-engzho'),
    _colbertx('mixed-distill-zh', 'jonghwi/ColBERT-XLMR-Mixed-Distill-enzh-zh'),
    # local checkpoint directories (pass --model with their location)
    _colbertx('translate-distill-ja', 'plaidx-large-jpn-tdist-mt5xxl-engjpn'),
    _colbertx('mixed-distill-ja', 'ColBERT-XLMR-Mixed-Distill-enja-ja'),
    _colbertx('colbert-xm', 'antoinelouis/colbert-xm', doc_length=256, windows=(248, 124), marker='insert'),
    RetrieverSpec('lateon', 'lateon', 'lightonai/LateOn', 32, 300, 256, single_pass=True),
]}
