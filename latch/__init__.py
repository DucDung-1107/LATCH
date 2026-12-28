"""LATCH: query-side adaptation of a frozen retriever for code-switched queries.

Modules, in the order in which a query passes through them:

    config      settings of the released configuration and the supported retrievers
    lexicon     bilingual lexicon, forward maximum matching, rank prior
    spans       switched spans of a query and their token positions
    retrievers  frozen query/document encoders (single-vector, ColBERT-X, LateOn)
    index       exact document index
    latent      role-masked latent encoder, candidate distribution, read-out heads
    slotbridge  gated cross-attention from the slots into the frozen encoder
    views       raw, translated and masked view of a query; selector context
    data        switched training queries, splits, training collection
    losses      stage-1 and stage-2 objectives
    training    two-stage training
    selector    mixtures, reward and the MLP ensemble
    search      ranking with the selected mixture
    evaluation  nDCG@k, p-MRR and the benchmark readers

Requires: torch, transformers, safetensors, numpy, pandas, pyarrow; pylate for LateOn;
awesome-align, jieba, fugashi and unidic-lite only to build the training queries.
"""
