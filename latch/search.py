"""LATCH inference: read the query, build the views, select a mixture, rank the documents."""
from pathlib import Path

import torch

from .config import LatchConfig, RetrieverSpec
from .lexicon import Lexicon
from .retrievers import load_retriever
from .selector import RAW, Selector, mixture_scores
from .views import VIEWS, Latch


class LatchSearcher:
    def __init__(self, model, selector):
        self.model, self.selector = model.eval(), selector

    @torch.no_grad()
    def rank(self, texts, index, depth=1000, candidates=None, raw=False):
        """The top documents of every query as {document id: score}, best first.
        `candidates`: document ids to re-rank, per query; `raw`: the frozen retriever without LATCH."""
        _, views = self.model(list(texts))
        if raw:
            chosen = [RAW] * len(views)
        else:
            chosen = self.selector.choose(torch.stack([v.context for v in views]).cpu()).tolist()
        out = []
        for i, (v, a) in enumerate(zip(views, chosen)):
            docs = None if candidates is None else torch.tensor([index.position[d] for d in candidates[i]])
            scores = self.score(v, self.selector.mixtures[a].tolist(), index, docs)
            assert not scores.isnan().any(), f'NaN scores: {texts[i]}'
            top, ids = scores.topk(min(depth, len(scores))), index.doc_ids if docs is None else candidates[i]
            out.append({ids[j]: s for j, s in zip(top.indices.tolist(), top.values.tolist())})
        return out

    def score(self, views, weights, index, docs=None):
        """S_{a*}(q, d) of every document (or of `docs`)."""
        if self.model.retriever.spec.single_pass:
            return self._scores(index, *views.mixture_tokens(weights), docs)
        active = [(name, w) for name, w in zip(VIEWS, weights) if w > 0]
        scores = torch.stack([self._scores(index, *views.tokens(name), docs) for name, _ in active])
        return mixture_scores(scores, torch.tensor([[w for _, w in active]]), self.model.cfg, False)[0]

    @staticmethod
    def _scores(index, vectors, weights, docs):
        return index.search(vectors, weights) if docs is None else index.score(vectors, weights, docs)

    # ---- checkpoints ----
    def save(self, path):
        m = self.model
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({'config': m.cfg.to_dict(), 'spec': vars(m.retriever.spec), 'model': m.state_dict(),
                    'center': getattr(m.retriever, 'center', None), 'selector': self.selector.state_dict(),
                    'lexicon': (m.lexicon.entries, m.lexicon.direction.value, m.lexicon.lang)}, path)

    @classmethod
    def load(cls, path, device='cuda', model_path=None):
        state = torch.load(path, map_location='cpu', weights_only=True)
        cfg, spec = LatchConfig(**state['config']), RetrieverSpec(**state['spec'])
        spec.model = model_path or spec.model
        entries, direction, lang = state['lexicon']
        retriever = load_retriever(spec, device, (lang, 'en'))
        if state['center'] is not None:
            retriever.register_center(state['center'])
        model = Latch(retriever, Lexicon(entries, direction, lang, cfg.lexicon_cap), cfg).to(device)
        model.load_state_dict(state['model'])
        return cls(model, Selector(cfg).load_state_dict(state['selector']))
