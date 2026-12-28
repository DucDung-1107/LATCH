"""The raw, translated and masked view of a query, and the context the selector reads."""
import re
from collections import defaultdict
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .latent import LatentReader, latent_inputs
from .lexicon import Direction
from .slotbridge import SlotBridge, SlotBuilder
from .spans import SWITCHED, parse_query

VIEWS = ('raw', 'trans', 'mask')


@dataclass
class QueryViews:
    """Views as (vectors, weights) pairs that `DocIndex.score` consumes."""
    parsed: object
    raw: torch.Tensor                               # Q^raw [n, dim]
    rewrites: list = field(default_factory=list)    # K tensors E(q^(r))
    t: torch.Tensor = None                          # rewrite weights t_r
    mask: torch.Tensor = None                       # Q^mask
    context: torch.Tensor = None                    # phi(q)

    def has(self, view):
        """A view that cannot be built (no covered span) falls back to raw."""
        return view == 'raw' or (view == 'trans' and bool(self.rewrites)) or (view == 'mask' and self.mask is not None)

    def tokens(self, view):
        if view == 'trans' and self.rewrites:       # S_trans = sum_r t_r S_r as one weighted token set
            lengths = torch.tensor([len(v) for v in self.rewrites], device=self.t.device)
            return torch.cat(self.rewrites), torch.repeat_interleave(self.t, lengths)
        v = self.mask if view == 'mask' and self.mask is not None else self.raw
        return v, v.new_ones(len(v))

    def score(self, view, index, docs=None):
        return index.score(*self.tokens(view), docs)

    def search(self, view, index):
        return index.search(*(x.detach() for x in self.tokens(view)))

    def mixture_tokens(self, weights):
        """Single-pass scoring: the view weights folded into the query token weights."""
        parts = [(v, w * a) for (v, w), a in zip(map(self.tokens, VIEWS), weights) if a > 0]
        return torch.cat([v for v, _ in parts]), torch.cat([w for _, w in parts])


@dataclass
class Reading:
    """The first encoder pass and what the latent encoder makes of it."""
    texts: list
    features: dict
    encoded: object
    parsed: list
    inputs: object
    latents: object


class Latch(nn.Module):
    """Trainable part of LATCH around a frozen retriever."""

    def __init__(self, retriever, lexicon, cfg):
        super().__init__()
        self.retriever, self.lexicon, self.cfg = retriever, lexicon, cfg
        D = retriever.width
        self.reader = LatentReader(D, retriever.dim, cfg)
        self.slots = SlotBuilder(D, cfg.d_z)
        self.bridges = nn.ModuleList(SlotBridge(D, cfg.d_z, cfg.bridge_heads, cfg.gate_init, cfg.out_init_std)
                                     for _ in retriever.bridge_layers)

    # ---- reading ----
    def read(self, texts, lexicon=None):
        cfg, r = self.cfg, self.retriever
        features = r.tokenize(texts)
        encoded, states = r.encode_with_layer(features, r.bridge_layers[1])
        parsed = []
        for b, text in enumerate(texts):
            positions = encoded.rows[b].nonzero().squeeze(-1)
            offsets = r.offsets(text, features['input_ids'][b].tolist())
            parsed.append(parse_query(text, positions.tolist(), [offsets[i] for i in positions.tolist()],
                                      lexicon or self.lexicon, cfg.max_spans, cfg.n_candidates))
        inputs = latent_inputs(parsed, states, encoded.rows, r.candidate_memory, cfg.max_spans, cfg.n_candidates)
        return Reading(texts, features, encoded, parsed, inputs, self.reader(inputs))

    # ---- translated view ----
    def _choices(self, parsed, alpha):
        """kappa_j(r) (0-based) for every covered span and rewrite."""
        table, slot = {}, 0
        for span in parsed.spans:
            if not span.covered:
                continue
            available = span.n_slots or len(span.candidates)
            row = [min(r, available - 1) for r in range(self.cfg.n_rewrites)]
            if span.n_slots:
                if self.retriever.spec.posterior_first:
                    row[0] = int(alpha[slot, :span.n_slots].argmax())
                slot += 1
            table[span.start] = row
        return table

    def _rewrite(self, parsed, choices, r):
        """q^(r): covered spans replaced by their candidate, uncovered particles deleted, the rest kept."""
        text, particles = parsed.text, {s.start for s in parsed.particles}
        for span in reversed(parsed.spans):
            if span.covered:
                new = span.candidates[choices[span.start][r]]
            elif span.start in particles:
                new = ''
            else:
                continue
            text = f'{text[:span.start]} {new} {text[span.end:]}'
        text = re.sub(r'\s+', ' ', text).strip()
        if self.lexicon.direction is Direction.ENGLISH:     # no spaces inside Chinese text or before punctuation
            text = re.sub(r'(?<=[\u3040-\u9fff]) (?=[\u3040-\u9fff])', '', text)
            text = re.sub(r'(?<=\S) (?=[?!.,;:)\]»”؟،؛])', '', text)
        return text

    def _translated(self, reading):
        """{query: (rewrites, t)} with U_r = prod_j alpha_{j, kappa_j(r)} over spans with slots, t_r = U_r / sum U."""
        jobs, weights = [], {}
        for b, parsed in enumerate(reading.parsed):
            if not any(s.covered for s in parsed.spans) and not parsed.particles:
                continue
            alpha = reading.latents.alpha[b]
            choices = self._choices(parsed, alpha.detach())
            jobs += [(b, self._rewrite(parsed, choices, r)) for r in range(self.cfg.n_rewrites)]
            log_u = [sum((alpha[j, choices[s.start][r]].clamp_min(1e-9).log()
                          for j, s in enumerate(parsed.slot_spans)), alpha.new_zeros(()))
                     for r in range(self.cfg.n_rewrites)]
            weights[b] = torch.softmax(torch.stack(log_u), 0)
        out = defaultdict(list)
        if jobs:
            with torch.no_grad():
                encoded = self.retriever.encode(self.retriever.tokenize([t for _, t in jobs]))
            for i, (b, _) in enumerate(jobs):
                out[b].append(encoded.view(i))
        return {b: (out[b], weights[b]) for b in weights}

    # ---- masked view ----
    def _masked(self, reading):
        """{query: Q^mask}: each span with slots becomes one mask token, its other tokens and uncovered particles are
        hidden, and SlotBridge adds the candidate slots at one third and two thirds of the depth."""
        ids = [b for b, p in enumerate(reading.parsed) if p.slot_spans]
        if not ids:
            return {}
        r = self.retriever
        features = {k: v[ids].clone() for k, v in reading.features.items()}
        rows, blanks = [], []
        for i, b in enumerate(ids):
            parsed = reading.parsed[b]
            hidden = [t for s in parsed.slot_spans for t in s.tokens[1:]]
            hidden += [t for s in parsed.particles for t in s.tokens]
            if hidden:
                features['attention_mask'][i, hidden] = 0
            rows += [i] * len(parsed.slot_spans)
            blanks += [s.tokens[0] for s in parsed.slot_spans]
        features['attention_mask'][rows, blanks] = 1        # a sub-word shared with a hidden span stays visible
        mask_vector = r.embeddings.weight[r.tokenizer.mask_token_id]

        def blank(embedded):
            embedded = embedded.clone()
            embedded[rows, blanks] = mask_vector.to(embedded.dtype)
            return embedded

        slots, bias = self.slots(reading.inputs, reading.latents)
        slots, bias = slots[ids], bias[ids]
        layers = {layer: (lambda h, bridge=bridge: bridge(h, slots, bias))
                  for layer, bridge in zip(r.bridge_layers, self.bridges)}
        with r.edited(embed=blank, layers=layers):
            encoded = r.encode(features)
        return {b: encoded.view(i) for i, b in enumerate(ids)}

    # ---- selector context ----
    def _context(self, views, latents, b):
        """phi(q) in R^10: six read-outs of the latent state and four of the views."""
        parsed, spans = views.parsed, views.parsed.slot_spans
        n = len(spans)
        coverage = sum(s.covered for s in parsed.spans) / max(len(parsed.spans), 1)
        foreign = sum(t == SWITCHED for t in parsed.types) / max(len(parsed.types), 1)
        prior = views.raw.new_tensor([s.prior + [0.0] * (self.cfg.n_candidates - s.n_slots) for s in spans])
        entropy = -(prior * prior.clamp_min(1e-9).log()).sum(-1).mean() if n else views.raw.new_zeros(())
        uncertainty = latents.u[b, :n].mean() if n else views.raw.new_zeros(())
        gap = torch.tanh(latents.language[b, 0] - latents.language[b, 2])

        pooled = lambda v: F.normalize(v.mean(0), dim=-1)
        raw = pooled(views.raw)
        hypotheses = torch.stack([pooled(v) for v in views.rewrites]) if views.rewrites else raw[None]
        trans = F.normalize(views.t @ hypotheses, dim=-1) if views.rewrites else raw
        mask = pooled(views.mask) if views.mask is not None else raw
        return torch.stack([raw.new_tensor(coverage), raw.new_tensor(foreign), entropy, uncertainty, gap,
                            latents.utility[b], raw @ trans, raw @ mask, trans @ mask,
                            (hypotheses @ hypotheses.T).min()]).detach()

    def views(self, reading):
        translated, masked, out = self._translated(reading), self._masked(reading), []
        for b, parsed in enumerate(reading.parsed):
            rewrites, t = translated.get(b, ([], None))
            v = QueryViews(parsed, reading.encoded.view(b), rewrites, t, masked.get(b))
            v.context = self._context(v, reading.latents, b)
            out.append(v)
        return out

    def forward(self, texts, lexicon=None):
        reading = self.read(texts, lexicon)
        return reading, self.views(reading)
