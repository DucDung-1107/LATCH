"""Learning which mixture of the views ranks best for a query, from retrieval reward."""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .evaluation import ndcg_of_gains
from .views import VIEWS

RAW = 0                             # mixture 0 is the raw query


def mixtures(steps=4):
    """All (w_raw, w_trans, w_mask) on the simplex in steps of 1/steps, raw first."""
    grid = [(i / steps, j / steps, (steps - i - j) / steps)
            for i in range(steps, -1, -1) for j in range(steps - i, -1, -1)]
    return torch.tensor(grid)


def standardise(scores, depth=100):
    """Scores standardised by the mean and deviation of the view's own top documents (last dimension)."""
    top = scores.topk(min(depth, scores.shape[-1]), dim=-1).values
    return (scores - top.mean(-1, keepdim=True)) / (top.std(-1, keepdim=True) + 1e-6)


def mixture_scores(view_scores, weights, cfg, single_pass):
    """S_a for view scores [3, docs] and mixtures [A, 3]."""
    scores = view_scores if single_pass else standardise(view_scores, cfg.standardise_depth)
    return weights.to(scores) @ scores


@dataclass
class Record:
    """One switched query of the selector or calibration split."""
    context: np.ndarray             # phi(q)
    ndcg: np.ndarray                # nDCG@10 of every mixture

    def rewards(self, risk):
        """rho_a = Delta_a - lambda max(-Delta_a, 0), Delta_a the gain over raw."""
        gain = self.ndcg - self.ndcg[RAW]
        return gain - risk * np.maximum(-gain, 0.0)


@torch.no_grad()
def collect_records(model, world, split, styles=('word', 'term'), batch_size=8):
    """Both switching styles, each with the full lexicon and with 35% of its entries removed."""
    cfg, records = model.cfg, []
    weights, single_pass = mixtures(cfg.grid_steps), model.retriever.spec.single_pass
    model.eval()
    for lexicon in (model.lexicon, model.lexicon.drop(cfg.lexicon_dropout, cfg.seed)):
        for style in styles:
            items = [(i, world.examples[i].style(style)) for i in world.splits[split]]
            items = [(i, v.text) for i, v in items if v is not None]
            for s in range(0, len(items), batch_size):
                batch = items[s:s + batch_size]
                _, views = model([t for _, t in batch], lexicon)
                for (i, _), v in zip(batch, views):
                    if v.parsed.spans:
                        records.append(_record(v, world, world.twins[i].positive, weights, cfg, single_pass))
    return records


def _record(views, world, positive, weights, cfg, single_pass):
    scores = torch.stack([views.search(name, world.index) for name in VIEWS])
    pool = torch.unique(scores.topk(min(cfg.record_depth, scores.shape[1]), dim=1).indices)
    fused = mixture_scores(scores[:, pool], weights, cfg, single_pass)
    top = pool[fused.topk(min(10, len(pool)), dim=1).indices]
    gains = (top == positive).float().cpu().numpy()
    return Record(views.context.float().cpu().numpy(), np.array([ndcg_of_gains(g, [1.0], 10) for g in gains]))


class Selector:
    """Bootstrap ensemble of MLPs that regresses the reward of every mixture on the context.
    The reward of raw is 0 by definition, so the networks predict the other mixtures."""

    def __init__(self, cfg):
        self.cfg, self.mixtures = cfg, mixtures(cfg.grid_steps)
        self.networks, self.mean, self.scale = [], None, None
        self.global_mixture, self.use_context = RAW, True

    def _network(self, n_in):
        c = self.cfg
        return nn.Sequential(nn.Linear(n_in, c.hidden), nn.GELU(), nn.Dropout(c.selector_dropout),
                             nn.Linear(c.hidden, c.hidden), nn.GELU(), nn.Dropout(c.selector_dropout),
                             nn.Linear(c.hidden, len(self.mixtures) - 1))

    def _standardise(self, contexts):
        return ((torch.as_tensor(contexts, dtype=torch.float32) - self.mean) / self.scale).clamp(-8, 8)

    def fit(self, records):
        c = self.cfg
        X = torch.tensor(np.stack([r.context for r in records]), dtype=torch.float32)
        Y = torch.tensor(np.stack([r.rewards(c.risk) for r in records]), dtype=torch.float32)
        self.global_mixture = int(Y.mean(0).argmax())
        self.mean, self.scale = X.mean(0), X.std(0, correction=0) + 1e-6
        X, Y, n = self._standardise(X), Y[:, 1:], len(records)
        self.networks = []
        for m in range(c.members):
            seed = c.seed * 1000 + m
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            drawn = rng.integers(0, n, n)
            held = np.setdiff1d(np.arange(n), drawn)            # out-of-bag queries
            network = self._network(X.shape[1])
            with torch.no_grad():                               # start at the mean reward of every mixture
                network[-1].weight.mul_(0.1)
                network[-1].bias.copy_(Y.mean(0))
            optimiser = torch.optim.AdamW(network.parameters(), lr=c.selector_lr,
                                          weight_decay=c.selector_weight_decay)
            best, state, waited = float('inf'), None, 0
            for _ in range(c.selector_epochs):
                network.train()
                order = torch.as_tensor(drawn)[torch.randperm(n)]
                for s in range(0, n, c.selector_batch):
                    ids = order[s:s + c.selector_batch]
                    loss = F.smooth_l1_loss(network(X[ids]), Y[ids], beta=c.huber_beta)
                    optimiser.zero_grad()
                    loss.backward()
                    optimiser.step()
                network.eval()
                with torch.no_grad():
                    error = float(F.mse_loss(network(X[held]), Y[held]))
                if error < best - 1e-7:
                    best, waited = error, 0
                    state = {k: v.clone() for k, v in network.state_dict().items()}
                else:
                    waited += 1
                    if waited >= c.selector_patience:
                        break
            network.load_state_dict(state)
            self.networks.append(network.eval())
        return self

    def calibrate(self, records):
        """Condition on the context only if that beats the best global mixture by more than the margin."""
        ndcg = np.stack([r.ndcg for r in records])
        self.use_context = True
        chosen = self.choose(np.stack([r.context for r in records])).numpy()
        by_context, by_global = ndcg[np.arange(len(ndcg)), chosen].mean(), ndcg[:, self.global_mixture].mean()
        self.use_context = bool(by_context > by_global + self.cfg.context_margin)
        return {'raw': float(ndcg[:, RAW].mean()), 'context': float(by_context), 'global': float(by_global),
                'use_context': self.use_context}

    @torch.no_grad()
    def predict(self, contexts):
        """(mean, dispersion) of the predicted reward of every mixture; the dispersion is a diagnostic."""
        x = self._standardise(contexts)
        out = torch.stack([network(x) for network in self.networks])
        return tuple(F.pad(t, (1, 0)) for t in (out.mean(0), out.std(0, correction=0)))

    def choose(self, contexts):
        """a*(q) = argmax_a of the mean predicted reward, as mixture ids."""
        if not self.use_context:
            return torch.full((len(contexts),), self.global_mixture)
        return self.predict(contexts)[0].argmax(1)

    def state_dict(self):
        return {'networks': [n.state_dict() for n in self.networks], 'mean': self.mean, 'scale': self.scale,
                'global_mixture': self.global_mixture, 'use_context': self.use_context}

    def load_state_dict(self, state):
        self.mean, self.scale = state['mean'], state['scale']
        self.global_mixture, self.use_context = state['global_mixture'], state['use_context']
        self.networks = []
        for weights in state['networks']:
            network = self._network(len(self.mean))
            network.load_state_dict(weights)
            self.networks.append(network.eval())
        return self
