"""Two-stage training of the latent encoder and SlotBridge on a frozen retriever."""
import math
import random
from dataclasses import dataclass

import torch

from .data import split_of
from .index import top_documents
from .losses import stage1_losses, stage2_losses, weighted_sum


@dataclass
class Twin:
    """The native twin of a source query as the frozen retriever encodes it."""
    view: torch.Tensor              # E(q^nat)
    vectors: torch.Tensor           # its token vectors
    offsets: list                   # their character offsets
    top: torch.Tensor               # top documents of the teacher
    positive: int                   # position of the judged passage


class World:
    """Training collection, native twins and splits."""

    def __init__(self, retriever, examples, docs, cfg, batch_size=32):
        self.examples, self.cfg = examples, cfg
        if hasattr(retriever, 'fit_center'):
            retriever.fit_center([e.native for e in examples])
        self.index = retriever.build_index(docs)
        generator = torch.Generator().manual_seed(cfg.seed)
        self.sample = torch.randperm(len(self.index), generator=generator)[:cfg.lang_sample_docs].sort().values
        self.splits = {'train': [], 'selector': [], 'calibration': []}
        for i, e in enumerate(examples):
            self.splits[split_of(e.qid, cfg)].append(i)
        self.twins = []
        for s in range(0, len(examples), batch_size):
            batch = examples[s:s + batch_size]
            features = retriever.tokenize([e.native for e in batch])
            with torch.no_grad():
                encoded = retriever.encode(features)
            for b, e in enumerate(batch):
                rows = encoded.rows[b].nonzero().squeeze(-1)
                offsets = retriever.offsets(e.native, features['input_ids'][b].tolist())
                view = encoded.view(b)
                self.twins.append(Twin(view, encoded.vectors[b, rows], [offsets[i] for i in rows.tolist()],
                                       top_documents(self.index.search(view), cfg.pool_depth).cpu(),
                                       self.index.position[e.positive]))


def training_step(model, world, stage, rng):
    """`batch_size` source queries with `variants_per_query` switched variants each."""
    cfg, losses = model.cfg, []
    ids = [rng.choice(world.splits['train']) for _ in range(cfg.batch_size)]
    draws = [rng.sample(world.examples[i].variants, min(cfg.variants_per_query, len(world.examples[i].variants)))
             for i in ids]
    for v in range(cfg.variants_per_query):
        variants = [d[v % len(d)] for d in draws]
        twins = [world.twins[i] for i in ids]
        reading = model.read([x.text for x in variants])
        part = stage1_losses(reading, variants, twins, world.index, world.sample)
        if stage == 2:
            part.update(stage2_losses(model.views(reading), reading.latents, twins, world.index, cfg, rng))
        losses.append(part)
    return {k: sum(p[k] for p in losses) / len(losses) for k in losses[0]}


def run_stage(model, world, stage, log_every=100):
    cfg = model.cfg
    steps = cfg.stage1_steps if stage == 1 else cfg.stage2_steps
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(parameters, lr=cfg.lr, weight_decay=0.0)
    warmup = max(1, round(cfg.warmup_share * steps))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min(
        (s + 1) / warmup, cfg.min_lr_share + (1 - cfg.min_lr_share) * 0.5 * (1 + math.cos(math.pi * s / steps))))
    rng = random.Random(cfg.seed + stage)
    average = {k: v.detach().clone() for k, v in model.state_dict().items()} if stage == 2 else None
    model.train()
    for step in range(steps):
        losses = training_step(model, world, stage, rng)
        loss = weighted_sum(losses, cfg)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, cfg.grad_clip)
        optimiser.step()
        schedule.step()
        if average is not None:
            decay = min(cfg.ema_decay, (1 + step) / (10 + step))
            for k, v in model.state_dict().items():
                average[k].lerp_(v.detach(), 1 - decay)
        if step % log_every == 0 or step == steps - 1:
            print(f'stage {stage} step {step}: ' + ' '.join(f'{k}={float(v):.4f}' for k, v in losses.items()),
                  flush=True)
    if average is not None:
        model.load_state_dict(average)
    model.eval()


def train(model, world):
    torch.manual_seed(model.cfg.seed)
    run_stage(model, world, 1)
    run_stage(model, world, 2)
    return model
