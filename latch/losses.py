"""Stage-1 and stage-2 objectives."""
import math

import torch
import torch.nn.functional as F

from .spans import FRAME, SWITCHED, attach_native

# mean and scale that standardise the language target: (mean, scale) of the token-match scores of the frame and of
# the switched language, and the switched-token share
LANGUAGE_MEAN = (0.3, 0.1, 0.3, 0.1, 0.3)
LANGUAGE_SCALE = (0.1, 0.05, 0.1, 0.05, 0.5)


def language_target(encoded, parsed, b, index, sample):
    """Standardised t_lang and which of its entries exist."""
    vectors = encoded.vectors[b, parsed.positions]
    scores = index.match(vectors, sample)
    mean, scale = scores.mean(1), scores.std(1)
    types = torch.tensor(parsed.types, device=vectors.device)
    target, exists = vectors.new_zeros(5), vectors.new_zeros(5)
    for g, kind in enumerate((FRAME, SWITCHED)):
        rows = types == kind
        if rows.any():
            target[2 * g], target[2 * g + 1] = mean[rows].mean(), scale[rows].mean()
            exists[2 * g:2 * g + 2] = 1
    target[4], exists[4] = parsed.switched_share, 1
    return (target - target.new_tensor(LANGUAGE_MEAN)) / target.new_tensor(LANGUAGE_SCALE), exists


def stage1_losses(reading, variants, twins, index, sample):
    """L_con, L_unc averaged over the spans with an aligned native expression, L_lang over the queries."""
    lat, con, unc, lang = reading.latents, [], [], []
    for b, (parsed, variant, twin) in enumerate(zip(reading.parsed, variants, twins)):
        attach_native(parsed, variant.switched, twin.offsets)
        for j, span in enumerate(parsed.slot_spans):
            if not span.native_tokens:
                continue
            y = F.normalize(twin.vectors[span.native_tokens].mean(0), dim=-1)
            c = lat.p[b, j, :span.n_slots] @ y
            best = int(c.argmax())
            con.append((1 - c[best]) - lat.alpha[b, j, best].clamp_min(1e-9).log())
            unc.append((lat.u[b, j] - (1 - c[best]).detach()) ** 2)
        target, exists = language_target(reading.encoded, parsed, b, index, sample)
        error = F.smooth_l1_loss(lat.language[b], target, reduction='none')
        lang.append((exists * error).sum() / exists.sum())
    zero = lat.u.new_zeros(())
    return {'con': torch.stack(con).mean() if con else zero, 'unc': torch.stack(unc).mean() if unc else zero,
            'lang': torch.stack(lang).mean()}


def _discounted_rank(scores, positive, depth=10):
    """xi_v = 1 / log2(1 + r_v) if the judged passage has rank r_v <= 10, else 0."""
    rank = int((scores >= scores[positive]).sum())
    return 1 / math.log2(1 + rank) if rank <= depth else 0.0


def stage2_losses(views, latents, twins, index, cfg, rng):
    """L_util, L_kd and L_ce, averaged over the queries and summed over the translated and the masked view."""
    n, zero = len(index), latents.utility.new_zeros(())
    depth = max(10, min(cfg.pool_depth, n // 20))
    total = {'util': zero, 'kd': zero, 'ce': zero}
    for b, (v, twin) in enumerate(zip(views, twins)):
        active = [name for name in ('trans', 'mask') if v.has(name)]
        tops = [v.search(name, index).topk(depth).indices.cpu() for name in ['raw'] + active]
        negatives = torch.tensor(rng.sample(range(n), min(cfg.n_negatives, n)))
        pool = torch.unique(torch.cat(tops + [twin.top, negatives, torch.tensor([twin.positive])]))
        positive = int((pool == twin.positive).nonzero())
        with torch.no_grad():
            log_teacher = F.log_softmax(index.score(twin.view, docs=pool) / cfg.tau, 0)
            xi = {'raw': _discounted_rank(v.score('raw', index, pool), positive)}
        for name in ('trans', 'mask'):
            scores = v.score(name, index, pool)     # the raw scores if the view does not exist
            xi[name] = _discounted_rank(scores.detach(), positive)
            if name in active:
                log_p = F.log_softmax(scores / cfg.tau, 0)
                total['kd'] = total['kd'] + (log_teacher.exp() * (log_teacher - log_p)).sum()
                total['ce'] = total['ce'] - log_p[positive]
        target = latents.utility.new_tensor(max(xi['trans'], xi['mask']) - xi['raw'])
        total['util'] = total['util'] + F.smooth_l1_loss(latents.utility[b], target)
    return {k: x / len(views) for k, x in total.items()}


def weighted_sum(losses, cfg):
    return sum(getattr(cfg, f'w_{name}') * value for name, value in losses.items())
