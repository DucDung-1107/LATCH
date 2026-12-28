"""Role-masked latent encoder and the read-outs of its latents."""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .spans import SPECIAL

AUX, LANG, UNC = 0, 1, 2            # global latents; candidate latents follow at 3 + j * K + k
N_GLOBAL = 3
N_TYPES, N_DISTANCES, MAX_POSITIONS = 5, 9, 512


@dataclass
class LatentInputs:
    """One batch of queries.  S = max_spans, K = n_candidates, N = tokens."""
    states: torch.Tensor            # [B, N, D]   H
    rows: torch.Tensor              # [B, N]      tokens that exist
    types: torch.Tensor             # [B, N]      language of each token
    distances: torch.Tensor         # [B, N]      signed distance to the nearest language boundary
    region: torch.Tensor            # [B, S, N]   tokens of span j and its neighbours
    memory: torch.Tensor            # [B, S, K, D]
    prior: torch.Tensor             # [B, S, K]
    valid: torch.Tensor             # [B, S, K]   candidates that exist


def latent_inputs(parsed, states, rows, memory_of, max_spans, n_candidates):
    B, N, D = states.shape
    new = lambda *shape, dtype=torch.float32: torch.zeros(*shape, dtype=dtype, device=states.device)
    x = LatentInputs(states, rows, torch.full((B, N), SPECIAL, device=states.device),
                     new(B, N, dtype=torch.long), new(B, max_spans, N, dtype=torch.bool),
                     new(B, max_spans, n_candidates, D), new(B, max_spans, n_candidates),
                     new(B, max_spans, n_candidates, dtype=torch.bool))
    for b, p in enumerate(parsed):
        x.types[b, p.positions] = torch.tensor(p.types, device=states.device)
        x.distances[b, p.positions] = torch.tensor(p.distances, device=states.device)
        for j, span in enumerate(p.slot_spans):
            x.region[b, j, span.tokens + span.neighbours] = True
            for k, prior in enumerate(span.prior):
                x.memory[b, j, k] = memory_of(span.candidates[k])
                x.prior[b, j, k] = prior
                x.valid[b, j, k] = True
    return x


class MaskedAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q, self.kv, self.out = nn.Linear(width, width), nn.Linear(width, 2 * width), nn.Linear(width, width)

    def forward(self, x, source, allowed):
        """`allowed` [B, len(x), len(source)]: True where x may read source."""
        B, n, width = x.shape
        q = self.q(x).view(B, n, self.heads, -1).transpose(1, 2)
        k, v = self.kv(source).view(B, source.shape[1], 2, self.heads, -1).unbind(2)
        a = F.scaled_dot_product_attention(q, k.transpose(1, 2), v.transpose(1, 2), attn_mask=allowed[:, None])
        return self.out(a.transpose(1, 2).reshape(B, n, width))


class LatentBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm_cross, self.norm_source = nn.LayerNorm(width), nn.LayerNorm(width)
        self.norm_self, self.norm_ff = nn.LayerNorm(width), nn.LayerNorm(width)
        self.cross, self.self_ = MaskedAttention(width, heads), MaskedAttention(width, heads)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, z, source, cross_mask, self_mask):
        z = z + self.cross(self.norm_cross(z), self.norm_source(source), cross_mask)
        z = z + self.self_(self.norm_self(z), self.norm_self(z), self_mask)
        return z + self.ff(self.norm_ff(z))


class LatentEncoder(nn.Module):
    """F_psi: (H, {(m_{j,k}, pi_{j,k})}) -> (z_aux, z_lang, z_unc, {z_{j,k}}).

    Read access of the latents:
                 cross-attends to                    self-attends to
        z_lang   all tokens                          itself, z_aux
        z_aux    all tokens                          itself, z_lang
        z_unc    all tokens, all memories            all latents
        z_{j,k}  tokens and neighbours of span j,    z_{j,.}, z_aux
                 memories m_{j,.}
    """

    def __init__(self, hidden, max_spans, n_candidates, width, blocks, heads):
        super().__init__()
        self.S, self.K = max_spans, n_candidates
        self.token_in, self.memory_in, self.latent_in = (nn.Linear(hidden, width) for _ in range(3))
        self.type_emb = nn.Embedding(N_TYPES, width)
        self.position_emb = nn.Embedding(MAX_POSITIONS, width)
        self.distance_emb = nn.Embedding(N_DISTANCES, width)
        self.candidate_emb = nn.Embedding(n_candidates, width)
        self.prior_emb = nn.Embedding(n_candidates * n_candidates, width)   # one row per value (k, K_j) of the prior
        self.global_init = nn.Parameter(0.02 * torch.randn(N_GLOBAL, width))
        self.candidate_init = nn.Parameter(0.02 * torch.randn(width))
        self.blocks = nn.ModuleList(LatentBlock(width, heads) for _ in range(blocks))
        self.norm = nn.LayerNorm(width)
        same_span = torch.block_diag(*[torch.ones(n_candidates, n_candidates)] * max_spans).bool()
        self.register_buffer('same_span', same_span, persistent=False)

    def masks(self, x):
        """(cross-attention, self-attention) access; True = may read."""
        B, N = x.rows.shape
        SK, valid = self.S * self.K, x.valid.flatten(1)
        cross = torch.zeros(B, N_GLOBAL + SK, N + SK, dtype=torch.bool, device=x.rows.device)
        cross[:, :N_GLOBAL, :N] = x.rows[:, None]
        cross[:, UNC, N:] = valid
        cross[:, N_GLOBAL:, :N] = x.region.repeat_interleave(self.K, 1)
        cross[:, N_GLOBAL:, N:] = self.same_span & valid[:, None]
        cross[..., 0] |= ~cross.any(-1)             # rows of absent candidates must not be empty

        exists = torch.cat([torch.ones(B, N_GLOBAL, dtype=torch.bool, device=valid.device), valid], 1)
        own = torch.zeros(B, N_GLOBAL + SK, N_GLOBAL + SK, dtype=torch.bool, device=valid.device)
        own[:, [[AUX], [LANG]], [AUX, LANG]] = True
        own[:, UNC] = exists
        own[:, N_GLOBAL:, N_GLOBAL:] = self.same_span & valid[:, None]
        own[:, N_GLOBAL:, AUX] = True
        own |= torch.eye(own.shape[-1], dtype=torch.bool, device=own.device)
        return cross, own

    def forward(self, x):
        B, N, D = x.states.shape
        unit = lambda t: F.layer_norm(t, (D,))
        positions = torch.arange(N, device=x.states.device).clamp(max=MAX_POSITIONS - 1)
        tokens = (self.token_in(unit(x.states)) + self.type_emb(x.types)
                  + self.position_emb(positions) + self.distance_emb(x.distances + 4))
        n_valid = x.valid.sum(-1, keepdim=True).clamp_min(1)
        prior_id = (n_valid - 1) * self.K + torch.arange(self.K, device=x.states.device)
        memories = self.memory_in(unit(x.memory)) + self.candidate_emb.weight + self.prior_emb(prior_id)
        candidates = self.latent_in(unit(x.memory)) + self.candidate_emb.weight + self.candidate_init
        z = torch.cat([self.global_init.expand(B, -1, -1), candidates.flatten(1, 2)], 1)
        source = torch.cat([tokens, memories.flatten(1, 2)], 1)
        cross, own = self.masks(x)
        for block in self.blocks:
            z = block(z, source, cross, own)
        z = self.norm(z)
        return z[:, :N_GLOBAL], z[:, N_GLOBAL:].unflatten(1, (self.S, self.K))


@dataclass
class Latents:
    z_lang: torch.Tensor            # [B, d_z]
    z_unc: torch.Tensor             # [B, d_z]
    z: torch.Tensor                 # [B, S, K, d_z]  candidate latents
    alpha: torch.Tensor             # [B, S, K]       softmax_k(w_alpha^T z + log pi)
    p: torch.Tensor                 # [B, S, K, dim]  norm(W_p z)
    u: torch.Tensor                 # [B, S]          predicted mismatch of the best candidate
    language: torch.Tensor          # [B, 5]          standardised language-match prediction
    utility: torch.Tensor           # [B]


class LatentReader(nn.Module):
    """Latent encoder with its heads."""

    def __init__(self, hidden, dim, cfg):
        super().__init__()
        d = cfg.d_z
        self.encoder = LatentEncoder(hidden, cfg.max_spans, cfg.n_candidates, d, cfg.n_blocks, cfg.n_heads)
        self.w_alpha = nn.Linear(d, 1, bias=False)
        self.w_p = nn.Linear(d, dim)
        self.head_unc = nn.Sequential(nn.Linear(2 * d, 64), nn.GELU(), nn.Linear(64, 1), nn.Softplus())
        self.head_lang = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 5))
        self.head_util = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        globals_, z = self.encoder(x)
        z_lang, z_unc = globals_[:, LANG], globals_[:, UNC]
        logits = self.w_alpha(z).squeeze(-1) + x.prior.clamp_min(1e-9).log()
        logits = logits.masked_fill(~x.valid, -torch.inf)
        exists = x.valid.any(-1, keepdim=True)      # spans without candidates get a zero row
        alpha = torch.softmax(logits.masked_fill(~exists, 0.0), -1) * exists
        z_bar = (z * x.valid.unsqueeze(-1)).sum(2) / x.valid.sum(-1, keepdim=True).clamp_min(1)
        u = self.head_unc(torch.cat([z_unc[:, None].expand_as(z_bar), z_bar], -1)).squeeze(-1)
        return Latents(z_lang, z_unc, z, alpha, F.normalize(self.w_p(z), dim=-1), u,
                       self.head_lang(z_lang), self.head_util(z_unc).squeeze(-1))
