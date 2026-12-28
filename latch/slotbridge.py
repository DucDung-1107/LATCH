"""SlotBridge: the states of the frozen encoder read the candidate slots."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SlotBridge(nn.Module):
    """h' = h + tanh(gamma) W_o Attn(h -> R; b), with b_{j,k} = log alpha_{j,k} added to the attention logits."""

    def __init__(self, hidden, d_z, heads, gate_init=0.5, out_init_std=0.02):
        super().__init__()
        self.heads = heads
        self.norm, self.q = nn.LayerNorm(hidden), nn.Linear(hidden, d_z)
        self.kv, self.w_o = nn.Linear(d_z, 2 * d_z), nn.Linear(d_z, hidden)
        nn.init.normal_(self.w_o.weight, std=out_init_std)
        nn.init.zeros_(self.w_o.bias)
        self.gamma = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, h, slots, bias):
        """h [B, N, D], slots R [B, M, d_z], bias b [B, M] (-inf for absent slots)."""
        B, N, _ = h.shape
        q = self.q(self.norm(h.float())).view(B, N, self.heads, -1).transpose(1, 2)
        k, v = self.kv(slots).view(B, slots.shape[1], 2, self.heads, -1).unbind(2)
        read = F.scaled_dot_product_attention(q, k.transpose(1, 2), v.transpose(1, 2),
                                              attn_mask=bias[:, None, None].to(q.dtype))
        update = self.w_o(read.transpose(1, 2).reshape(B, N, -1))
        return h + (torch.tanh(self.gamma) * update).to(h.dtype)


class SlotBuilder(nn.Module):
    """r_{j,k} = W_m m_{j,k} + W_z z_{j,k}, plus one slot for z_lang and one for z_unc with zero bias."""

    def __init__(self, hidden, d_z):
        super().__init__()
        self.w_m, self.w_z, self.w_global = nn.Linear(hidden, d_z), nn.Linear(d_z, d_z), nn.Linear(d_z, d_z)

    def forward(self, x, latents):
        memory = F.layer_norm(x.memory, x.memory.shape[-1:])
        candidates = (self.w_m(memory) + self.w_z(latents.z)).flatten(1, 2)
        global_ = self.w_global(torch.stack([latents.z_lang, latents.z_unc], 1))
        bias = latents.alpha.clamp_min(1e-9).log().masked_fill(~x.valid, -torch.inf).flatten(1)
        return torch.cat([candidates, global_], 1), torch.cat([bias, bias.new_zeros(len(bias), 2)], 1)
