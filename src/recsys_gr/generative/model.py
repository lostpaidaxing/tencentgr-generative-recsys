"""HSTU history with independent weights and shared-memory lazy decoding."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from ..dense.model import HSTUEncoder


class Memory(NamedTuple):
    kv: tuple
    valid: torch.Tensor


class Block(nn.Module):
    def __init__(self, d, heads, inner):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.RMSNorm(d)
        self.norm2 = nn.RMSNorm(d)
        self.norm3 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.cross = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 2 * inner, bias=False)
        self.down = nn.Linear(inner, d, bias=False)

    def forward(self, x, kv, allowed):
        b, r, s, d = x.shape
        q, k, v = (
            self.qkv(self.norm1(x)).reshape(b * r, s, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind()
        )
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(b, r, s, d))
        # Flatten beam/anchor queries. Neither keys nor values acquire a beam axis.
        q = self.cross(self.norm2(x)).reshape(b, r * s, self.heads, -1).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, *kv, attn_mask=allowed)
        x = x + self.out(y.transpose(1, 2).reshape(b, r, s, d))
        gate, value = self.up(self.norm3(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * value)


class BehaviorProjection(nn.Linear):
    """A zero residual, with no random draw even during construction."""

    def reset_parameters(self):
        nn.init.zeros_(self.weight)


class Generator(nn.Module):
    """History [B,L], anchor [B,A] inclusive, prefix [B,A,T] for T=0,1,2."""

    def __init__(
        self, k=256, d=256, heads=4, layers=4, inner=768, dropout=0.1, hash_size=65536, max_len=100
    ):
        super().__init__()
        if d % heads or k < 2:
            raise ValueError("head or vocabulary size")
        self.k, self.heads, self.hash_size = k, heads, hash_size
        self.register_buffer("levels", torch.arange(3))
        self.register_buffer("fields", torch.arange(13))
        self.sid = nn.Embedding(3 * k + 1, 64)
        self.cat = nn.Embedding(hash_size + 13, 8)
        self.action = nn.Embedding(3, 16, padding_idx=0)
        self.dt = nn.Embedding(32, 16)
        self.proj = nn.Linear(3 * 64 + 128 + 13 * 8 + 1 + 32, d)
        self.encoder = HSTUEncoder(dim=d, heads=heads, layers=layers, max_len=max_len, dropout=dropout)
        self.kv = nn.Sequential(nn.RMSNorm(d), nn.Linear(d, 2 * d, bias=False))
        self.bos = nn.Parameter(torch.randn(d) * 0.02)
        self.prev = nn.Embedding(2 * k, d)
        self.level = nn.Embedding(3, d)
        self.blocks = nn.ModuleList([Block(d, heads, inner) for _ in range(2)])
        self.output = nn.Sequential(nn.RMSNorm(d), nn.Linear(d, k, bias=False))

        self.behavior_proj = BehaviorProjection(64, d, bias=False)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # The sole missing key allowed when importing a frozen first-stage checkpoint.
        if "behavior_proj.weight" not in state_dict:
            state_dict = dict(
                state_dict, **{"behavior_proj.weight": torch.zeros_like(self.behavior_proj.weight)}
            )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def encode(
        self, hist_sid, content, item_cat, has_text, act, log_dt_bucket, ts, valid, behavior=None
    ):
        states = self.encode_states(
            hist_sid, content, item_cat, has_text, act, log_dt_bucket, ts, valid, behavior
        )
        return self.memory(states, valid.bool())

    def encode_states(
        self, hist_sid, content, item_cat, has_text, act, log_dt_bucket, ts, valid, behavior=None
    ):
        codes = hist_sid.long()
        index = torch.where((codes < 0) | (codes >= self.k), 3 * self.k, codes + self.levels * self.k)
        key = (item_cat.long() * 2654435761) ^ ((self.fields + 1) * 2246822519)
        fields = torch.where(
            item_cat < 0, self.hash_size + self.fields, (key ^ (key >> 16)) % self.hash_size
        )
        x = self.proj(
            torch.cat(
                (
                    self.sid(index).flatten(-2),
                    content.float(),
                    self.cat(fields).flatten(-2),
                    has_text.float().unsqueeze(-1),
                    self.action(act.long()),
                    self.dt(log_dt_bucket.long()),
                ),
                dim=-1,
            )
        )
        valid = valid.bool()
        if behavior is None:
            behavior = x.new_zeros((*x.shape[:2], 64))
        x = x + self.behavior_proj(behavior.float().masked_fill(~valid[..., None], 0))
        return self.encoder(x, ts, valid)

    def memory(self, h, valid):
        b, l = h.shape[:2]
        kv = self.kv(h).reshape(b, l, 2, self.heads, -1).permute(2, 0, 3, 1, 4).unbind()
        return Memory(kv, valid)

    def decode(self, memory, anchor, prefix):
        b, r, t = prefix.shape
        if t > 2 or anchor.shape != (b, r):
            raise ValueError("anchor or SID prefix shape")
        bos = self.bos.view(1, 1, 1, -1).expand(b, r, 1, -1)
        past = self.prev(prefix.long() + self.levels[:t] * self.k)
        x = torch.cat((bos, past), 2) + self.level(self.levels[: t + 1])
        pos = torch.arange(memory.valid.shape[1], device=x.device)
        allowed = memory.valid[:, None, :] & (pos <= anchor[:, :, None])
        allowed = allowed.repeat_interleave(t + 1, dim=1)[:, None, :, :]
        for block in self.blocks:
            x = block(x, memory.kv, allowed)
        return self.output(x).float()

    def forward(self, history, anchor, target):
        return self.decode(self.encode(**history), anchor, target[..., :2])
