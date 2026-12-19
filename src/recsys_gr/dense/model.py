"""Shared event inputs for causal HSTU and SASRec retrieval."""

import torch
from torch import nn
from torch.nn import functional as F


class ItemTower(nn.Module):
    def __init__(self, n, dim=256, b2=False, hash_size=2**19):
        super().__init__()
        self.n, self.b2 = n, b2
        self.item = nn.Embedding(n + 1, 64)
        self.cat = nn.Embedding(hash_size + 13, 8)
        self.register_buffer("fields", torch.arange(13))
        self.mlp = nn.Sequential(nn.Linear(361 if b2 else 297, dim), nn.SiLU(), nn.Linear(dim, dim))

    def hash_cat(self, cat):
        size = self.cat.num_embeddings - 13
        key = (cat.long() * 2654435761) ^ ((self.fields + 1) * 2246822519)
        return torch.where(cat < 0, size + self.fields, (key ^ (key >> 16)) % size)

    def forward(self, slot, content, item_cat, has_text, behavior=None):
        idx = torch.where((slot >= 0) & (slot < self.n), slot, self.n)
        parts = [
            self.item(idx),
            content.float(),
            self.cat(self.hash_cat(item_cat)).flatten(-2),
            has_text.float().unsqueeze(-1),
        ]
        if self.b2:
            if behavior is None:
                raise ValueError("B2 requires gated behavior features")
            parts.append(behavior.masked_fill((idx == self.n).unsqueeze(-1), 0))
        return F.normalize(self.mlp(torch.cat(parts, -1)).float(), dim=-1)


class HSTULayer(nn.Module):
    def __init__(self, dim, heads, max_len, dropout):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads, self.max_len = heads, max_len
        self.in_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4 * dim), nn.SiLU())
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))
        self.pos = nn.Embedding(max_len, heads)
        self.time = nn.Embedding(32, heads)
        nn.init.normal_(self.pos.weight, std=0.02)
        nn.init.normal_(self.time.weight, std=0.02)

    def forward(self, x, rel, dt, mask):
        b, l, d = x.shape
        u, v, q, k = self.in_proj(x).reshape(b, l, 4, self.heads, -1).permute(2, 0, 3, 1, 4).unbind()
        bias = (self.pos(rel) + self.time(dt)).permute(0, 3, 1, 2)
        logits = q @ k.transpose(-1, -2)
        scores = F.silu(logits + bias.to(logits.dtype)).masked_fill(~mask, 0) / self.max_len
        agg = (scores @ v).transpose(1, 2).reshape(b, l, d)
        gate = u.transpose(1, 2).reshape(b, l, d)
        return x + self.out(gate * self.norm(agg))


class HSTUEncoder(nn.Module):
    def __init__(self, dim=256, heads=4, layers=4, max_len=100, dropout=0.1):
        super().__init__()
        self.max_len = max_len
        self.blocks = nn.ModuleList(HSTULayer(dim, heads, max_len, dropout) for _ in range(layers))

    def forward(self, x, ts, valid):
        length = x.size(1)
        if length > self.max_len:
            raise ValueError("sequence too long")
        pos = torch.arange(length, device=x.device)
        delta = pos[:, None] - pos
        mask = (delta >= 0) & valid[:, None, None, :] & valid[:, None, :, None]
        rel = delta.clamp_min(0)
        gap = (ts.long()[:, :, None] - ts.long()[:, None, :]).clamp_min(0)
        dt = torch.log2(gap.float() + 1).long().clamp_max(31)
        for block in self.blocks:
            x = block(x, rel, dt, mask)
        return x.masked_fill(~valid.unsqueeze(-1), 0)


class SASRecEncoder(nn.Module):
    """Pre-LN, learned positions and causal softmax attention."""

    def __init__(self, dim=256, heads=4, layers=2, max_len=100, dropout=0.1):
        super().__init__()
        self.pos = nn.Embedding(max_len, dim)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                dim, heads, dim * 4, dropout, activation="gelu", batch_first=True, norm_first=True
            )
            for _ in range(layers)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, ts, valid):
        pos = torch.arange(x.size(1), device=x.device)
        x = x + self.pos(pos)
        # Right padding. Give empty rows one dummy key to avoid all-masked softmax.
        pad = ~valid & (pos != 0)
        for block in self.blocks:
            x = block(x, src_mask=pos[None, :] > pos[:, None], src_key_padding_mask=pad)
        return self.norm(x).masked_fill(~valid.unsqueeze(-1), 0)


class DenseRetriever(nn.Module):
    def __init__(
        self,
        n,
        *,
        dim=256,
        heads=4,
        layers=None,
        legacy=False,
        b2=False,
        dropout=0.1,
        hash_size=2**19,
        max_len=100,
    ):
        super().__init__()
        self.items = ItemTower(n, dim, b2, hash_size)
        self.action = nn.Embedding(3, 16, padding_idx=0)
        self.bucket = nn.Embedding(32, 16)
        self.proj = nn.Linear(dim + 32, dim)
        cls = SASRecEncoder if legacy else HSTUEncoder
        self.encoder = cls(dim, heads, layers or (2 if legacy else 4), max_len, dropout)

    def forward(self, items, act, bucket, ts):
        x = self.proj(torch.cat((self.items(*items), self.action(act), self.bucket(bucket)), dim=-1))
        return F.normalize(self.encoder(x, ts, act != 0).float(), dim=-1)


@torch.no_grad()
def exact_topk(query, index, k=100, chunk=16384):
    """All slots scored. Return (scores, slots). Equal-score cutoff order unspecified."""
    if min(k, chunk, len(index)) < 1:
        raise ValueError("empty index or invalid k/chunk")
    scores = query.new_empty(len(query), 0, dtype=torch.float32)
    ids = torch.empty_like(scores, dtype=torch.long)
    for start in range(0, len(index), chunk):
        sim = query.float() @ index[start : start + chunk].float().T
        vals, idx = sim.topk(min(k, sim.size(1)))
        merged = torch.cat((scores, vals), 1)
        scores, keep = merged.topk(min(k, merged.size(1)))
        ids = torch.cat((ids, idx + start), 1).gather(1, keep)
    return scores, ids
