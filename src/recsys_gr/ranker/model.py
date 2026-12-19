"""Vectorized pool features, target attention and low-rank cross network."""

import torch
from torch import nn


def merge(a, b):
    """Sorted union, with original 1-based ranks (0 absent)."""
    both = torch.cat((a, b), 1).long()
    ids, order = both.masked_fill(both < 0, 2**31 - 1).sort(1)
    valid = ids < 2**31 - 1
    start = valid.clone()
    start[:, 1:] &= ids[:, 1:] != ids[:, :-1]
    dest = (start.long().cumsum(1) - 1).clamp_min(0)
    result = torch.full_like(ids, -1).scatter_reduce_(1, dest, ids.masked_fill(~valid, -1), "amax")
    ranks = []
    for low, high in [(0, a.size(1)), (a.size(1), both.size(1))]:
        rank = torch.where(valid & (order >= low) & (order < high), order - low + 1, 0)
        ranks.append(torch.zeros_like(ids).scatter_reduce_(1, dest, rank, "amax"))
    return result, *ranks


def top(slots, scores, k=50):
    scores = scores.float().masked_fill(slots < 0, -torch.inf)
    idx = torch.argsort(scores, descending=True, stable=True)[:, :k]
    return slots.gather(1, idx)


def rrf(pool, weight):
    slots, a, b = pool
    if not 0 <= weight <= 1:
        raise ValueError("RRF weight outside [0,1]")
    score = (a > 0) * weight / (60 + a) + (b > 0) * (1 - weight) / (60 + b)
    return top(slots.masked_fill(score <= 0, -1), score)


def route_stats(rank, score):
    hit = rank > 0
    raw = score.gather(1, (rank - 1).clamp_min(0)).float().masked_fill(~hit, 0)
    den = hit.sum(1, keepdim=True).clamp_min(1)
    centered = (raw - raw.sum(1, keepdim=True) / den) * hit
    std = (centered.square().sum(1, keepdim=True) / den).sqrt().clamp_min(1e-6)
    return raw, hit / rank.clamp_min(1), hit, centered / std


def statistics(pool, scores, prior, history):
    slots, a, b = pool
    hist, act, ts = history
    equal = (slots[:, :, None] == hist[:, None, :]) & (slots[:, :, None] >= 0) & (act[:, None, :] > 0)
    last = torch.where(equal, ts[:, None, :], 0).amax(-1)
    # Last observed prefix timestamp, never the time of the label.
    gap = torch.where(last > 0, ts.amax(1, keepdim=True) - last, 0)
    features = (
        *route_stats(a, scores[0]),
        *route_stats(b, scores[1]),
        (a > 0) & (b > 0),
        *prior[slots.clamp_min(0)].unbind(-1),
        equal.sum(-1),
        gap.float().log1p(),
        (equal & (act[:, None, :] == 2)).any(-1),
    )
    return torch.stack(features, -1).float().masked_fill((slots < 0).unsqueeze(-1), 0)


def listwise(logits, positive, valid):
    keep = positive & valid
    # Empty pools and lists without a positive have exactly zero gradient.
    lp = logits.float().masked_fill(~valid, torch.finfo(torch.float32).min).log_softmax(-1)
    loss = -lp.masked_fill(~keep, 0).sum(-1) / keep.sum(-1).clamp_min(1)
    return loss.sum() / keep.any(1).sum().clamp_min(1)


class Normalizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(16))
        self.register_buffer("std", torch.ones(16))

    @torch.no_grad()
    def fit(self, stream, split):
        if split not in ("va", "va_last"):
            raise ValueError("normalization requires V-A")
        total = sq = count = 0
        for features, valid in stream:
            x = features.double()
            total = total + (x * valid[..., None]).sum((0, 1))
            sq = sq + (x.square() * valid[..., None]).sum((0, 1))
            count = count + valid.sum()
        if not count:
            raise ValueError("no candidates")
        mean = total / count
        self.mean.copy_(mean)
        self.std.copy_((sq / count - mean.square()).clamp_min(1e-8).sqrt())

    def forward(self, x):
        out = (x - self.mean) / self.std
        # Absent routes retain zero scores and reciprocal ranks.
        for i in (0, 4):
            out[..., i : i + 2] *= x[..., i + 2 : i + 3]
            out[..., i + 3] *= x[..., i + 2]
        return out


class Ranker(nn.Module):
    def __init__(self, dim=256, mode="din", user=False, gate=True, uncertainty=True):
        super().__init__()
        self.mode, self.user = mode, user
        self.norm = Normalizer()
        mask = torch.ones(16)
        if not gate:
            mask[10] = 0
        if not uncertainty:
            mask[[3, 7, 8, 9]] = 0
        self.register_buffer("mask", mask)
        if mode == "linear":
            self.head = nn.Linear(16, 1)
        elif mode == "mlp":
            self.head = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 1))
        elif mode == "din":
            self.cat = nn.Embedding(65536 + 13, 8)
            self.item = nn.Linear(128 + 13 * 8, 64)
            if user:
                self.profile = nn.Embedding(65536 + 8, 8)
            self.summary = nn.Linear(dim, 64)
            self.attn = nn.MultiheadAttention(64, 4, kdim=dim, vdim=dim, batch_first=True)
            self.cross = nn.ModuleList(
                nn.Sequential(nn.Linear(272, 32, bias=False), nn.Linear(32, 272)) for _ in range(2)
            )
            self.deep = nn.Sequential(nn.Linear(272, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU())
            self.head = nn.Linear(336, 1)
        else:
            raise ValueError(mode)

    def profile_vector(self, scalar, multi):
        field = torch.arange(8, device=scalar.device)
        one = self.profile(hash_field(scalar, field[:4]))
        many = self.profile(hash_field(multi, field[4:, None]))
        valid = (multi >= 0).unsqueeze(-1)
        mean = (many * valid).sum(-2) / valid.sum(-2).clamp_min(1)
        return torch.cat((one, mean), 1).flatten(1)

    def forward(self, stats, valid, hidden=None, mask=None, content=None, cat=None, profile=None):
        z = self.norm(stats) * self.mask
        if self.mode == "din":
            field = torch.arange(13, device=z.device)
            item = self.item(
                torch.cat((content.float(), self.cat(hash_field(cat, field)).flatten(-2)), -1)
            )
            user = self.profile_vector(*profile) if self.user else z.new_zeros(len(z), 64)
            last = hidden[torch.arange(len(z), device=z.device), mask.sum(1) - 1]
            context = torch.cat((user, self.summary(last)), -1)
            interest = self.attn(item, hidden, hidden, key_padding_mask=~mask, need_weights=False)[0]
            x = torch.cat((item, context[:, None].expand(-1, item.size(1), -1), interest, z), -1).float()
            # Keep multiplicative cross terms and final scores in FP32 under autocast.
            deep = self.deep(x)
            with torch.autocast(z.device.type, enabled=False):
                out = x
                for layer in self.cross:
                    out = out + x * layer(out)
                z = torch.cat((out, deep.float()), -1)
        with torch.autocast(z.device.type, enabled=False):
            return self.head(z.float()).squeeze(-1).masked_fill(~valid, -torch.inf)


def hash_field(values, field):
    return torch.where(
        values < 0, 65536 + field, (values.long() * 2654435761 ^ (field + 1) * 2246822519) % 65536
    )
