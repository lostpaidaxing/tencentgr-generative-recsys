"""Fixed-pool verification (NBV eqs. 5–10 and appendix A.2, arXiv:2612.27573).

The generator is never a submodule. Candidate IDs are used only for masking,
deduplication and reporting. Pool statistics have no cross-request state.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def time_split(q, ts, cuts, split, protocol="temporal", *, assert_selected=False):
    """Validate every anchor before filtering. No Test or train requests allowed."""
    left, right = map(int, cuts)
    mid = (left + right) // 2
    if split not in ("va", "vb") or protocol not in ("temporal", "concurrent"):
        raise ValueError("expected va/vb and temporal/concurrent")
    end = q[:, 1]
    if (
        left >= right
        or np.any(q[:, 4] != (1 if split == "va" else 2))
        or np.any(end <= 0)
        or np.any(end >= len(ts))
    ):
        raise ValueError("request split or boundary")
    t = ts[end]
    if np.any((t < left) | (t >= right) | (ts[end - 1] >= t)):
        raise ValueError("outside validation window or within tied group")
    keep = t < mid if split == "va" else t >= mid
    if protocol == "concurrent":
        keep = np.ones(len(q), bool)
    if assert_selected and not keep.all():
        raise ValueError("Tv leakage")
    return keep


@dataclass(frozen=True)
class VerifierBatch:
    query: torch.Tensor
    history: torch.Tensor
    history_mask: torch.Tensor
    sid: torch.Tensor
    content: torch.Tensor
    behavior: torch.Tensor | None
    path: torch.Tensor
    joint: torch.Tensor
    leaf_size: torch.Tensor
    cosine: torch.Tensor
    valid: torch.Tensor
    leaf_id: torch.Tensor
    slots: torch.Tensor

    def check(self):
        v = self.valid
        if (
            v.ndim != 2
            or v.dtype != torch.bool
            or self.history_mask.ndim != 2
            or self.history_mask.dtype != torch.bool
        ):
            raise ValueError("bad masks")
        b, n = v.shape
        if (
            self.query.shape != (b, 256)
            or self.history.shape != (*self.history_mask.shape, 256)
            or self.history.size(0) != b
            or self.history.size(1) > 31
            or self.sid.shape != (b, n, 64)
            or self.content.shape != (b, n, 128)
            or (self.behavior is not None and self.behavior.shape != (b, n, 64))
        ):
            raise ValueError("invalid frozen states")
        if any(
            x.shape != v.shape
            for x in (self.path, self.joint, self.cosine, self.slots, self.leaf_id, self.leaf_size)
        ):
            raise ValueError("invalid pool dimensions")
        if (
            not torch.isfinite(self.history[self.history_mask]).all()
            or not torch.isfinite(self.query[self.history_mask.any(1)]).all()
        ):
            raise ValueError("non-finite history or query")
        if (
            (self.slots < -1).any()
            or not torch.equal(self.slots >= 0, v)
            or ((self.leaf_id < 0) | (self.leaf_size < 1))[v].any()
        ):
            raise ValueError("invalid slot/leaf")
        s = self.slots.sort(1).values
        if ((s[:, 1:] >= 0) & (s[:, 1:] == s[:, :-1])).any():
            raise ValueError("duplicate slot")
        for x in (self.path, self.joint, self.cosine, self.content, self.sid, self.behavior):
            if x is not None and not torch.isfinite(x[v]).all():
                raise ValueError("non-finite candidate")
        return self


def set_mass_loss(scores, positive, valid, reduction="mean"):
    """LSE over the whole pool minus positive LSE. Only mixed rows contribute."""
    if scores.ndim != 2 or scores.shape != positive.shape or scores.shape != valid.shape:
        raise ValueError("inconsistent labels")
    pos = positive.bool() & valid
    use = pos.any(1) & (valid & ~pos).any(1)
    x = scores.float()[use]
    loss = x.masked_fill(~valid[use], -torch.inf).logsumexp(1) - x.masked_fill(
        ~pos[use], -torch.inf
    ).logsumexp(1)
    if reduction == "sum":
        return loss.sum()
    if reduction != "mean":
        raise ValueError("mean or sum")
    return loss.sum() / max(1, len(loss))


def _standard(x, v):
    n = v.sum(1, keepdim=True).clamp_min(1)
    d = (x - x.sum(1, keepdim=True) / n).masked_fill(~v, 0)
    return d / (d.square().sum(1, keepdim=True) / n).sqrt().clamp_min(1e-6)


def restrict_scores(batch, scores, mode):
    """A common leaf shift gives cross-only. Removing it gives within-only."""
    if mode not in ("within", "cross"):
        raise ValueError("unknown ablation")
    v = batch.valid
    b, n = v.shape
    if not v.any():
        return scores.masked_fill(~v, -torch.inf)
    ids = torch.stack(
        (torch.arange(b, device=v.device)[:, None].expand(b, n)[v], batch.leaf_id[v].long()), 1
    )
    _, g, count = ids.unique(dim=0, return_inverse=True, return_counts=True)
    if (count[g] != batch.leaf_size[v]).any():
        raise ValueError("complete leaves required")

    def lse(x):
        m = x.new_full((len(count),), -torch.inf).scatter_reduce_(0, g, x, "amax")
        return m + m.new_zeros(m.shape).scatter_add_(0, g, (x - m[g]).exp()).log()

    base = batch.joint.detach().float()[v]
    updated = scores.float()[v]
    before = lse(base)[g]
    if not torch.allclose(before, batch.path.detach().float()[v], atol=2e-5, rtol=0):
        raise ValueError("path mass mismatch")
    shift = lse(updated)[g] - before
    return (
        scores.float()
        .new_full(v.shape, -torch.inf)
        .masked_scatter(v, updated - shift if mode == "within" else base + shift)
    )


class CrossBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.LayerNorm(128)
        self.h = nn.LayerNorm(128)
        self.attn = nn.MultiheadAttention(128, 4, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 512), nn.GELU(), nn.Linear(512, 128))

    def forward(self, x, h, mask):
        if h.size(1):
            empty = ~mask.any(1, keepdim=True)
            safe = mask | empty
            kv = self.h(h)
            a = self.attn(self.q(x), kv, kv, key_padding_mask=~safe, need_weights=False)[0]
            x = x + a.masked_fill(empty.unsqueeze(-1), 0)
        return x + self.ff(x)


def _projection(d):
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128, bias=False))


def _head(d, hidden):
    out = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, 1))
    nn.init.zeros_(out[-1].weight)
    nn.init.zeros_(out[-1].bias)
    return out


class FrozenVerifier(nn.Module):
    def __init__(self, mode="Vb"):
        super().__init__()
        if mode not in ("NBV-proto", "V0", "Vb"):
            raise ValueError("unknown verifier")
        self.mode = mode
        self.q, self.e, self.history = _projection(256), _projection(64), _projection(256)
        if mode != "NBV-proto":
            self.z = nn.Linear(128, 128, bias=False)
            self.behavior = nn.Linear(64, 128, bias=False)
        self._build()

    def _build(self):
        self.blocks = nn.ModuleList([CrossBlock(), CrossBlock()])
        self.head = _head(129 if self.mode == "NBV-proto" else 132, 128)
        if self.mode == "NBV-proto":
            self.head.insert(0, nn.LayerNorm(129))

    def _score(self, q, e, h, mask, features):
        x = q + e
        for block in self.blocks:
            x = block(x, h, mask)
        return self.head(torch.cat([x, features], -1))

    def forward(self, batch, chunk=64, *, mode="full", check=True):
        if check:
            batch.check()
        if chunk < 1 or (mode != "full" and self.mode != "Vb"):
            raise ValueError("chunk size or restricted mode")
        v = batch.valid
        hist = batch.history_mask

        def clean(x):
            return x.detach().float().masked_fill(~v, 0)

        path = clean(batch.path)
        base = path if self.mode == "NBV-proto" else clean(batch.joint)
        stats = [_standard(path, v)]
        if self.mode != "NBV-proto":
            stats.extend(
                [_standard(base, v), clean(batch.leaf_size).clamp_min(1).log(), clean(batch.cosine)]
            )
        stats = torch.stack(stats, -1)
        q = self.q(batch.query.detach().float().masked_fill(~hist.any(1, keepdim=True), 0))[:, None]
        h = self.history(batch.history.detach().float().masked_fill(~hist[:, :, None], 0))
        parts = []
        for start in range(0, v.size(1), chunk):
            sl = slice(start, start + chunk)

            def frozen(x, sl=sl):
                return x[:, sl].detach().float().masked_fill(~v[:, sl, None], 0)

            e = self.e(frozen(batch.sid))
            if self.mode != "NBV-proto":
                e = e + self.z(frozen(batch.content))
                if self.mode == "Vb" and batch.behavior is not None:
                    e = e + self.behavior(frozen(batch.behavior))
            args = (q, e, h, hist, stats[:, sl])
            if self.training and torch.is_grad_enabled() and v.size(1) > chunk:
                logits = checkpoint(self._score, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                logits = self._score(*args)
            parts.append(logits.squeeze(-1).float())
        if not parts:
            return base + self.head[-1].bias.float() * 0
        scores = (base + torch.cat(parts, 1)).masked_fill(~v, -torch.inf)
        return scores if mode == "full" else restrict_scores(batch, scores, mode)


class MatchedDIN(FrozenVerifier):
    """Matched project features and unnormalized local activation (eq. 16)."""

    def __init__(self):
        super().__init__("Vb")

    def _build(self):
        self.activation = nn.Sequential(nn.Linear(512, 400), nn.GELU(), nn.Linear(400, 1))
        self.head = _head(516, 400)

    def _score(self, q, e, h, mask, features):
        # Factor the first affine map to avoid materializing [B,N,T,512].
        w1, w2, w3, w4 = self.activation[0].weight.chunk(4, 1)
        linear = nn.functional.linear
        hidden = (
            linear(e, w1 + w3, self.activation[0].bias)[:, :, None]
            + linear(h, w2 - w3)[:, None]
            + linear(e[:, :, None] * h[:, None], w4)
        )
        a = self.activation[2](self.activation[1](hidden)).squeeze(-1)
        pooled = a.masked_fill(~mask[:, None], 0) @ h
        return self.head(torch.cat((q.expand_as(e), e, pooled, e * pooled, features), -1))


@torch.no_grad()
def from_pool(pool, model, sid, catalog, behavior=None, *, check=True):
    """Adapt generative.search.verifier_pool. Tables are slot aligned, never RID aligned."""
    if len(sid) != len(catalog) or (behavior is not None and len(behavior) != len(sid)):
        raise ValueError("unaligned tables")
    slots = pool["slots"]
    valid = pool["valid"]
    if check and ((slots < -1).any() or (slots >= len(sid)).any() or not torch.equal(slots >= 0, valid)):
        raise ValueError("invalid candidate slot")
    ix = slots.masked_fill(~valid, 0).long()
    if sid.dtype == torch.uint16:
        sid = sid.int()
    codes = sid[ix].long()
    if check and (((codes < 0) | (codes >= model.k)) & valid[:, :, None]).any():
        raise ValueError("invalid SID")
    if check:
        keys = (codes[..., 0] * model.k + codes[..., 1]) * model.k + codes[..., 2]
        if not torch.equal(keys[valid], pool["leaf_id"][valid]):
            raise ValueError("SID and leaf key mismatch")

    def masked(x):
        return x.masked_fill(~valid[:, :, None], 0)

    embedding = model.sid(codes + model.levels * model.k).sum(-2)
    b = VerifierBatch(
        pool["query"],
        pool["history"],
        pool["history_mask"],
        masked(embedding),
        masked(catalog[ix]),
        None if behavior is None else masked(behavior[ix]),
        pool["path_logp"],
        pool["joint"],
        pool["leaf_size"],
        pool["cosine"],
        valid,
        pool["leaf_id"],
        slots,
    )
    return b.check() if check else b
