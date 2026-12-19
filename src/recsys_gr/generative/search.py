"""Static-depth tensor search. Log normalization precedes legality masking."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..tokenizer.trie import load


class Trie(nn.Module):
    def __init__(self, t):
        super().__init__()
        for key, value in t.items():
            self.register_buffer(key, torch.from_numpy(value))
        self.k = len(t["trie_L1"])
        self.register_buffer("offsets", torch.arange(int(np.diff(t["leaf_ptr"]).max())))
        owner = np.empty(len(t["leaf_slots"]), dtype="i4")
        owner[t["leaf_slots"]] = np.repeat(np.arange(len(t["leaf_keys"])), np.diff(t["leaf_ptr"]))
        self.register_buffer("owner", torch.from_numpy(owner))

    @classmethod
    def from_disk(cls, root, name, expected_hash):
        return cls(load(root, name, expected_hash))

    def expand(self, paths):
        k = self.k
        key = (paths[..., 0] * k + paths[..., 1]) * k + paths[..., 2]
        idx = torch.searchsorted(self.leaf_keys, key.int()).clamp_max(len(self.leaf_keys) - 1)
        start = self.leaf_ptr[idx]
        j = start[..., None] + self.offsets
        ok = (self.leaf_keys[idx] == key)[..., None] & (j < self.leaf_ptr[idx + 1][..., None])
        slots = self.leaf_slots[j.clamp_max(len(self.leaf_slots) - 1)].long()
        return slots, ok


def step(model, memory, anchor, prefix, score, legal, width):
    k = model.k
    logits = model.decode(memory, anchor.expand(-1, prefix.shape[1]), prefix)[:, :, -1]
    lp = logits.float().log_softmax(-1).masked_fill(~legal, -torch.inf)
    merged = (lp + score.unsqueeze(-1)).flatten(1)
    values, choice = merged.topk(min(width, merged.shape[1]), 1)
    old = prefix.gather(1, (choice // k).unsqueeze(-1).expand(-1, -1, prefix.size(-1)))
    return torch.cat((old, (choice % k).unsqueeze(-1)), dim=-1), values


def beam(model, memory, anchor, trie, width=100):
    if width < 1 or trie.k != model.k or anchor.ndim != 1:
        raise ValueError("invalid beam contract")
    a = anchor[:, None]
    p = a.new_empty((len(a), 1, 0), dtype=torch.long)
    s = torch.zeros_like(a, dtype=torch.float)
    p, s = step(model, memory, a, p, s, trie.trie_L1, width)
    one = (p, s)
    p, s = step(model, memory, a, p, s, trie.trie_L2[p[..., 0]], width)
    two = (p, s)
    p, s = step(model, memory, a, p, s, trie.trie_L3[p[..., 0], p[..., 1]], width)
    return one, two, (p, s)


def user_mean(history, anchor):
    valid = history["valid"] & (
        torch.arange(history["act"].size(1), device=anchor.device) <= anchor[:, None]
    )
    clicks = valid & (history["act"] == 2)
    keep = torch.where(clicks.any(-1, keepdim=True), clicks, valid)
    return F.normalize(history["content"].float().masked_fill(~keep[..., None], 0).sum(1), dim=-1)


def large_leaf_rank(trie, paths, scores, user, catalog, topk, tau, details):
    # Fixed O(B*N) score memory even if an EMA leaf holds the entire catalog.
    k = trie.k
    key = ((paths[..., 0] * k + paths[..., 1]) * k + paths[..., 2]).int()
    leaf = torch.searchsorted(trie.leaf_keys, key).clamp_max(len(trie.leaf_keys) - 1)
    lp = scores.float().masked_fill(trie.leaf_keys[leaf] != key, -torch.inf)
    mass = lp.new_full((len(lp), len(trie.leaf_keys)), -torch.inf)
    mass.scatter_reduce_(1, leaf, lp, "amax")
    with torch.autocast(device_type=user.device.type, enabled=False):
        sim = (user.float() @ F.normalize(catalog.float(), dim=-1).T) / tau
    owner = trie.owner.long().expand(len(user), -1)
    peak = torch.full_like(mass, -torch.inf).scatter_reduce_(1, owner, sim, "amax")
    centered = sim - peak.gather(1, owner)
    norm = torch.zeros_like(mass).scatter_add_(1, owner, centered.exp()).log()
    joint = centered + (mass - norm).gather(1, owner)
    best, idx = joint.topk(min(topk, len(catalog)))
    slots = idx.masked_fill(~best.isfinite(), -1)
    if details:
        selected = owner.gather(1, idx)
        return (
            slots,
            best,
            mass.gather(1, selected),
            trie.leaf_ptr.diff()[selected].masked_fill(slots < 0, 0),
        )
    return slots, best


def rank_leaves(trie, paths, scores, user, catalog, topk=100, tau=0.1, details=False):
    if topk < 1 or tau <= 0 or len(catalog) != len(trie.leaf_slots):
        raise ValueError("invalid leaf contract")
    if len(trie.offsets) * paths.shape[1] > 8192:
        return large_leaf_rank(trie, paths, scores, user, catalog, topk, tau, details)
    slots, valid = trie.expand(paths)
    valid = valid & scores.isfinite()[..., None]
    sim = (F.normalize(catalog[slots].float(), dim=-1) * user[:, None, None]).sum(-1) / tau
    sim = sim.masked_fill(~valid, -torch.inf)
    denom = sim.logsumexp(-1, keepdim=True)
    joint = scores[..., None] + sim - torch.where(valid, denom, 0.0)
    flat = joint.flatten(1)
    best, choice = flat.topk(min(topk, flat.shape[1]))
    items = slots.flatten(1).gather(1, choice).masked_fill(~best.isfinite(), -1)
    if details:
        parent = choice // slots.size(-1)
        path_logp = scores.gather(1, parent).masked_fill(items < 0, -torch.inf)
        size = valid.sum(-1).gather(1, parent).masked_fill(items < 0, 0)
        return items, best, path_logp, size
    return items, best


@torch.inference_mode()
def retrieve(model, history, anchor, trie, catalog, width=100, topk=100, tau=0.1):
    if model.training:
        raise ValueError("use eval() for inference")
    memory = model.encode(**history)
    trace = beam(model, memory, anchor, trie, width)
    items, scores = rank_leaves(trie, *trace[-1], user_mean(history, anchor), catalog, topk, tau)
    return items, scores, trace


def recent_states(states, valid, anchor, length=31):
    """Right align the last valid events at or before the inclusive anchor."""
    b, t, d = states.shape
    if valid.shape != (b, t) or anchor.shape != (b,) or length < 1:
        raise ValueError("history layout")
    pos = torch.arange(t, device=states.device).expand(b, -1)
    idx = pos.masked_fill(~valid | (pos > anchor[:, None]), -1)
    idx = F.pad(idx, (max(0, length - t), 0), value=-1).topk(length, dim=1).values.flip(1)
    mask = idx >= 0
    padded = F.pad(states, (0, 0, 1, 0))
    h = padded.gather(1, (idx + 1)[..., None].expand(-1, -1, d)).float()
    return {"history": h, "history_mask": mask, "query": h[:, -1]}


def leaf_keys(paths, k):
    return (paths[..., 0].long() * k + paths[..., 1]) * k + paths[..., 2]


def trace_ancestors(trace):
    """Match final path prefixes to actual earlier beams, including their accumulated scores."""
    final, score = trace[-1]
    out = []
    for depth, (paths, lp) in enumerate(trace, 1):
        same = (final[:, :, None, :depth] == paths[:, None]).all(-1)
        best = lp[:, None].masked_fill(~same, -torch.inf).amax(-1)
        out.append(best.masked_fill(~score.isfinite(), -torch.inf))
    return torch.stack(out, -1)


def expand_scored(trie, paths, scores, user, catalog, tau=0.1):
    """Per-leaf probabilities for the bounded balanced trie, shape [B,W,max_leaf]."""
    if len(trie.offsets) > 8 or len(catalog) != len(trie.owner) or tau <= 0:
        raise ValueError("expected balanced trie and matching content")
    slots, valid = trie.expand(paths)
    valid = valid & scores.isfinite()[..., None]
    with torch.autocast(device_type=user.device.type, enabled=False):
        cosine = (F.normalize(catalog[slots].float(), dim=-1) * user[:, None, None].float()).sum(-1)
        logits = (cosine / tau).masked_fill(~valid, -torch.inf)
        denom = logits.logsumexp(-1, keepdim=True).masked_fill(~valid.any(-1, keepdim=True), 0)
        conditional = logits - denom
        path = scores.float()[..., None].expand_as(logits).masked_fill(~valid, -torch.inf)
        joint = path + logits - denom
    return {
        "slots": slots.masked_fill(~valid, -1),
        "valid": valid,
        "path_logp": path,
        "joint": joint,
        "conditional": conditional,
        "cosine": cosine.masked_fill(~valid, 0),
        "leaf_size": valid.sum(-1, keepdim=True).expand_as(slots).masked_fill(~valid, 0),
        "leaf_id": leaf_keys(paths, trie.k)[..., None].expand_as(slots).masked_fill(~valid, 0),
    }


def _rank_pool(items, limit=None):
    # Keep maximum joint per slot. Equal joint scores break ties by increasing slot.
    flat = {k: v.flatten(1) for k, v in items.items()}
    slot = flat["slots"]
    score = flat["joint"].masked_fill(~flat["valid"], -torch.inf)
    order = score.argsort(dim=1, descending=True, stable=True)
    order = order.gather(1, slot.gather(1, order).argsort(dim=1, stable=True))
    same = slot.gather(1, order).diff(dim=1) == 0
    ranked = score.gather(1, order).masked_fill(F.pad(same, (1, 0)), -torch.inf)
    pick = ranked.argsort(dim=1, descending=True, stable=True)[:, :limit]
    keep = ranked.gather(1, pick).isfinite()
    index = order.gather(1, pick)
    fill = {"slots": -1, "path_logp": -torch.inf, "joint": -torch.inf, "conditional": -torch.inf}
    out = {}
    for k, v in flat.items():
        values = v.gather(1, index).masked_fill(~keep, fill.get(k, 0))
        out[k] = F.pad(values, (0, max(0, (limit or 0) - index.size(1))), value=fill.get(k, 0))
    return out


def _cached_pool(trie, cached, user, catalog, pool):
    slot = cached["slots"].long()
    lp = cached["path_logp"].float()
    score = cached["scores"].float()
    valid = (slot >= 0) & (slot < len(catalog)) & lp.isfinite() & score.isfinite()
    safe = slot.masked_fill(~valid, 0)
    owners = trie.owner[safe].long()
    keys = trie.leaf_keys[owners].long()
    if pool == "C100":
        cosine = (F.normalize(catalog[safe].float(), dim=-1) * user[:, None]).sum(-1)
        size = trie.leaf_ptr.diff()[owners].long()
        return {
            "slots": slot.masked_fill(~valid, -1),
            "valid": valid,
            "path_logp": lp.masked_fill(~valid, -torch.inf),
            "joint": score.masked_fill(~valid, -torch.inf),
            "conditional": (score.masked_fill(~valid, 0) - lp.masked_fill(~valid, 0)).masked_fill(
                ~valid, -torch.inf
            ),
            "leaf_id": keys.masked_fill(~valid, 0),
            "leaf_size": size.masked_fill(~valid, 0),
            "cosine": cosine.masked_fill(~valid, 0),
        }
    k = trie.k
    paths = torch.stack((keys // (k * k), keys // k % k, keys % k), -1)
    return _rank_pool(expand_scored(trie, paths, lp.masked_fill(~valid, -torch.inf), user, catalog))


@torch.no_grad()
def verifier_pool(
    model, history, anchor, trie, catalog, width=100, pool="Cfull", *, cached=None, return_trace=False
):
    """Frozen verifier inputs. Reuse a request-aligned historical cache only for C100 and C+."""
    if model.training or pool not in ("C100", "C+", "Cfull") or (cached is not None and pool == "Cfull"):
        raise ValueError("pool or generator mode")
    states = model.encode_states(**history)
    recent = recent_states(states, history["valid"], anchor)
    user = user_mean(history, anchor)
    trace = None
    if cached is None or return_trace:
        trace = beam(model, model.memory(states, history["valid"]), anchor, trie, width)
    if cached is None:
        expanded = expand_scored(trie, *trace[-1], user, catalog)
        items = _rank_pool(expanded, 100 if pool != "Cfull" else None)
        if pool == "C+":
            cached = {**items, "scores": items["joint"]}
    if cached is not None:
        items = _cached_pool(trie, cached, user, catalog, pool)
    items.pop("conditional", None)
    result = {**items, **recent}
    return (result, trace) if return_trace else result


def trace_stats(trace, pool, targets, sid):
    """Boolean per-request observations. -1 labels stay in the full request denominator."""
    if targets.ndim == 1:
        targets = targets[:, None]
    valid = (targets >= 0) & (targets < len(sid))
    truth = sid[targets.masked_fill(~valid, 0).long()]
    stats = {}
    for depth, (paths, scores) in enumerate(trace, 1):
        match = (truth[:, :, None, :depth] == paths[:, None]).all(-1)
        ok = (match & valid[..., None]).any(1) & scores.isfinite()
        stats[f"l{depth}"] = ok.any(1)
    hits = ((targets[..., None] == pool["slots"][:, None]) & valid[..., None]).any(1) & pool["valid"]
    for k in (10, 50, 100):
        stats[f"item{k}"] = hits[:, :k].any(1)
        if k > 10:
            path = ok[:, :k].any(1)
            item = stats[f"item{k}"]
            stats[f"path{k}"] = path
            stats[f"gain{k}"] = item & ~path
            stats[f"loss{k}"] = path & ~item
    stats["oracle"] = hits.any(1)
    stats["reachable"] = valid.any(1)
    return stats
