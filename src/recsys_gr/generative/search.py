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
