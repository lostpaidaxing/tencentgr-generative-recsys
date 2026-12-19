"""Offline reference neighborhoods. Only paired same-second training events are eligible."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..data.common import read
from ..ranker.cache import file_hash
from ..tokenizer.build import digest
from .export import Predictor, loader
from .objective import token_logp
from .search import beam, leaf_keys


class Neighborhood:
    """One representative per legal leaf. Center on the frozen reference beam."""

    def __init__(self, sid, k=256):
        self.k = k
        self.keys = np.asarray(sid, dtype="i8") @ np.array([k * k, k, 1])
        self.unique = np.unique(self.keys)

    def draw(self, beam_keys, excluded, rng, quota=8):
        k = self.k
        keys = np.atleast_1d(beam_keys)
        keys = keys[(keys >= 0) & (keys < k**3)]
        starts = np.unique(keys // (k * k)) * k * k
        lo = np.searchsorted(self.unique, starts)
        hi = np.searchsorted(self.unique, starts + k * k)
        parts = [self.unique[i:j] for i, j in zip(lo, hi, strict=True)]
        candidates = np.concatenate(parts) if parts else self.unique[:0]
        candidates = candidates[~np.isin(candidates, np.r_[keys, excluded])]
        near = np.isin(candidates // k, keys // k)
        a, b = rng.permutation(candidates[near]), rng.permutation(candidates[~near])
        chosen = np.concatenate((a[:quota], b[:quota], a[quota:], b[quota:]))[: 2 * quota]
        codes = np.zeros((2 * quota, 3), dtype="i2")
        codes[: len(chosen)] = np.stack((chosen // (k * k), chosen // k % k, chosen % k), -1)
        return codes, np.arange(2 * quota) < len(chosen)


def forbidden(data, row, neighborhood, beam_keys):
    u, end, pos, neg, split, prior = map(int, row)
    if split or prior or data.ts[pos] != data.ts[end] or data.ts[neg] != data.ts[end]:
        raise ValueError("anchors require simultaneous training pairs")
    # Only actions at the requested timestamp. Aliases are excluded by packed leaf key.
    right = end
    while right < data.ptr[u + 1] and data.ts[right] == data.ts[end]:
        right += 1
    clicks = np.flatnonzero(data.act[end:right] == 2) + end
    slots = data.rank[data.rid[np.r_[clicks, neg]]]
    slots = slots[(slots >= 0) & (slots < data.n)]
    return np.concatenate((beam_keys, neighborhood.keys[slots]))


def binding(data, rows, reference_hash, seed, amp="off"):
    return {
        "schema": 2,
        "amp": amp,
        "reference": reference_hash,
        "seed": seed,
        "rows": digest(rows),
        "sid": digest(data.sid),
        "trie": data.trie_hash,
        "catalog": digest(data.catalog[: data.n]),
        "width": 16,
    }


def load_cache(path, data, rows, reference_hash, seed, amp="off"):
    if not reference_hash or np.any(rows[:, 4:6] != 0):
        raise ValueError("expected a training-only anchor cache and reference")
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["meta"].item())
        hashes = meta.pop("arrays", None)
        if meta != binding(data, rows, reference_hash, seed, amp):
            raise ValueError("anchor cache does not match the reference or training snapshot")
        out = {k: z[k] for k in ("sid", "mask", "scores", "gap")}
    if hashes != {k: digest(v) for k, v in out.items()}:
        raise ValueError("anchor payload hash mismatch")
    for key, (shape, dtype) in {
        "sid": ((16, 3), "i2"),
        "mask": ((16,), "?"),
        "scores": ((16,), "f4"),
        "gap": ((1,), "f4"),
    }.items():
        a = out[key]
        if a.shape != (len(rows), *shape) or a.dtype != np.dtype(dtype) or not np.isfinite(a).all():
            raise ValueError("invalid cache array " + key)
    if np.any((out["sid"] < 0) | (out["sid"] >= 256)):
        raise ValueError("invalid anchor tokens")
    return out


@torch.no_grad()
def build_cache(model, predictor, rows, seed, batch=64, amp="off"):
    if model.training or batch < 1 or not len(rows) or np.any(rows[:, 4:6] != 0):
        raise ValueError("frozen model and simultaneous training pairs required")
    data = predictor.data
    neighborhood = Neighborhood(data.sid, model.k)
    rng = np.random.default_rng(seed)
    out = {
        "sid": np.zeros((len(rows), 16, 3), "i2"),
        "mask": np.zeros((len(rows), 16), "?"),
        "scores": np.zeros((len(rows), 16), "f4"),
        "gap": np.zeros((len(rows), 1), "f4"),
    }
    for start in range(0, len(rows), batch):
        sl = slice(start, start + batch)
        block = rows[sl]
        history, anchor, win, lose = data.preference(block)
        with torch.autocast(anchor.device.type, dtype=torch.bfloat16, enabled=amp == "bf16"):
            memory = model.encode(**history)
            paths, scores = beam(model, memory, anchor[:, 0], predictor.trie, 16)[-1]
            keys = leaf_keys(paths, model.k).masked_fill(~scores.isfinite(), -1).cpu().numpy()
            for i, row in enumerate(block):
                ban = forbidden(data, row, neighborhood, keys[i])
                out["sid"][start + i], out["mask"][start + i] = neighborhood.draw(keys[i], ban, rng)
            sid = torch.cat((win, lose, data.tensor(out["sid"][sl]).long()), 1)
            lp = token_logp(model.decode(memory, anchor.expand(-1, sid.size(1)), sid[..., :2]), sid)
        diff = win[:, 0] != lose[:, 0]
        if not diff.any(-1).all():
            raise ValueError("aliased pair")
        first = diff.int().argmax(-1, keepdim=True)
        out["gap"][sl] = (lp[:, 0] - lp[:, 1]).gather(1, first).cpu().numpy()
        out["scores"][sl] = lp[:, 2:].sum(-1).masked_fill(~data.tensor(out["mask"][sl]), 0).cpu().numpy()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--amp", default="off", choices=["off", "bf16"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch", type=int, default=64)
    a = p.parse_args()
    if a.output.suffix != ".npz" or a.output.exists():
        p.error("choose a new .npz")
    sha = file_hash(a.checkpoint)
    model, data = loader(a.checkpoint, a.device)
    if data.group != "g0" or data.behavior:
        p.error("expected a pure G0 reference")
    rows = data.common_training_pairs("pairs")
    if np.any(data.ts[rows[:, 1]] >= read("events")["cuts"][0]):
        raise ValueError("pair context not in training window")
    out = build_cache(model, Predictor(data), rows, a.seed, a.batch, a.amp)
    if file_hash(a.checkpoint) != sha:
        raise ValueError("source changed")
    meta = binding(data, rows, sha, a.seed, a.amp)
    meta["arrays"] = {k: digest(v) for k, v in out.items()}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, meta=json.dumps(meta), **out)
    tmp.replace(a.output)
    print(json.dumps({"rows": len(rows), "skipped": int((out["mask"].sum(1) < 2).sum()), "meta": meta}))


if __name__ == "__main__":
    main()
