"""Streaming, fixed-user validation diagnostics. No selection on a held-out test window."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..data.common import arr, hasher
from ..ranker.cache import file_hash, labels, requests
from ..tokenizer.build import digest
from .export import Predictor, loader
from .objective import token_logp
from .search import trace_stats, verifier_pool


def development_rows(limit=4096, subset="dev"):
    q, y = requests("vb")
    if limit < 0 or not len(q) or np.any(q[:, 4] != 2):
        raise ValueError("expected V-B only")
    if subset not in ("dev", "other", "all"):
        raise ValueError("unknown V-B subset")
    if subset != "all":
        dev = hasher("phase2-development-v1", arr("uid")[q[:, 0]]).astype(bool)
        q = q[dev if subset == "dev" else ~dev]
    if not limit or limit >= len(q):
        return q, y
    # Stable subsample within the same user split as the verifier.
    x = arr("uid")[q[:, 0]].astype("u8") + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    order = np.argsort(x ^ (x >> 31), kind="stable")
    return q[order[:limit]], y


@torch.no_grad()
def checkpoint_probe(model, predictor, *, limit=4096, batch=32, amp="off", subset="dev"):
    """HR on all sampled requests. Token NLL averages reachable labels within each request."""
    q, y = development_rows(limit, subset)
    data = predictor.data
    counts = arr("counts")[2]
    sid = data.tensor(data.sid.astype("i8"))
    totals = {}
    buckets = {k: dict(targets=0, **{f"hits{j}": 0 for j in (10, 50, 100)}) for k in ("head", "mid")}
    nll = groups = 0
    training = model.training
    model.eval()
    try:
        for i in range(0, len(q), batch):
            rows = q[i : i + batch]
            h = data.history(rows[:, 0], rows[:, 1])
            a = h["valid"].sum(1) - 1
            shape = (len(rows), int(rows[:, 3].max()))
            idx = np.arange(shape[1])[None, :]
            mask = idx < rows[:, 3, None]
            slots = np.full(shape, -1, dtype="i8")
            slots[mask] = labels(rows, y, data.n)
            truth = data.tensor(slots)
            codes = sid[truth.clamp_min(0)]
            with torch.autocast(a.device.type, enabled=amp == "bf16", dtype=torch.bfloat16):
                pool, trace = verifier_pool(
                    model, h, a, predictor.trie, predictor.catalog, return_trace=True
                )
                logits = model(h, a[:, None].expand(-1, shape[1]), codes)
            valid = truth >= 0
            loss = -token_logp(logits, codes).mean(-1)
            nll += float(((loss * valid).sum(1) / valid.sum(1).clamp_min(1)).sum())
            groups += int(valid.any(1).sum())
            for k, v in trace_stats(trace, pool, truth, sid).items():
                totals[k] = totals.get(k, 0) + int(v.sum())
            popularity = counts[y[rows[:, 2, None] + np.minimum(idx, rows[:, 3, None] - 1)]]
            pred = pool["slots"].cpu().numpy()
            for limit_n in {100, 200, pred.shape[1]}:
                name = "oracle_full" if limit_n == pred.shape[1] else f"oracle_{limit_n}"
                oracle = ((pred[:, None, :limit_n] == slots[..., None]) & (slots[..., None] >= 0)).any(
                    (1, 2)
                )
                totals[name] = totals.get(name, 0) + int(oracle.sum())
            for name, which in (
                ("head", popularity >= 51),
                ("mid", (popularity >= 4) & (popularity <= 50)),
            ):
                use = mask & which & (slots >= 0)
                buckets[name]["targets"] += int(use.sum())
                for j in (10, 50, 100):
                    hits = (pred[:, None, :j] == slots[..., None]).any(-1) & (slots >= 0)
                    buckets[name][f"hits{j}"] += int((hits & use).sum())
    finally:
        model.train(training)
    for stats in buckets.values():
        for j in (10, 50, 100):
            stats[f"hr{j}"] = stats[f"hits{j}"] / stats["targets"] if stats["targets"] else None
    return {
        "subset": subset,
        "requests": len(q),
        "requests_hash": digest(q),
        "nll_groups": groups,
        "nll": nll / groups if groups else None,
        "counts": totals,
        "rates": {k: v / len(q) for k, v in totals.items()},
        "buckets": buckets,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--subset", choices=("dev", "other", "all"), default="dev")
    p.add_argument("--amp", choices=("off", "bf16"), default="off")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    if a.output.exists() or a.output.suffix != ".json" or a.batch < 1:
        p.error("choose a new JSON result path and positive batch")
    sha = file_hash(a.checkpoint)
    model, data = loader(a.checkpoint, a.device)
    stats = checkpoint_probe(
        model, Predictor(data), limit=a.limit, batch=a.batch, amp=a.amp, subset=a.subset
    )
    if file_hash(a.checkpoint) != sha:
        raise RuntimeError("checkpoint changed")
    stats.update(checkpoint=sha, trie=data.trie_hash, amp=a.amp, batch=a.batch)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    tmp = a.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(stats, indent=2), encoding="utf8")
    tmp.replace(a.output)


if __name__ == "__main__":
    main()
