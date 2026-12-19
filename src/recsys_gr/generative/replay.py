"""V-B only. Use a bound checkpoint, return full-denominator M6 and path diagnostics."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..data.common import arr
from ..eval.metrics import retrieval
from ..tokenizer.build import ROOT, tag
from .batches import Dataset
from .legacy import make_model
from .search import Trie, retrieve


def labels(data, q):
    lengths = q[:, 3]
    starts = q[:, 2] - (lengths.cumsum() - lengths)
    rid = data.y[np.repeat(starts, lengths) + np.arange(lengths.sum())]
    ids = data.rank[rid]
    ids[(ids < 0) | (ids >= data.n)] = -1
    return ids, lengths


@torch.inference_mode()
def replay(path, device="cpu", batch=32, width=100, limit=0):
    if torch.device(device).type == "cuda":
        torch.backends.mha.set_fastpath_enabled(False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    info = state["meta"]
    n, g = info["n"], info["group"]
    data = Dataset(n, g, device)
    if data.trie_hash != info["trie_hash"]:
        raise ValueError("checkpoint mismatch")
    trie = Trie.from_disk(ROOT, tag(n, g), data.trie_hash).to(device)
    model = make_model(info.get("legacy", False)).to(device).eval()
    model.load_state_dict(state["model"])
    catalog = data.tensor(data.content[data.catalog[:n]])
    q = data.q[data.q[:, 4] == 2]
    if limit:
        q = q[:limit]
    targets, lengths = labels(data, q)
    results = []
    paths = []
    start = time.perf_counter()
    for i in range(0, len(q), batch):
        chunk = q[i : i + batch]
        h = data.history(chunk[:, 0], chunk[:, 1])
        anchor = h["valid"].sum(1) - 1
        with torch.autocast(
            device_type=torch.device(device).type,
            dtype=torch.bfloat16,
            enabled=torch.device(device).type == "cuda",
        ):
            items, _, trace = retrieve(model, h, anchor, trie, catalog, width=width)
        results.append(items.cpu().numpy())
        slots, counts = labels(data, chunk)
        rows = data.tensor(np.repeat(np.arange(len(chunk)), counts))
        gold = data.tensor(data.sid[slots.clip(min=0)].astype("i8"))
        survived = []
        for depth, (prefix, scores) in enumerate(trace, 1):
            ok = (prefix[rows] == gold[:, None, :depth]).all(-1) & scores[rows].isfinite()
            survived.append(ok.any(1))
        target_ok = torch.stack(survived, 1).cpu().numpy() & (slots[:, None] >= 0)
        paths.append(np.logical_or.reduceat(target_ok, counts.cumsum() - counts, axis=0))
    elapsed = time.perf_counter() - start
    preds = np.concatenate(results)
    metrics, hits = retrieval(preds, targets, lengths, arr("counts")[2, data.catalog[:n]])
    survival = np.concatenate(paths)
    if np.any(hits & ~survival[:, -1]) or np.any(survival[:, 1:] & ~survival[:, :-1]):
        raise RuntimeError("inconsistent path survival")
    return {
        "window": "vb",
        "limit": limit,
        "mode": state["mode"],
        "steps": state["steps"],
        "meta": info,
        "width": width,
        "replay_seconds": elapsed,
        "metrics": metrics,
        "surviving_requests": survival.sum(0).tolist(),
        "path_hit_item_miss": int((survival[:, -1] & ~hits).sum()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--width", type=int, default=100)
    p.add_argument("--limit", type=int, default=128, help="0 for all V-B requests")
    args = p.parse_args()
    if min(args.batch, args.width) < 1 or args.limit < 0:
        p.error("invalid replay configuration")
    result = replay(args.checkpoint, args.device, args.batch, args.width, args.limit)
    name = f"m3_vb_{args.checkpoint.stem}_w{args.width}_n{args.limit}.json"
    Path("reports", name).write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(name, result["surviving_requests"])
