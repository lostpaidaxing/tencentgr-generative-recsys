"""Deterministic memorization check on 128 distinct real D1 training users."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from ..tokenizer.build import ROOT, tag
from ..tokenizer.trie import load
from .batches import Dataset
from .model import Generator
from .objective import group_ce
from .search import Trie, beam


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    data = Dataset()
    q = data.q[:50000]
    length = q[:, 1] - data.ptr[q[:, 0]]
    slot = data.rank[data.y[q[:, 2]]]
    keep = (
        (q[:, 4] == 0) & (length >= 4) & (length <= 16) & (q[:, 3] == 1) & (slot >= 0) & (slot < data.n)
    )
    rows = np.flatnonzero(keep)
    sample = rows[np.unique(q[rows, 0], return_index=True)[1][:128]]
    h, a, y, w = data.anchors(sample)
    assert a.shape == (128, 1)
    model = Generator(dropout=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    start = time.perf_counter()
    history = []
    for step in range(161):
        opt.zero_grad(set_to_none=True)
        logits = model(h, a, y)
        loss = group_ce(logits, y, w)
        count = int((logits.argmax(-1) == y).all(-1).sum())
        if step % 10 == 0 or count == 128:
            history.append({"step": step, "ce": float(loss.detach()), "exact": count})
            print(history[-1], flush=True)
        if count == 128:
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    model.eval()
    trie = Trie(load(ROOT, tag(data.n, data.group), data.trie_hash))
    with torch.inference_mode():
        path, _ = beam(model, model.encode(**h), a[:, 0], trie, 1)[-1]
        greedy = int((path == y).all(-1).sum())
    result = {
        "n": data.n,
        "group": data.group,
        "trie_hash": data.trie_hash,
        "rows": sample.tolist(),
        "elapsed_s": time.perf_counter() - start,
        "history": history,
        "greedy_correct": greedy,
    }
    Path("reports/generative_overfit.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    if greedy != 128:
        raise RuntimeError("overfit failed")


if __name__ == "__main__":
    main()
