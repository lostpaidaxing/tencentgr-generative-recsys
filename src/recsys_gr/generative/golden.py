"""Independent all-legal-path oracle for tiny catalogs. Never used for serving."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from ..tokenizer.trie import arrays
from .model import Generator
from .search import Trie, retrieve


def synthetic(b=100, l=8, k=5):
    lengths = torch.arange(b) % l + 1
    valid = torch.arange(l) < lengths[:, None]
    act = torch.randint(1, 3, (b, l)) * valid
    act[::3] = valid[::3].long()
    return {
        "hist_sid": torch.randint(k, (b, l, 3)),
        "content": torch.randn(b, l, 128),
        "item_cat": torch.randint(-1, 60, (b, l, 13)),
        "has_text": torch.rand(b, l) > 0.1,
        "act": act,
        "log_dt_bucket": torch.randint(32, (b, l)),
        "ts": torch.arange(l)[None, :].expand(b, -1) * 31,
        "valid": valid,
    }


@torch.inference_mode()
def golden():
    torch.manual_seed(722)
    h = synthetic()
    a = h["valid"].sum(1) - 1
    b = len(a)
    model = Generator(k=5, d=32, heads=4, inner=64, hash_size=127).eval()
    sid = torch.tensor(
        [
            [0, 1, 2],
            [0, 1, 3],
            [1, 1, 1],
            [1, 0, 0],
            [3, 3, 0],
            [4, 1, 2],
            [4, 1, 2],
            [3, 3, 0],
            [1, 0, 0],
            [1, 0, 0],
            [3, 2, 4],
            [4, 3, 1],
            [4, 3, 0],
            [4, 4, 4],
        ]
    )
    vocab = torch.unique(sid, dim=0)
    trie = Trie(arrays(sid.numpy(), 5))
    catalog = torch.randn(len(sid), 128)
    # Width covers every live prefix. There are deliberately invalid padded beams.
    k = 10
    items, score, trace = retrieve(model, h, a, trie, catalog, width=len(vocab), topk=k)
    truth = sid.unsqueeze(0).expand(b, -1, -1)
    logits = model(h, a[:, None].expand(b, len(sid)), truth)
    oracle = logits.log_softmax(-1).gather(-1, truth[..., None]).squeeze(-1).sum(-1)
    path_score = oracle.clone()
    for i in range(b):
        subset = h["act"][i] == 2
        if not subset.any():
            subset = h["valid"][i]
        mean = h["content"][i, subset].mean(0)
        for path in vocab:
            idx = (sid == path).all(-1)
            cos = F.cosine_similarity(mean[None, :], catalog[idx])
            oracle[i, idx] += torch.log_softmax(cos / 0.1, 0)
    expected = oracle.argsort(-1, descending=True)[:, :k]
    sorted_scores = oracle.gather(1, expected)
    final, values = trace[-1]
    matched = (final[:, :, None] == sid[None, None]).all(-1)
    exact_paths = matched.any(-1).all(1) & matched.any(1).all(1)
    path_delta = (values - path_score.gather(1, matched.int().argmax(-1))).abs()
    return {
        "requests": b,
        "items": len(sid),
        "leaves": len(vocab),
        "k": k,
        "ordered_exact": int((items == expected).all(1).sum()),
        "all_paths": int(exact_paths.sum()),
        "max_path_error": float(path_delta.max()),
        "max_score_error": float((score - sorted_scores).abs().max()),
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    result = golden()
    print(result, flush=True)
    Path("reports/generative_golden.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    if result["ordered_exact"] != 100 or result["all_paths"] != 100 or result["max_score_error"] > 1e-5:
        raise RuntimeError("oracle mismatch")
