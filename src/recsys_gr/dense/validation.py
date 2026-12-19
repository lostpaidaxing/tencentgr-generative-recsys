"""Evaluate a saved dense model on V-B only, without writing predictions."""

import argparse
import json

import numpy as np
import torch

from recsys_gr.data.common import arr, read
from recsys_gr.eval.metrics import preferences, retrieval

from .model import exact_topk
from .training import FeatureStore, construct, history_batch


@torch.inference_mode()
def validate(model, store, batch_size=256, limit=None):
    if batch_size < 1 or (limit is not None and limit < 1):
        raise ValueError("invalid batch size or request limit")
    model.eval()
    n = store.n
    device = store.device
    q, y, p, r, a, dt, t, rank, cat = map(
        arr, ("requests", "targets", "ptr", "hist_row", "act", "log_dt_bucket", "ts", "rank", "catalog")
    )
    vb = q[q[:, 4] == 2][:limit]
    pairs = arr(f"pairs_{n}")
    pairs = pairs[(pairs[:, 4] == 2) & (pairs[:, 5] == 0)][:limit]
    t1, t2 = read("events")["cuts"]
    index = store.index(model, dtype=torch.float32)

    def queries(rows):
        for i in range(0, len(rows), batch_size):
            user, end = rows[i : i + batch_size, :2].T
            if not np.all((t[end] >= t1) & (t[end] < t2) & (t[end - 1] < t[end])):
                raise ValueError("invalid V-B cutoff")
            rid, act, bucket, ts = history_batch(p, (r, a, dt, t), user, end, device)
            states = model(store.features(rid), act, bucket, ts)
            yield i, states[torch.arange(len(user), device=device), (act > 0).sum(1) - 1]

    pred = np.empty((len(vb), 100), np.int32)
    for i, query in queries(vb):
        pred[i : i + len(query)] = exact_topk(query, index)[1].cpu().numpy()
    lengths = vb[:, 3]
    ids = np.repeat(vb[:, 2] + lengths - lengths.cumsum(), lengths) + np.arange(lengths.sum())
    targets = rank[y[ids]]
    targets[targets >= n] = -1
    metrics, hits = retrieval(pred, targets, lengths, arr("counts")[2, cat[:n]])
    pair_slots = rank[r[pairs[:, 2:4]]]
    if not np.all((pair_slots >= 0) & (pair_slots < n)):
        raise ValueError("pair slot outside catalog")
    scores = np.empty((len(pairs), 2), np.float32)
    for i, query in queries(pairs):
        slots = torch.as_tensor(pair_slots[i : i + len(query)], device=device, dtype=torch.long)
        scores[i : i + len(query)] = (index[slots] * query[:, None]).sum(-1).cpu().numpy()
    metrics["preference"] = preferences(pairs[:, 1], scores[:, 0], scores[:, 1])
    metrics["preference_protocol"] = {
        "source": f"pairs_{n}",
        "same_second_only": True,
        "followup_seconds": read("pairs")[str(n)]["margin"],
    }
    return metrics, hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = ckpt["config"]
    n = config["n"]
    b2 = config["variant"] == "B2"
    model = construct(config)
    model.load_state_dict(ckpt["model"])
    metrics, _ = validate(
        model.to(args.device), FeatureStore(n, args.device, b2), args.batch, args.limit
    )
    print(
        json.dumps(
            {
                "split": "V-B",
                "limit": args.limit,
                "steps": ckpt["steps"],
                "config": config,
                "metrics": metrics,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
