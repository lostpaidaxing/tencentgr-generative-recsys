"""Offline V-B arrival replay, no candidate file, no fitting, no Test feedback."""

import argparse
import time
from pathlib import Path

import numpy as np
from numba import njit

from .common import arr, check, read, report, unit


@njit(cache=True)
def arrivals(ptr, ts, rid, salt, rank, text, start, end):
    first = np.full(len(rank), np.iinfo(np.int64).max, np.int64)
    for u in range(len(salt)):
        if salt[u] != 1:
            continue
        for i in range(ptr[u], ptr[u + 1]):
            t = ts[i]
            if t >= end:
                break
            if t >= start:
                r = rid[i]
                if rank[r] == -1 and text[r] and t < first[r]:
                    first[r] = t
    return first


@njit(cache=True)
def histories(q, ptr, rid, act, features):
    out = np.zeros((len(q), features.shape[1]), np.float32)
    for j in range(len(q)):
        start = ptr[q[j, 0]]
        end = q[j, 1]
        clicks = 0
        for i in range(start, end):
            clicks += act[i] == 2
        for i in range(start, end):
            if clicks and act[i] != 2:
                continue
            for d in range(features.shape[1]):
                out[j, d] += features[rid[i], d]
    return out


@njit(cache=True)
def _select(scores, lo, hi, base, best, chosen):
    # A row sees only [lo,hi). Ties keep earlier arrival, then smaller RID.
    for i in range(len(scores)):
        last = best.shape[1] - 1
        cutoff = best[i, last]
        for j in range(max(0, lo[i] - base), min(scores.shape[1], hi[i] - base)):
            v = scores[i, j]
            if v <= cutoff:
                continue
            p = last
            while p > 0 and v > best[i, p - 1]:
                best[i, p] = best[i, p - 1]
                chosen[i, p] = chosen[i, p - 1]
                p -= 1
            best[i, p] = v
            chosen[i, p] = base + j
            cutoff = best[i, last]


def retrieve_both(query, times, pool, when, k=10, block=1024, chunk=8192):
    if k < 1 or min(block, chunk) < 1 or np.any(when[1:] < when[:-1]):
        raise ValueError("invalid retrieval configuration")
    order = np.argsort(times, kind="stable")
    ready = np.searchsorted(when, times - 3600, side="right")
    visible = np.searchsorted(when, times, side="left")
    result = np.full((2, len(times), k), -1, "i4")
    for i in range(0, len(order), block):
        row = order[i : i + block]
        q = query[row]
        cutoff = ready[row]
        end = visible[row]
        old = np.full((len(row), k), -np.inf, "f4")
        ids = np.full((len(row), k), -1, "i4")
        zeros = np.zeros(len(row), "i8")
        # Reuse the older pool's top-k, adding only recent rows for delay=0.
        recent = np.full_like(old, -np.inf)
        new = np.full_like(ids, -1)
        for j in range(0, int(end[-1]), chunk):
            x = pool[j : min(j + chunk, int(end[-1]))]
            score = q @ x.T
            if j < cutoff[-1]:
                _select(score, zeros, cutoff, j, old, ids)
            if j + len(x) > cutoff[0]:
                _select(score, cutoff, end, j, recent, new)
        values = np.column_stack((old, recent))
        combined = np.column_stack((ids, new))
        take = np.argsort(-values, axis=1, kind="stable")[:, :k]
        result[0, row] = np.take_along_axis(combined, take, axis=1)
        result[1, row] = ids
    return result


def blend(static, dynamic, budget):
    """RID inputs. Supply static rows in original V-B order, positive RIDs only."""
    if (
        not 0 <= budget <= 50
        or dynamic.shape[1] < budget
        or np.any((dynamic[:, 1:] > 0) & (dynamic[:, :-1] <= 0))
    ):
        raise ValueError("budget")
    base = np.broadcast_to(static, (len(dynamic), 50))
    dyn = dynamic[:, :budget]
    size = (dyn > 0).sum(1)
    out = base.copy()
    i, j = np.where(dyn > 0)
    out[i, 50 - size[i] + j] = dyn[i, j]
    return out


def compare(base, hits, draws=1000, seed=42):
    plus = int((hits & ~base).sum())
    minus = int((base & ~hits).sum())
    n = len(hits)
    # Exact paired bootstrap for one binary result per unique user. Grouping
    # differences by {-1,0,1} is equivalent in law to drawing n user indices.
    rng = np.random.default_rng(seed)
    dist = rng.multinomial(n, [plus / n, minus / n, 1 - (plus + minus) / n], size=draws)
    return {
        "hits": int(hits.sum()),
        "hr50": float(hits.mean()),
        "recovered": plus,
        "displaced": minus,
        "delta": (plus - minus) / n,
        "ci95": np.quantile((dist[:, 0] - dist[:, 1]) / n, [0.025, 0.975]).tolist(),
    }


def evaluate(static, dynamic, targets, when, first):
    base = np.broadcast_to(static, (len(targets), 50))

    def hits(x):
        return ((x[:, None, :] == targets[:, :, None]) & (targets[:, :, None] > 0)).any((1, 2))

    original = hits(base)
    out = {"static_hits": int(original.sum()), "static_hr50": float(original.mean())}
    for delay, idx in zip((0, 3600), dynamic):
        pred = np.where(idx >= 0, idx, -1)
        check(
            not np.any((pred > 0) & (first[pred.clip(min=0)] > when[:, None] - max(1, delay))),
            "future arrival",
        )
        eligible = (targets > 0) & (first[targets.clip(min=0)] <= when[:, None] - max(1, delay))
        result = {
            "eligible_requests": int(eligible.any(1).sum()),
            "short_pools": int((pred[:, -1] < 0).sum()),
        }
        for b in (5, 10):
            result[str(b)] = compare(original, hits(blend(base, pred, b)))
        out[str(delay)] = result
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", type=int, nargs="+", choices=[200000, 500000], default=[200000, 500000])
    args = p.parse_args()
    ptr, ts, rid, act, salt, rank, has, q, y = map(
        arr, ("ptr", "ts", "hist_row", "act", "rank_val", "rank", "has_text", "requests", "targets")
    )
    q = q[q[:, 4] == 2]
    t1, t2 = read("events")["cuts"]
    first = arrivals(ptr, ts, rid, salt, rank, has, t1, t2)
    ids = np.flatnonzero(first < t2).astype("i4")
    ids = ids[np.argsort(first[ids], kind="stable")]
    when = ts[q[:, 1]]
    check(
        len(np.unique(q[:, 0])) == len(q)
        and np.all((when >= t1) & (when < t2) & (ts[q[:, 1] - 1] < when)),
        "V-B boundary",
    )
    labels = np.full((len(q), q[:, 3].max()), -1, "i4")
    i, j = np.where(np.arange(labels.shape[1]) < q[:, 3, None])
    labels[i, j] = y[q[i, 2] + j]
    root = Path("work/cold")
    root.mkdir(parents=True, exist_ok=True)
    out = {
        "requests": len(q),
        "new_rids": len(ids),
        "draws": 1000,
        "seed": 42,
        "pool_sizes": {},
        "experiments": {},
    }
    for delay in (0, 3600):
        sizes = np.searchsorted(first[ids], when - max(1, delay), side="right")
        out["pool_sizes"][str(delay)] = np.quantile(sizes, [0, 0.5, 0.95, 1])
    print("ready", len(q), len(ids), out["pool_sizes"], flush=True)
    for n in args.sizes:
        catalog = arr("catalog")[:n]
        static = catalog[np.argsort(-arr("counts")[3, catalog], kind="stable")[:50]]
        for name in ("z64", "content"):
            start = time.perf_counter()
            key = f"{name}_{n}"
            features = arr(key).astype("f4")
            query = unit(histories(q, ptr, rid, act, features))
            pool = unit(features[ids])
            del features
            result = retrieve_both(query, when, pool, first[ids])
            dynamic = np.where(result >= 0, ids[result.clip(min=0)], -1)
            np.savez(root / f"{key}.npz", users=q[:, 0], end=q[:, 1], dynamic=dynamic)
            scores = evaluate(static, dynamic, labels, when, first)
            scores["elapsed_s"] = time.perf_counter() - start
            out["experiments"][key] = scores
            print(key, scores, flush=True)
    report("cold_start_vb_addendum", out)


if __name__ == "__main__":
    main()
