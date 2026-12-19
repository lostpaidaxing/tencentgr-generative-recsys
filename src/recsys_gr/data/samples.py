"""Query windows, click sets, request-level metrics and drift. Never condition request selection on retrieval."""

import numpy as np
from numba import njit
from scipy.stats import spearmanr

from .common import SPLITS, arr, check, qtile, read, report, save


@njit(cache=True)
def split(t, t1, t2, salt):
    if t < t1:
        return 0
    if t < t2:
        return 1 + salt
    return 3


@njit(cache=True)
def anchors(t, a, r, p, salt, t1, t2, capacity):
    # shape: user_row, exclusive_history_end, label_ptr, label_count, window
    q = np.empty((capacity, 5), np.int32)
    y = np.empty(capacity, np.int32)
    nq = ny = 0
    for u in range(len(p) - 1):
        k = p[u]
        while k < p[u + 1]:
            j = k + 1
            while j < p[u + 1] and t[j] == t[k]:
                j += 1
            n = 0
            if k > p[u]:
                for h in range(k, j):
                    if a[h] == 2:
                        n += 1
            if n:
                w = split(t[k], t1, t2, salt[u])
                if w and nq > 0 and q[nq - 1, 0] == u and q[nq - 1, 4] == w:
                    nq -= 1
                    ny = q[nq, 2]
                q[nq, 0] = u
                q[nq, 1] = k
                q[nq, 2] = ny
                q[nq, 3] = n
                q[nq, 4] = w
                nq += 1
                for h in range(k, j):
                    if a[h] == 2:
                        y[ny] = r[h]
                        ny += 1
            k = j
    return q[:nq], y[:ny]


def coverage(q, y, rank, n):
    slot = rank[y]
    ok = (slot >= 0) & (slot < n)
    out = {}
    hits = np.logical_or.reduceat(ok, q[:, 2])
    targets = np.add.reduceat(ok, q[:, 2], dtype=np.int64)
    for w, name in enumerate(SPLITS):
        s = q[:, 4] == w
        out[name] = {
            "requests": int(s.sum()),
            "targets": int(q[s, 3].sum()),
            "covered": int(hits[s].sum()),
            "reachable": int(targets[s].sum()),
            "request_rate": float(hits[s].mean()) if s.any() else 0,
            "target_rate": float(targets[s].sum() / q[s, 3].sum()) if s.any() else 0,
        }
    return out


@njit(cache=True)
def recent(q, y, p, r, a, rank, n, reps, t):
    stats = np.zeros((4, 6), np.int64)
    for u, end, lo, sz, w in q:
        if w == 0:
            continue
        start = p[u]
        h = 0
        picked = np.empty(50, np.int32)
        keep = 0
        hit = False
        last = start
        for k in range(end - 1, start - 1, -1):
            if reps[k] == 1:
                keep += 1
                last = max(k, last)
            rid = r[k]
            if h == 50 or a[k] != 1 or rank[rid] < 0 or rank[rid] >= n:
                continue
            exists = False
            for j in range(h):
                if picked[j] == rid:
                    exists = True
            if exists:
                continue
            picked[h] = rid
            h += 1
            for j in range(lo, lo + sz):
                if rid == y[j]:
                    hit = True
        stats[w, 0] += hit
        stats[w, 1] += h
        stats[w, 2] += end - start
        stats[w, 3] += keep
        stats[w, 4] += t[end - 1] - t[start]
        stats[w, 5] += t[last] - t[start]
    return stats


@njit(cache=True)
def drift(t, a, r, p, salt, rank, t1, t2, max_t):
    clicks = np.zeros((3, 200000), np.int32)
    for u in range(len(p) - 1):
        for k in range(p[u], p[u + 1]):
            j = rank[r[k]]
            if j < 0 or j >= 200000 or a[k] != 2:
                continue
            if t[k] < t1:
                clicks[0, j] += 1
            elif t[k] >= t2:
                clicks[2, j] += 1
            elif salt[u]:
                clicks[1, j] += 1
    return clicks


def target_counts(q, y, rank, number):
    # Request groups are contiguous within a user, never globally sorted by fold.
    chosen = np.repeat(q[:, 4] == 0, q[:, 3])
    train_slots = rank[y[chosen]]
    check((train_slots >= 0).all(), "train target absent from snapshot")
    return np.bincount(train_slots, minlength=number)


def samples():
    t, a, r, p, salt, rank, reps = map(
        arr, ["ts", "act", "hist_row", "ptr", "rank_val", "rank", "consec_exp_cnt"]
    )
    info = read("events")
    t1, t2 = info["cuts"]
    q, y = anchors(t, a, r, p, salt, t1, t2, info["clicks"])
    save("requests", q)
    save("targets", y)
    out = {str(n): coverage(q, y, rank, n) for n in (200000, 500000, len(arr("catalog")))}
    f = target_counts(q, y, rank, len(arr("catalog")))
    for size in (200000, 500000):
        check(f[:size].sum() == out[str(size)]["train"]["reachable"], "LogQ count mismatch")
    save("train_target_freq", f)
    for n in [200000, 500000]:
        prior = (f[:n] + 1) / (f[:n].sum() + n)
        save(f"logq_{n}", np.log(0.9 * prior + 0.1 / n).astype("f4"))
    stats = recent(q, y, p, r, a, rank, 200000, reps, t)
    vb = q[q[:, 4] == 2]
    hot = arr("counts")[3, arr("catalog")[:200000]]
    top = arr("catalog")[:200000][np.argsort(-hot, kind="stable")[:50]]
    save("top50", top)
    match = np.logical_or.reduceat(np.isin(y, top), q[:, 2])
    out["vb_b0"] = {
        "hot": float(match[q[:, 4] == 2].mean()),
        "recent": stats[2, 0] / len(vb),
        "recent_k": stats[2, 1] / len(vb),
        "raw_length": stats[2, 2] / len(vb),
        "fold_length": stats[2, 3] / len(vb),
        "raw_span_s": stats[2, 4] / len(vb),
        "fold_span_s": stats[2, 5] / len(vb),
    }
    stats50 = recent(q, y, p, r, a, rank, 500000, reps, t)
    top50 = arr("catalog")[:500000]
    top50 = top50[np.argsort(-arr("counts")[3, top50], kind="stable")[:50]]
    match50 = np.logical_or.reduceat(np.isin(y, top50), q[:, 2])
    out["vb_b0_500000"] = {
        "hot": float(match50[q[:, 4] == 2].mean()),
        "recent": stats50[2, 0] / len(vb),
        "recent_k": stats50[2, 1] / len(vb),
    }
    # Drift uses only validation-selection and test requests, never V-A.
    z = q[(q[:, 4] == 2) | (q[:, 4] == 3)]
    period = (t[z[:, 1]] - t1) * 10 // (info["time"][-1] - t1 + 1)
    levels = np.minimum.reduceat(np.where(rank[y] < 0, 2**31 - 1, rank[y]), q[:, 2])[
        (q[:, 4] == 2) | (q[:, 4] == 3)
    ]
    new = np.add.reduceat(rank[y] < 0, q[:, 2], dtype=np.int64)[(q[:, 4] == 2) | (q[:, 4] == 3)]
    out["drift"] = []
    for h in range(10):
        mask = period == h
        if mask.any():
            out["drift"].append(
                [
                    h,
                    int(mask.sum()),
                    float((levels[mask] < 200000).mean()),
                    float((levels[mask] < 500000).mean()),
                    float(new[mask].sum() / z[mask, 3].sum()),
                ]
            )
    clicks = drift(t, a, r, p, salt, rank, t1, t2, info["time"][-1])
    out["corr"] = spearmanr(clicks.T).statistic
    out["groups"] = len(q)
    out["eval_targets"] = len(y)
    out["vb_lengths"] = qtile(vb[:, 1] - p[vb[:, 0]])
    check(np.all(q[:, 1] > p[q[:, 0]]), "anchor boundary")
    report("samples", out)


if __name__ == "__main__":
    samples()
