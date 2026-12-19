"""Slot-space evaluation. Flat targets include one -1 per unreachable RID."""

import numpy as np


def retrieval(pred, targets, lengths, click_users):
    """Return aggregates and aligned per-request hits for paired inference."""
    pred, targets, lengths, pop = map(np.asarray, (pred, targets, lengths, click_users))
    n = len(pop)
    if (
        pred.ndim != 2
        or lengths.shape != (len(pred),)
        or not len(pred)
        or any(a.dtype.kind not in "iu" for a in (pred, targets, lengths, pop))
        or np.any(lengths <= 0)
        or targets.shape != (int(lengths.sum()),)
        or pop.ndim != 1
        or not n
        or np.any(pop < 0)
    ):
        raise ValueError("invalid request, label or popularity shape/value")
    for x in (pred, targets):
        if (x < -1).any() or (x >= n).any():
            raise ValueError("invalid slot")
    top = pred[:, :50]
    ordered = np.sort(top, axis=1)
    if np.any((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)):
        raise ValueError("duplicate recommendation")
    starts = lengths.cumsum() - lengths
    rows = np.repeat(np.arange(len(pred)), lengths)
    valid = targets >= 0
    match = (top[rows] == targets[:, None]) & valid[:, None]
    good = match.any(1)
    covered = np.logical_or.reduceat(valid, starts)
    count = np.add.reduceat(good, starts, dtype=np.int64)
    hits = count > 0
    full = float(hits.mean())
    cov = float(covered.mean())
    incat = float(hits[covered].mean()) if covered.any() else 0.0
    if not abs(full - cov * incat) < 1e-6:
        raise AssertionError("coverage decomposition failed")
    discount = 1 / np.log2(np.arange(2, 12))
    dcg = np.add.reduceat(match[:, :10] @ discount[: min(10, top.shape[1])], starts)
    ideal = discount.cumsum()[np.minimum(lengths, 10) - 1]
    freq = pop[targets[valid]]
    buckets = {}
    for name, lo, hi in (
        ("0", 0, 0),
        ("1-3", 1, 3),
        ("4-50", 4, 50),
        ("4-5", 4, 5),
        ("6-50", 6, 50),
        ("51+", 51, np.inf),
    ):
        mask = (freq >= lo) & (freq <= hi)
        hit = good[valid][mask]
        buckets[name] = {
            "targets": len(hit),
            "hits": int(hit.sum()),
            "hr50": float(hit.mean()) if len(hit) else None,
        }
    return {
        "requests": len(hits),
        "hits": int(hits.sum()),
        "covered": int(covered.sum()),
        "coverage": cov,
        "full_hr50": full,
        "in_catalog_hr50": incat,
        "recall50": float((count / lengths).mean()),
        "ndcg10": float((dcg / ideal).mean()),
        "mean_returned": float((top >= 0).sum(1).mean()),
        "targets": len(targets),
        "out_of_catalog": int((~valid).sum()),
        "in_catalog_buckets": buckets,
    }, hits


def preferences(request, positive, negative):
    """Request id identifies a shared context. Ties get half credit."""
    request, pos, neg = map(np.asarray, (request, positive, negative))
    if (
        pos.ndim != 1
        or not len(pos)
        or neg.shape != pos.shape
        or request.shape != pos.shape
        or not np.isfinite(pos).all()
        or not np.isfinite(neg).all()
    ):
        raise ValueError("expected nonempty, finite comparison scores")
    win = (pos > neg) + 0.5 * (pos == neg)
    _, inv, counts = np.unique(request, return_inverse=True, return_counts=True)
    return {
        "pairs": len(win),
        "contexts": len(counts),
        "win_rate": float(win.mean()),
        "tie_rate": float((pos == neg).mean()),
        "gauc": float((np.bincount(inv, win) / counts).mean()),
    }


def paired_bootstrap(users, treatment, control, draws=1000, seed=42):
    """Resample whole users, retaining the original row-weighted estimand."""
    users = np.asarray(users)
    a, b = np.asarray(treatment, float), np.asarray(control, float)
    if (
        users.ndim != 1
        or not len(users)
        or a.shape != users.shape
        or b.shape != users.shape
        or not np.isfinite(a - b).all()
        or draws < 1
    ):
        raise ValueError("expected aligned, finite pairs")
    ids, inv, count = np.unique(users, return_inverse=True, return_counts=True)
    delta = np.bincount(inv, a - b)
    rng = np.random.default_rng(seed)
    values = np.empty(draws)
    for i in range(draws):
        choice = rng.integers(len(ids), size=len(ids))
        values[i] = delta[choice].sum() / count[choice].sum()
    return {
        "delta": float((a - b).mean()),
        "ci95": np.quantile(values, [0.025, 0.975]).tolist(),
        "users": len(ids),
        "draws": draws,
        "seed": seed,
    }


def _array(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def pool_oracle(slots, targets, valid=None):
    """Padded slot arrays [requests, candidates] and [requests, positives]."""
    x, y = map(_array, (slots, targets))
    if y.ndim == 1:
        y = y[:, None]
    if x.ndim != 2 or y.ndim != 2 or not len(x) or len(x) != len(y):
        raise ValueError("pool alignment")
    v = x >= 0 if valid is None else _array(valid)
    if v.shape != x.shape or v.dtype != bool or (v & (x < 0)).any():
        raise ValueError("invalid slots")
    s = np.sort(np.where(v, x, -1), axis=1)
    if ((s[:, 1:] >= 0) & (s[:, 1:] == s[:, :-1])).any():
        raise ValueError("duplicate candidate")
    pos = v & (x[:, :, None] == y[:, None, :]).any(2)
    hits = pos.any(1)
    mixed = hits & (v & ~pos).any(1)
    return {
        "requests": len(x),
        "hits": hits,
        "oracle": float(hits.mean()),
        "empty": int((~v.any(1)).sum()),
        "no_positive": int((~hits).sum()),
        "unsupervised": int((~mixed).sum()),
        "supervised": int(mixed.sum()),
        "mean_size": float(v.sum(1).mean()),
    }


def trace_survival(trace, slots, targets, sid):
    """Per-request flags for streaming aggregation, independent of final beam order."""
    y, codes, items = map(_array, (targets, sid, slots))
    if y.ndim == 1:
        y = y[:, None]
    if len(trace) != 3 or codes.shape != (len(codes), 3) or (y >= len(codes)).any():
        raise ValueError("SID layout")
    pool_oracle(items, y)
    truth = codes[np.where(y >= 0, y, 0)]
    out = {}
    for level, (p, s) in enumerate(trace, 1):
        p, s = map(_array, (p, s))
        if p.shape != (*s.shape, level) or len(s) != len(y):
            raise ValueError("beam shape")
        ok = (p[:, :, None, :] == truth[:, None, :, :level]).all(-1) & (y[:, None, :] >= 0)
        survived = ok.any(2) & np.isfinite(s)
        out[f"l{level}"] = survived.any(1)
        if level == 3:
            rank = np.argsort(-np.where(np.isfinite(s), s, -np.inf), axis=1, kind="stable")
            for k in (50, 100):
                out[f"path{k}"] = np.take_along_axis(survived, rank[:, :k], 1).any(1)
    for k in (10, 50, 100):
        out[f"item{k}"] = ((items[:, :k, None] == y[:, None, :]) & (y[:, None, :] >= 0)).any((1, 2))
    out["path_only"] = out["path50"] & ~out["item50"]
    out["item_only"] = out["item50"] & ~out["path50"]
    return out


def _repeat_indices(start, count):
    return np.repeat(start, count) + np.arange(count.sum()) - np.repeat(count.cumsum() - count, count)


def bucket_transition(ptr, ts, rid, act, q, targets, t1, *, recent=1, final_cut=None):
    """Adjacent click seconds on training RIDs, distinct other users only.

    targets is flat in q order, including out-of-catalog items. Return -1 for no
    prior clicks, 0 for unsupported, 1 for weak, >=2 for strong support.
    """
    ptr, ts, rid, act, q, targets = map(np.asarray, (ptr, ts, rid, act, q, targets))
    users, end, lengths = q[:, 0], q[:, 1], q[:, 3]
    if (
        recent < 1
        or not len(q)
        or np.any((users < 0) | (users >= len(ptr) - 1))
        or np.any((end <= ptr[users]) | (end >= ptr[users + 1]))
        or np.any(ts[end - 1] >= ts[end])
        or np.any(ts[end] < t1)
        or np.any(q[:, 4] != (2 if final_cut is None else 3))
        or (final_cut is not None and (final_cut <= t1 or np.any(ts[end] < final_cut)))
        or np.any(lengths < 1)
        or len(targets) != lengths.sum()
        or (targets < 0).any()
    ):
        raise ValueError("unaligned evaluation request or labels")
    # Only the query prefix can supply the source. Training edges stop at T1.
    clicks = np.flatnonzero((act == 2) & (ts < ts[end].max()))
    uid = np.searchsorted(ptr, clicks, "right") - 1
    support = np.full(len(targets), -1, np.int32)
    if len(clicks):
        starts = np.flatnonzero(np.r_[True, (np.diff(uid) != 0) | (np.diff(ts[clicks]) != 0)])
        sizes = np.diff(np.r_[starts, len(clicks)])
        owners = uid[starts]
        a = np.flatnonzero((np.diff(owners) == 0) & (ts[clicks[starts[1:]]] < t1))
        i = np.repeat(a, sizes[a])
        source = np.repeat(_repeat_indices(starts[a], sizes[a]), sizes[i + 1])
        dest = _repeat_indices(starts[i + 1], sizes[i + 1])

        def key(x, y):
            if np.any(x < 0) or np.any(y < 0) or np.any(x >= 2**31) or np.any(y >= 2**31):
                raise ValueError("expected nonnegative item row IDs")
            return (x.astype(np.int64) << 32) + y

        edge = key(rid[clicks[source]], rid[clicks[dest]])
        who = uid[source]
        order = np.lexsort((who, edge))
        edge, who = edge[order], who[order]
        if len(edge):
            unique = np.r_[True, (np.diff(edge) != 0) | (np.diff(who) != 0)]
            edge, who = edge[unique], who[unique]
        rows = np.repeat(np.arange(len(q)), lengths)
        last = np.searchsorted(clicks[starts], end) - 1
        for j in range(recent):
            group = last[rows] - j
            ix = np.flatnonzero((group >= 0) & (owners[group.clip(min=0)] == users[rows]))
            width = sizes[group[ix]]
            target = np.repeat(ix, width)
            pos = _repeat_indices(starts[group[ix]], width)
            keys = key(rid[clicks[pos]], targets[target])
            lo, hi = np.searchsorted(edge, keys), np.searchsorted(edge, keys, "right")
            count = hi - lo
            for h in np.flatnonzero(count):
                count[h] -= int((who[lo[h] : hi[h]] == users[rows[target[h]]]).any())
            np.maximum.at(support, target, count)
    request = np.maximum.reduceat(support, lengths.cumsum() - lengths)
    return {"target": support, "request": request, "bucket": np.minimum(request, 2)}
