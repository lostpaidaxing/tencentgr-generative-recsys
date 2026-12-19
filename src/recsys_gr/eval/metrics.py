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
