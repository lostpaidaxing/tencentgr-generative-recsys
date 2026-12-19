"""Training snapshot diagnostics and an oracle with the target leaf supplied."""

import numpy as np


def _codes(sid, k):
    sid = np.asarray(sid)
    if (
        not np.issubdtype(sid.dtype, np.integer)
        or sid.ndim != 2
        or sid.shape[1] != 3
        or not len(sid)
        or k < 2
        or (sid < 0).any()
        or (sid >= k).any()
    ):
        raise ValueError("expected nonempty [M,3] bounded codes")
    return sid.astype(np.int64, copy=False)


def token_entropy(sid, weights=None, k=256):
    """Per-level entropy in nats. Use counts[3,catalog] for PAT or counts[2,catalog] for users."""
    codes = _codes(sid, k)
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        if (
            weights.shape != (len(codes),)
            or not np.isfinite(weights).all()
            or (weights < 0).any()
            or weights.sum() <= 0
        ):
            raise ValueError("invalid token mass")
    result = []
    for level in codes.T:
        mass = np.bincount(level, weights=weights, minlength=k)
        p = mass[mass > 0] / mass.sum()
        result.append(-np.dot(p, np.log(p)))
    return np.asarray(result)


def prefix_pair_rate(sid, k=256):
    """Probability two distinct items drawn without replacement share each prefix."""
    codes = _codes(sid, k)
    n = len(codes)
    if n < 2:
        raise ValueError("two items required")
    rates = []
    key = 0
    for level in codes.T:
        key = key * k + level
        counts = np.unique(key, return_counts=True)[1].astype(np.int64)
        rates.append((counts @ (counts - 1)) / (n * (n - 1)))
    return np.asarray(rates)


def leaf_conditional_audit(sid, catalog, users, targets, *, tau=0.1, atol=1e-5, k=256, batch=1024):
    """One row per reachable target. Fractional credit for tied maxima in scaled logits."""
    codes = _codes(sid, k)
    catalog = np.asarray(catalog)
    users = np.asarray(users)
    targets = np.asarray(targets)
    if (
        tau <= 0
        or batch < 1
        or atol < 0
        or targets.ndim != 1
        or not np.issubdtype(targets.dtype, np.integer)
        or (targets < 0).any()
        or (targets >= len(codes)).any()
        or catalog.ndim != 2
        or len(catalog) != len(codes)
        or users.shape != (len(targets), catalog.shape[1])
    ):
        raise ValueError("check target slots and content shapes")
    key = codes @ np.array([k * k, k, 1])
    order = np.argsort(key, kind="stable")
    _, owner, size = np.unique(key, return_inverse=True, return_counts=True)
    ptr = np.r_[0, size.cumsum()]
    leaf = owner[targets]
    sizes = size[leaf]
    credit = np.empty(len(targets))
    nll = np.empty(len(targets))

    def unit(x):
        x = x.astype("f4")
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

    for i in range(0, len(targets), batch):
        rows = slice(i, i + batch)
        offsets = np.arange(sizes[rows].max())
        valid = offsets < sizes[rows, None]
        slots = order[ptr[leaf[rows], None] + np.where(valid, offsets, 0)]
        logits = (unit(catalog[slots]) * unit(users[rows])[:, None]).sum(-1) / tau
        logits[~valid] = -np.inf
        logits -= logits.max(1, keepdims=True)
        true = logits[(slots == targets[rows, None]) & valid]
        credit[rows] = (true >= -atol) / (logits >= -atol).sum(1)
        nll[rows] = np.log(np.exp(logits).sum(1)) - true
    multi = sizes > 1
    return {
        "leaf_size": sizes,
        "top1": credit,
        "nll": nll,
        "multi_count": int(multi.sum()),
        "multi_top1": float(credit[multi].mean()) if multi.any() else None,
        "mean_nll": float(nll.mean()) if len(nll) else None,
    }
