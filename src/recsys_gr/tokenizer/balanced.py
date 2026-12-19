"""Deterministic confidence-first transport with per-code and per-prefix capacity."""

import numpy as np
from numba import njit

from ..data.calibrate import _sums

GROUPS = ("g0", "g1", "g2", "g2m", "g3")


@njit(cache=True)
def _margin(d):
    out = np.empty(len(d), np.float32)
    for i in range(len(d)):
        low = second = np.inf
        for v in d[i]:
            if v < low:
                low, second = v, low
            elif v < second:
                second = v
        out[i] = low - second
    return out


@njit(cache=True)
def _transport(d, order, capacity, prefix, usage, limit):
    k = d.shape[1]
    counts = np.zeros(k, np.int32)
    labels = np.empty(len(d), np.int32)
    spills = 0
    for i in order:
        p = prefix[i]
        best = backup = -1
        value = alternative = np.inf
        for j in range(k):
            if limit and usage[p, j] >= limit:
                continue
            v = d[i, j]
            if v < alternative:
                alternative, backup = v, j
            if counts[j] < capacity and v < value:
                value, best = v, j
        if best < 0:
            # An already full prefix cannot be freed by violating a leaf cap.
            if backup < 0:
                raise ValueError("infeasible prefix capacity")
            best = backup
            spills += 1
        labels[i] = best
        counts[best] += 1
        if limit:
            usage[p, best] += 1
    return labels, spills


def allocate(x, book, prefix=None, usage=None, limit=0, balanced=True):
    k = len(book)
    if not len(x):
        return np.empty(0, "i4"), 0
    dist = x @ book.T
    dist *= -2
    dist += (book * book).sum(1)
    if not limit:
        prefix = np.zeros(len(x), "i4")
        usage = np.zeros((1, k), "i4")
    cap = (len(x) + k - 1) // k if balanced else len(x)
    return _transport(dist, np.argsort(_margin(dist), kind="stable"), cap, prefix, usage, limit)


def fit(x, k, steps, seed):
    if len(x) < k or steps < 1 or k < 2:
        raise ValueError("insufficient real inputs, codes or iterations")
    book = x[np.random.default_rng(seed).choice(len(x), k, replace=False)].copy()
    for _ in range(steps):
        idx, _ = allocate(x, book)
        counts = np.bincount(idx, minlength=k)
        sums = _sums(x, idx, k)
        active = counts > 0
        book[active] = sums[active] / counts[active, None]
        if not active.all():
            err = ((x - book[idx]) ** 2).sum(1)
            book[~active] = x[np.argsort(-err, kind="stable")[: (~active).sum()]]
    return book


def level(x, real, prefix, depth, k, steps, seed, leaf_cap):
    # Freeze real assignments before placing imputed items. They never affect fitting.
    fit_x = x[real]
    book = fit(fit_x, k, steps, seed)
    code = np.empty(len(x), "i4")
    second_cap = min(64, leaf_cap * k)
    parent_limit = (second_cap * k, second_cap, leaf_cap)[depth]
    usage = np.zeros((k**depth, k), "i4")
    code[real], spills = allocate(fit_x, book, prefix[real], usage, parent_limit)
    code[~real], _ = allocate(x[~real], book, prefix[~real], usage, parent_limit, False)
    return code, book, spills


def quantize(z, real, ctx, gates, *, k=256, steps=8, seed=42, alpha=0.5, leaf_cap=8):
    if real.dtype != np.bool_ or z.shape != ctx.shape or len(real) != len(z) or not 0 <= alpha <= 0.5:
        raise ValueError("input or gate scale")
    if leaf_cap < 1 or len(z) > k * k * min(64, k * leaf_cap):
        raise ValueError("infeasible catalog size")
    zeros = np.zeros(len(z), "i4")
    first, b0, s0 = level(z, real, zeros, 0, k, steps, seed, leaf_cap)
    residual = z - b0[first]
    delta = alpha * np.linalg.norm(residual, axis=1, keepdims=True) * ctx
    for group in GROUPS:
        g = gates[group]
        if not (g.shape == (len(z),) and np.all((g >= 0) & (g <= 1))):
            raise ValueError("invalid gate")
        x = residual.copy() if group == "g0" else residual + delta * g[:, None]
        codes = [first]
        books = [b0]
        spills = [s0]
        prefix = first
        for depth in (1, 2):
            code, book, nspill = level(x, real, prefix, depth, k, steps, seed + depth, leaf_cap)
            prefix = prefix * k + code
            codes.append(code)
            books.append(book)
            spills.append(nspill)
            x -= book[code]
        yield (
            group,
            np.stack(codes, 1).astype("u2"),
            np.stack(books),
            spills,
            float((x * x).sum(1).mean()),
        )


def gate_table(a, b, g2m, g):
    n = (a + b).astype("f4")
    zero = np.zeros_like(n)
    return {"g0": zero, "g1": zero, "g2": n / (n + 10), "g2m": g2m, "g3": g}
