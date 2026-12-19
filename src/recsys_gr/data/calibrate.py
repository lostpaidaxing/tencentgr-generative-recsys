"""Train-catalog-only geometry, residual clustering and empirical Bayes imputation."""

import numpy as np
from numba import njit

from .common import ITEM_COLS, OUT, I, arr, check, new, report, unit


def moments(x, idx):
    # Stable two-pass mean and covariance. No event weighting or imputed rows.
    total = np.zeros(x.shape[1], "f8")
    for j in range(0, len(idx), 4096):
        total += x[idx[j : j + 4096]].sum(axis=0, dtype=np.float64)
    mean = (total / len(idx)).astype("f4")
    cov = np.zeros((x.shape[1],) * 2, "f8")
    for j in range(0, len(idx), 4096):
        z = x[idx[j : j + 4096]].astype("f4") - mean
        cov += z.T @ z
    vals, vec = np.linalg.eigh(cov / (len(idx) - 1))
    vec = vec[:, ::-1]
    vec *= np.where(vec[np.abs(vec).argmax(0), np.arange(len(vec))] < 0, -1.0, 1.0)
    return mean, vec.astype("f4"), np.maximum(vals[::-1], 0.0)


def basis(vec, vals, rho, dim=128, gamma=0.05, skip=0):
    sl = slice(skip, skip + dim)
    weights = (vals[sl] + gamma * max(vals.mean(), 1e-12)) ** (-rho / 2)
    return np.ascontiguousarray(vec[:, sl] * weights.astype("f4"))


def transform(x, mean, w):
    return unit((x.astype("f4") - mean) @ w)


@njit(cache=True)
def _sums(x, k, n):
    out = np.zeros((n, x.shape[1]), np.float32)
    for j in range(len(x)):
        for h in range(x.shape[1]):
            out[k[j], h] += x[j, h]
    return out


def assign(x, centroids):
    dist = (centroids**2).sum(axis=1)
    out = np.empty(len(x), "i4")
    for i in range(0, len(x), 4096):
        out[i : i + 4096] = (dist - 2 * (x[i : i + 4096] @ centroids.T)).argmin(axis=1)
    return out


def fit_level(x, rng, steps=5, words=256):
    c = x[rng.choice(len(x), words, replace=False)].copy()
    for j in range(steps):
        k = assign(x, c)
        ct = np.bincount(k, minlength=words)
        sums = _sums(x, k, words)
        c[ct > 0] = sums[ct > 0] / ct[ct > 0, None]
        if (ct == 0).any():
            err = ((x - c[k]) ** 2).sum(1)
            n = int((ct == 0).sum())
            c[ct == 0] = x[np.argpartition(-err, n - 1)[:n]]
    return c


def evaluate(z, base_top, field):
    # Fixed train/eval item split shared across every method.
    rng = np.random.default_rng(271)
    train = z[:16384].copy()
    x = z[16384:].copy()
    dots = x[:512] @ x[512:].T
    top = np.argpartition(-dots, 9, axis=1)[:, :10]
    retain = (
        1.0 if base_top is None else float((top[:, :, None] == base_top[:, None, :]).any(axis=2).mean())
    )
    ref = field[16384:]
    match = (ref[512:][top] == ref[:512, None]) & (ref[:512, None] >= 0)
    cos = (x[::2] * x[1::2]).sum(axis=1)
    # Participation ratio of the uncentered second moment, normalized by d.
    gram = x.T @ x / len(x)
    iso = float(np.trace(gram) ** 2 / ((gram * gram).sum() * x.shape[1]))
    sk = np.zeros(len(x), "i4")
    for layer in range(3):
        c = fit_level(train, rng)
        train -= c[assign(train, c)]
        a = assign(x, c)
        x -= c[a]
        sk = sk * 256 + a
    pop = np.bincount(np.unique(sk, return_inverse=True)[1])
    return {
        "dim": z.shape[1],
        "cos_mean": float(cos.mean()),
        "cos_std": float(cos.std()),
        "iso": iso,
        "neighbor_retention": retain,
        "proxy_match": float(match.mean()),
        "collision": 1 - len(pop) / len(x),
        "max_leaf": int(pop.max()),
    }, top


def category_prior(raw, idx, field, strength=20):
    # Keep original positive category IDs; 0 represents missing in this local lookup.
    ids = field[idx]
    groups = np.unique(ids[ids >= 0])
    loc = np.searchsorted(groups, ids) + 1
    loc[ids < 0] = 0
    center = np.zeros((len(groups) + 1, raw.shape[1]), "f4")
    for j in range(0, len(idx), 4096):
        batch = raw[idx[j : j + 4096]].astype("f4")
        np.add.at(center, loc[j : j + 4096], batch)
    global_mean = center.sum(axis=0, dtype="f8") / len(idx)
    count = np.bincount(loc, minlength=len(center))
    center[:] = (center + strength * global_mean) / (count[:, None] + strength)
    center[0] = global_mean
    return groups, center


def fallback(mean, centers, w):
    # Centering annihilates the global mean. Back off to the direction of mean
    # under the uncentered projection, and last to a fixed unit axis.
    z = transform(centers, mean, w)
    glob = mean @ w
    if np.linalg.norm(glob) < 1e-8:
        glob[0] = 1
    z[np.linalg.norm(z, axis=1) < 0.5] = glob / np.linalg.norm(glob)
    return z


def lookup(field, groups):
    p = np.searchsorted(groups, field)
    if not len(groups):
        return np.zeros(len(field), dtype="i4")
    return np.where((p < len(groups)) & (groups[p.clip(max=len(groups) - 1)] == field), p + 1, 0)


def select_field(raw, idx, cat):
    # Candidate high-coverage proxy fields only. No claims about their business semantics.
    result = {}
    train, hold = idx[::2], idx[1::2][:8192]
    truth = raw[hold].astype("f4")
    for field in ("100", "101", "112", "114", "116", "117", "118", "119", "120"):
        q = cat[:, ITEM_COLS.index(field)]
        if (q[idx] >= 0).mean() < 0.95 or len(np.unique(q[idx])) > 5000:
            continue
        keys, center = category_prior(raw, train, q)
        pred = unit(center[lookup(q[hold], keys)])
        result[field] = float((truth * pred).sum(axis=1).mean())
    return max(result, key=result.get), result


def diagnostic(n, gamma=0.05, strength=20):
    raw = arr("top82")[:n]
    rid = arr("catalog")[:n]
    cat = arr("item_cat")[rid]
    present = arr("has_text")[rid]
    ids = np.flatnonzero(present)
    rng = np.random.default_rng(982)
    idx = rng.permutation(ids)
    mean, v, lam = moments(raw, ids)
    print("PCA", n, len(ids), flush=True)
    field, scores = select_field(raw, idx[:40000], cat)
    sample = idx[:49152]
    x = raw[sample].astype("f4")
    z = x - mean
    _, copies = np.unique(arr("source_hash82")[ids], return_counts=True)
    near = (x[:512] @ x[512:].T > 0.9999).any(1)
    out = {
        "candidates": n,
        "fit": len(ids),
        "field": field,
        "field_scores": scores,
        "missing": n - len(ids),
        "gamma": gamma,
        "strength": strength,
        "spectrum": {k: float(lam[:k].sum() / lam.sum()) for k in (1, 8, 32, 64, 128, 256, 512, 1024)},
        "exact_collisions": int(len(ids) - len(copies)),
        "duplicated_items": int(copies[copies > 1].sum()),
        "repeated_clusters": int((copies > 1).sum()),
        "max_identical": int(copies.max()),
        "near_sample": float(near.mean()),
        "tests": {},
    }
    settings = {"raw": None, "abtt8": None}
    for d in (64, 128):
        for rho in (0, 0.5, 1):
            settings[f"pca{d}_r{rho}"] = (d, rho)
    ref = None
    for key, cfg in settings.items():
        if key == "raw":
            e = unit(x)
        elif key == "abtt8":
            e = unit(z - (z @ v[:, :8]) @ v[:, :8].T)
        else:
            e = transform(x, mean, basis(v, lam, cfg[1], cfg[0], gamma))
        metrics, top = evaluate(e, ref, cat[sample, ITEM_COLS.index(field)])
        if ref is None:
            ref = top
        out["tests"][key] = metrics
        print(key, metrics, flush=True)
    weights = []
    for d in (64, 128):
        names = [k for k in settings if k.startswith(f"pca{d}_")]
        best = max(out["tests"][k]["neighbor_retention"] for k in names)
        eligible = [k for k in names if out["tests"][k]["neighbor_retention"] >= 0.90 * best]
        optimal = min(
            eligible,
            key=lambda k: (out["tests"][k]["collision"], -out["tests"][k]["neighbor_retention"]),
        )
        out[f"choice{d}"] = optimal
        weights.append(basis(v, lam, settings[optimal][1], d, gamma))
    del x, z, e
    keys, center = category_prior(raw, ids, cat[:, ITEM_COLS.index(field)], strength)
    w = np.column_stack(weights)
    fb = np.column_stack([fallback(mean, center, ww) for ww in weights])
    np.savez(
        OUT / f"pca_{n}.npz",
        mean=mean,
        components=v,
        eigenvalues=lam,
        W=w,
        groups=keys,
        centers=center,
        fallback=fb,
        field=field,
    )
    report("calibrate_" + str(n), out)


def materialize(n):
    rep = np.load(OUT / f"pca_{n}.npz")
    w, mean, keys, fb = (rep[k] for k in ["W", "mean", "groups", "fallback"])
    field = arr("item_cat")[:, ITEM_COLS.index(str(rep["field"]))]
    present, row = arr("has_text"), arr("emb82_row")
    raw = arr("emb82")
    content = new(f"content_{n}", "f2", (I + 1, 128))
    z64 = new(f"z64_{n}", "f2", (I + 1, 64))
    # Invert once: stream through raw storage instead of thrashing 9 GiB of random pages.
    ix = np.flatnonzero(present)
    inv = np.zeros(len(raw), "i4")
    inv[row[ix]] = ix
    for j in range(0, len(inv), 4096):
        r = inv[j : j + 4096]
        keep = r != 0
        if not keep.any():
            continue
        x = raw[j : j + 4096][keep].astype("f4")
        y = (x - mean) @ w
        content[r[keep]] = unit(y[:, 64:])
        z64[r[keep]] = unit(y[:, :64])
    miss = np.flatnonzero(~present)[1:]
    loc = lookup(field[miss], keys)
    z64[miss] = fb[loc, :64]
    content[miss] = fb[loc, 64:]
    for a in (content, z64):
        a.flush()
        for j in range(1, I + 1, 16384):
            norms = np.linalg.norm(a[j : j + 16384].astype("f4"), axis=1)
            check(np.isfinite(norms).all() and norms.min() > 0.98, "invalid feature norm")
    report(
        f"impute_{n}",
        {"missing": len(miss), "global_backoff": int((loc == 0).sum()), "offline_valid": I},
    )


if __name__ == "__main__":
    for size in (200000, 500000):
        diagnostic(size)
        materialize(size)
