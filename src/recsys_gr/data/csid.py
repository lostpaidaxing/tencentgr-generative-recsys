"""Split-user leave-one-out centroids and provisional data-stage SID collision checks."""

import numpy as np
from numba import njit

from .calibrate import assign, fit_level
from .common import SPLITS, arr, check, qtile, read, report, save, unit
from .preferences import common_pairs


@njit(cache=True)
def context(t, r, a, p, salt, rank, n, z, cut):
    d = z.shape[1]
    sums = np.zeros((2, n, d), np.float32)
    cnt = np.zeros((2, n), np.int32)
    seen = np.zeros(len(z), np.int32)
    mu = np.zeros(d, np.float64)
    num = 0
    for u in range(len(p) - 1):
        total = np.zeros(d, np.float32)
        keys = np.empty(p[u + 1] - p[u], np.int32)
        width = 0
        for j in range(p[u], p[u + 1]):
            if t[j] >= cut:
                break
            rid = r[j]
            if a[j] == 2 and seen[rid] != u + 1:
                seen[rid] = u + 1
                keys[width] = rid
                width += 1
                total += z[rid]
        if width < 2:
            continue
        for j in range(width):
            rid = keys[j]
            slot = rank[rid]
            if 0 <= slot < n:
                side = salt[u]
                cnt[side, slot] += 1
                for l in range(d):
                    x = (total[l] - z[rid, l]) / (width - 1)
                    sums[side, slot, l] += x
                    mu[l] += x
                num += 1
    return sums, cnt, (mu / max(num, 1)).astype(np.float32)


def gates(sums, cnt, mu, kappa=10.0):
    n = cnt.sum(0)
    raw = sums / np.maximum(cnt[:, :, None], 1).astype("f4") - mu
    both = sums.sum(0) / np.maximum(n[:, None], 1).astype("f4") - mu
    both[n == 0] = 0
    raw[cnt == 0] = 0
    a, b = unit(raw[0]), unit(raw[1])
    c = unit(both)
    mask = (
        (cnt.min(0) >= 2)
        & (np.linalg.norm(raw, axis=2).min(0) > 1e-7)
        & (np.linalg.norm(both, axis=1) > 1e-7)
    )
    s = np.where(mask, np.clip((a * b).sum(1), 0, 1), 0.0)
    strength = (n / (n + kappa)).astype("f4")
    return {
        "c_a": a,
        "c_b": b,
        "c": c,
        "n_a": cnt[0],
        "n_b": cnt[1],
        "m": mask,
        "s": s,
        "g": strength * s,
        "g2m": strength * mask,
        "mu": mu,
    }


def gate_report(n, rank, rids, ctrl):
    g, m, s = ctrl["g"], ctrl["m"], ctrl["s"]
    active = g > 0
    pop = arr("counts")[2, rids]
    bins = np.searchsorted([0, 3, 5, 50], pop)
    result = {
        "eligible": int(m.sum()),
        "positive": int(active.sum()),
        "s_quantiles": qtile(s[m]),
        "g_quantiles": qtile(g[m]),
        "buckets": [],
    }
    y = arr("targets")
    q = arr("requests")
    ix = rank[y]
    valid = (ix >= 0) & (ix < n)
    b = np.where(valid, bins[ix.clip(0, n - 1)], 5)
    pos = valid & active[ix.clip(0, n - 1)]
    reach = np.logical_or.reduceat(pos, q[:, 2])
    result["requests_with_g"] = {name: int(reach[q[:, 4] == w].sum()) for w, name in enumerate(SPLITS)}
    for j in range(6):
        group = bins == j
        req = np.logical_or.reduceat(b == j, q[:, 2])
        result["buckets"].append(
            [int(group.sum()), int(m[group].sum()), int(active[group].sum())]
            + [int(req[q[:, 4] == w].sum()) for w in range(4)]
        )
    return result


def build(n, kappa=10.0):
    t, r, a, p, salt, rank = map(arr, ["ts", "hist_row", "act", "ptr", "csid_ab", "rank"])
    rids = arr("catalog")[:n]
    z = arr(f"z64_{n}").astype("f4")
    sums, cnt, mu = context(t, r, a, p, salt, rank, n, z, read("events")["cuts"][0])
    del z
    out = gates(sums, cnt, mu, kappa)
    for name, x in out.items():
        save(f"{name}_{n}", x)
    report(f"gates_{n}", dict(kappa=kappa, **gate_report(n, rank, rids, out)))


def proxy(n, alpha=0.5):
    # Fixed-budget, unbalanced 3 x 256 residual K-means diagnostic, not the final M2.
    slot = arr("catalog")[:n]
    present = arr("has_text")[slot]
    z = arr(f"z64_{n}")[slot].astype("f4")
    ix = np.random.default_rng(42).choice(
        np.flatnonzero(present), min(32768, present.sum()), replace=False
    )
    e = fit_level(z[ix], np.random.default_rng(90), steps=10)
    first = assign(z, e)
    res = z - e[first]
    info = {}
    sids = []
    for tag in ["g0", "g3"]:
        x = res.copy()
        if tag == "g3":
            x += (
                alpha * arr(f"g_{n}")[:, None] * np.linalg.norm(x, axis=1, keepdims=True) * arr(f"c_{n}")
            )
        sid = np.empty((n, 3), "u2")
        sid[:, 0] = first
        books = [e]
        for level in (1, 2):
            cb = fit_level(x[ix], np.random.default_rng(90 + level), steps=10)
            sid[:, level] = assign(x, cb)
            x -= cb[sid[:, level]]
            books.append(cb)
        save(f"pilot_{tag}_sid_{n}", sid)
        save(f"pilot_{tag}_books_{n}", np.stack(books))
        label = sid.astype("i4") @ np.array([65536, 256, 1], "i4")
        _, rev, count = np.unique(label, return_inverse=True, return_counts=True)
        info[tag] = {
            "collision": 1 - len(count) / n,
            "leaves": len(count),
            "largest": count.max(),
            "missing_largest": count[rev[~present]].max(initial=0),
            "missing_unique": len(np.unique(label[~present])),
            "real_collision": 1 - len(np.unique(label[present])) / present.sum(),
        }
        sids.append(sid)
    rows = arr(f"pairs_{n}")
    ok, levels = common_pairs(rows, arr("hist_row"), arr("rank"), *sids)
    save(f"pilot_common_{n}", ok)
    save(f"pilot_levels_{n}", levels)
    check(np.array_equal(levels[ok, 0] == 1, levels[ok, 1] == 1), "first code changed")
    for w in (0, 2, 3):
        mask = rows[:, 4] == w
        transitions = np.bincount(levels[mask, 0] * 4 + levels[mask, 1], minlength=16).reshape(4, 4)
        info[SPLITS[w]] = {"common": int((mask & ok).sum()), "transitions": transitions}
    report(f"pilot_{n}", dict(alpha=alpha, **info))


if __name__ == "__main__":
    for size in (200000, 500000):
        build(size)
        proxy(size)
