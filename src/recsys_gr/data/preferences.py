"""Construct tokenization-independent comparisons using only within-window evidence."""

import numpy as np
from numba import njit

from .common import SPLITS, arr, read, report, save
from .samples import split


@njit(cache=True)
def pairs(t, r, a, p, salt, rank, n, t1, t2, margin, near, capacity, allow_prior, test_end=2**62):
    # Columns: user row, exclusive prefix end, pos event, neg event, split, is_prior.
    output = np.empty((capacity, 6), np.int32)
    audit = np.zeros((4, 2, 9), np.int64)
    size = 0
    for u in range(len(p) - 1):
        lo, hi = p[u], p[u + 1]
        k = lo
        while k < hi:
            end = k + 1
            while end < hi and t[end] == t[k]:
                end += 1
            w = split(t[k], t1, t2, salt[u])
            if w == 1 or k == lo or (end == k + 1 and not allow_prior):
                k = end
                continue
            for pos in range(k, end):
                if a[pos] != 2 or rank[r[pos]] < 0 or rank[r[pos]] >= n:
                    continue
                success = False
                for kind in range(1 + int(allow_prior)):
                    if success:
                        break
                    row = audit[w, kind]
                    right = end if kind == 0 else k
                    left = k if kind == 0 else max(lo, k - 20)
                    for neg in range(right - 1, left - 1, -1):
                        if kind == 1 and (t[k] - t[neg] > near or split(t[neg], t1, t2, salt[u]) != w):
                            break
                        if a[neg] != 1 or rank[r[neg]] < 0 or rank[r[neg]] >= n or r[neg] == r[pos]:
                            continue
                        row[0] += 1
                        anchor = neg
                        while anchor > lo and t[anchor - 1] == t[neg]:
                            anchor -= 1
                        if anchor <= lo:
                            row[1] += 1
                            continue
                        prev = late = co = False
                        # Window-only anti-join. Never use next-window clicks as train labels.
                        for j in range(lo, hi):
                            if r[j] != r[neg] or a[j] != 2 or split(t[j], t1, t2, salt[u]) != w:
                                continue
                            if t[j] < t[neg]:
                                prev = True
                            elif t[j] == t[neg]:
                                co = True
                            else:
                                late = True
                        if co:
                            row[2] += 1
                        elif prev:
                            row[3] += 1
                        elif late:
                            row[4] += 1
                        else:
                            upper = t1 if w == 0 else (t2 if w == 2 else test_end)
                            if t[pos] + margin >= upper:
                                row[5] += 1
                                continue
                            # Require a later observed event of this user WITHIN the same fold.
                            last = hi - 1
                            while last > pos and t[last] >= upper:
                                last -= 1
                            if t[last] < t[pos] + margin:
                                row[6] += 1
                                continue
                            row[7] += 1
                            output[size, 0] = u
                            output[size, 1] = anchor
                            output[size, 2] = pos
                            output[size, 3] = neg
                            output[size, 4] = w
                            output[size, 5] = kind
                            size += 1
                            success = True
                            break
            k = end
    return output[:size], audit


def build(name, margin, near):
    t, r, a, p, salt, rank = map(arr, ["ts", "hist_row", "act", "ptr", "rank_val", "rank"])
    info = read("events")
    results = {}
    for n in [200000, 500000]:
        args = (t, r, a, p, salt, rank, n, *info["cuts"], margin, near, info["clicks"])
        rows, stats = pairs(*args, False, info["time"][-1] + 1)
        supplement = stats[0, 0, 7] < 50000
        if supplement:
            rows, stats = pairs(*args, True, info["time"][-1] + 1)
        save(f"{name}_{n}", rows)
        results[str(n)] = {"supplement": bool(supplement), "margin": margin, "near": near}
        for w in (0, 2, 3):
            same = stats[w, 0]
            denom = max(int(same[0]), 1)
            results[str(n)][SPLITS[w]] = {
                "same": stats[w, 0, :8],
                "prior": stats[w, 1, :8],
                "users": len(np.unique(rows[rows[:, 4] == w, 0])),
                "same_later_rate": float(same[4] / denom),
                "same_censored_rate": float((same[5] + same[6]) / denom),
                "same_removed_rate": float((same[0] - same[7]) / denom),
            }
    report(name, results)


def run(margin=1800, near=600):
    # The full-window anti-join is shared. Only the train fold sets the
    # conservative follow-up requirement, never validation/test distributions.
    quantiles = read("timeline")["delay_quantiles"]
    if not quantiles:
        raise ValueError("No training delays for P95 guard")
    build("pairs_p95", int(np.ceil(quantiles[7])), near)
    build("pairs", margin, near)


def common_pairs(rows, rid, rank, sid0, sid3):
    """Both tokenizers use the same slots. Compute intersection and divergence levels."""
    x, y = rank[rid[rows[:, 2]]], rank[rid[rows[:, 3]]]
    if len(x) and (
        min(x.min(), y.min()) < 0 or max(x.max(), y.max()) >= len(sid0) or len(sid0) != len(sid3)
    ):
        raise ValueError("Invalid pair slots")
    levels = []
    for sid in (sid0, sid3):
        diff = sid[x] != sid[y]
        levels.append(np.where(diff.any(axis=1), diff.argmax(1) + 1, 0))
    ok = (levels[0] > 0) & (levels[1] > 0)
    return ok, np.stack(levels, axis=1).astype("u1")


if __name__ == "__main__":
    run()
