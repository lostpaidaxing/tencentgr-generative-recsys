"""Build a sidecar for all V-A groups without modifying any D1 table."""

import numpy as np
from numba import njit

from recsys_gr.data.common import OUT, arr, read


@njit(cache=True)
def all_groups(p, t, r, a, salt, left, right):
    count = 0
    for u in range(len(salt)):
        if salt[u] == 0:
            for j in range(p[u] + 1, p[u + 1]):
                if t[j] >= right:
                    break
                count += int(left <= t[j] and a[j] == 2)
    q = np.empty((count, 5), np.int32)
    y = np.empty(count, np.int32)
    i = h = 0
    for u in range(len(salt)):
        if salt[u]:
            continue
        start = p[u]
        for j in range(start, p[u + 1]):
            if t[j] >= right:
                break
            if j > p[u] and t[j] != t[j - 1]:
                start = j
            if t[j] < left or a[j] != 2 or start == p[u]:
                continue
            if i == 0 or q[i - 1, 1] != start:
                q[i, 0] = u
                q[i, 1] = start
                q[i, 2] = h
                q[i, 3] = 0
                q[i, 4] = 1
                i += 1
            q[i - 1, 3] += 1
            y[h] = r[j]
            h += 1
    return q[:i], y[:h]


def flat(y, q):
    lengths = q[:, 3]
    return y[np.repeat(q[:, 2] + lengths - lengths.cumsum(), lengths) + np.arange(lengths.sum())]


def build():
    q, y = all_groups(*map(arr, ("ptr", "ts", "hist_row", "act", "rank_val")), *read("events")["cuts"])
    old = arr("requests")
    old = old[old[:, 4] == 1]
    last = q[np.r_[q[:-1, 0] != q[1:, 0], True]]
    if (
        len(q) != 491096
        or len(last) != 246444
        or not np.array_equal(last[:, [0, 1, 3]], old[:, [0, 1, 3]])
        or not np.array_equal(flat(y, last), flat(arr("targets"), old))
    ):
        raise ValueError("V-A sidecar mismatch")
    root = OUT / "ranker"
    root.mkdir(exist_ok=True)
    for key, values in (("targets", y), ("requests", q)):
        dest = root / f"va_all_{key}.npy"
        if dest.exists():
            if not np.array_equal(arr(f"ranker/va_all_{key}"), values):
                raise ValueError("different V-A snapshot exists")
        else:
            tmp = dest.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.save(f, values, allow_pickle=False)
            tmp.replace(dest)
    print("V-A requests, targets, verified last groups", len(q), len(y), len(last))


if __name__ == "__main__":
    build()
