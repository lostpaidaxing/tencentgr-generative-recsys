"""Training-only statistics and forward-only event features."""

import numpy as np
from numba import njit

from .common import I, arr, check, new, qtile, read, report, save


@njit(cache=True)
def profile(p, t, r, a, cut, n_items):
    # item counters use a last-seen user stamp for linear distinct counting.
    counts = np.zeros((4, n_items + 1), np.int32)
    seen = np.zeros((3, n_items + 1), np.int32)
    hist = np.zeros(101, np.int64)
    flags = np.zeros(len(p) - 1, np.uint8)
    ctr = np.zeros(11, np.int64)
    # One exposure may be followed by many clicks. Keep enough space even for
    # pathological streams. Column 1 marks the frozen training sample.
    delays = np.empty((np.count_nonzero(a == 2), 2), np.int64)
    gaps = np.zeros(86401, np.int64)
    nd = 0
    for u in range(len(flags)):
        lo, hi = p[u], p[u + 1]
        k = lo
        end = lo
        nc = peak = 0
        while k < hi:
            j = k + 1
            while j < hi and t[j] == t[k]:
                j += 1
            c = 0
            for h in range(k, j):
                train = t[h] < cut
                key = r[h]
                if train:
                    end = h + 1
                    for y in range(2):
                        x = 0 if y == 0 else np.int64(a[h])
                        if seen[x, key] != u + 1:
                            counts[x, key] += 1
                            seen[x, key] = u + 1
                    if h > lo:
                        gaps[min(t[h] - t[h - 1], 86400)] += 1
                    if a[h] == 2:
                        nc += 1
                        counts[3, key] += 1
                if a[h] == 2:
                    c += 1
                    for m in range(lo, k):
                        if r[m] == key and a[m] == 1:
                            ctr[0] += 1
                            delays[nd, 0] = t[h] - t[m]
                            delays[nd, 1] = int(train)
                            nd += 1
                            break
            hist[j - k] += 1
            if c > 0 and c < j - k:
                ctr[1] += 1
                if t[k] < cut:
                    ctr[2] += 1
            if t[k] < cut:
                peak = max(peak, j - k)
            k = j
        size = end - lo
        if size >= 50 and nc == size:
            flags[u] |= 1
        if size >= 50 and t[end - 1] == t[lo]:
            flags[u] |= 2
        if peak >= 8:
            flags[u] |= 4
        ctr[3] = max(peak, ctr[3])
        ctr[4] += int(size >= 50 and nc == 0)
        ctr[5] += size
        ctr[6] += nc
        ctr[7] += int(size > 0)
    return counts, hist, flags, ctr, delays[:nd], gaps


@njit(cache=True)
def temporal(p, t, r, a, threshold, burst, sid, pos, age, bucket, reps, hour):
    compressed = adjacent = 0
    for u in range(len(p) - 1):
        lo, hi = p[u], p[u + 1]
        s = 0
        first = lo
        for h in range(lo, hi):
            d = 0 if h == lo else t[h] - t[h - 1]
            if d > threshold:
                s += 1
                first = h
            sid[h] = s
            pos[h] = h - first + 1
            age[h] = t[h] - t[first]
            bucket[h] = min(31, int(np.log2(1 + d)))
            hour[h] = (t[h] // 3600 + 8) % 24
            reps[h] = 1
            if h > lo and a[h] == a[h - 1] == 1 and r[h] == r[h - 1]:
                adjacent += 1
                if d <= burst:
                    reps[h] = reps[h - 1] + 1
                    compressed += 1
    return adjacent, compressed


def prefix_indices(start, end, reps, fold=False):
    """Return physical events from an already cut prefix, keeping first in each burst."""
    if not 0 <= start <= end <= len(reps):
        raise IndexError("invalid prefix")
    x = np.arange(start, end)
    return x[(reps[x] == 1) | (x == start)] if fold else x


def catalog(counts):
    key = np.flatnonzero(counts[0])
    return key[np.lexsort((key, -counts[0, key]))].astype("i4")


def timeline(burst=5):
    t, r, a, p = map(arr, ["ts", "hist_row", "act", "ptr"])
    e = read("events")
    check(
        e["scale"] == 1, "Expected Unix-like seconds. Disable calendar fields and revise split protocol."
    )
    counts, hist, flags, c, delays, gaps = profile(p, t, r, a, e["cuts"][0], I)
    save("counts", counts)
    save("is_anomalous_user", flags)
    order = catalog(counts)
    save("catalog", order)
    rank = np.full(I + 1, -1, "i4")
    rank[order] = np.arange(len(order))
    save("rank", rank)
    cum = gaps.cumsum()
    q = np.searchsorted(cum, cum[-1] * np.array([0.25, 0.5, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]))
    threshold = int(np.clip(q[4], 300, 7200))
    fit_delays = delays[delays[:, 1] == 1, 0]
    stats = {
        "train_events": c[5],
        "train_click": c[6],
        "train_users": c[7],
        "train_seen": len(order),
        "slates": {str(i): int(v) for i, v in enumerate(hist) if v},
        "mixed": c[1],
        "train_mixed": c[2],
        "peak_per_sec": c[3],
        "prior_exp_clicks": c[0],
        "train_prior": len(fit_delays),
        "delay_quantiles": qtile(fit_delays),
        "all_delay_quantiles": qtile(delays[:, 0]),
        "prior_fraction": len(delays) / e["clicks"],
        "train_prior_fraction": len(fit_delays) / c[6],
        "multi_group_fraction": 1 - hist[1] / hist.sum(),
        "multi_event_fraction": 1 - hist[1] / len(t),
        "train_long_zero_ctr": c[4],
        "gap_quantiles": q,
        "session_sec": threshold,
        "burst_sec": burst,
        "anomalous": int((flags > 0).sum()),
    }
    n = len(t)
    cols = [
        new(k, dt, n)
        for k, dt in zip(
            [
                "session_id",
                "in_session_pos",
                "time_since_session_start",
                "log_dt_bucket",
                "consec_exp_cnt",
                "hour_bj",
            ],
            ["u1", "u1", "i4", "u1", "u1", "u1"],
        )
    ]
    adj, fold = temporal(p, t, r, a, threshold, burst, *cols)
    stats.update(adjacent=adj, foldable=fold, sessions=int((cols[1] == 1).sum()))
    report("timeline", stats)


if __name__ == "__main__":
    timeline()
