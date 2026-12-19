"""Read-only D1 acceptance. PYTEST_DONT_REWRITE for JIT assertions."""

import hashlib

import numpy as np
import pyarrow.parquet as pq
import pytest
from numba import njit

from recsys_gr.data.common import OUT, ROOT, arr, read

pytestmark = pytest.mark.skipif(not (OUT / "requests.npy").exists(), reason="D1 snapshot required")


@njit(cache=True)
def _compare(offsets, rid, ts, act, p, row, time, action, bucket, session, threshold, cuts):
    audit = np.zeros(16, np.int64)
    for u in range(len(offsets) - 1):
        start, stop = offsets[u], offsets[u + 1]
        out = p[u]
        raw_s = clean_s = count = 0
        any_shift = False
        for j in range(start, stop):
            gap = ts[j] - ts[j - 1] if j > start else 0
            assert gap >= 0
            raw_s += int(gap > threshold)
            if act[j] == -1:
                count += 1
                audit[0] += int(j == start)
                audit[1] += int(j == stop - 1)
                audit[2] += int(start < j < stop - 1)
                audit[3 + int(ts[j] >= cuts[0]) + int(ts[j] >= cuts[1])] += 1
                continue
            h = j - 1
            while h >= start and ts[h] == ts[j] and (rid[h] != rid[j] or act[h] != act[j]):
                h -= 1
            if h >= start and ts[h] == ts[j]:
                audit[6] += 1
                continue
            assert (
                out < p[u + 1]
                and row[out] == rid[j]
                and time[out] == ts[j]
                and action[out] == act[j] + 1
            )
            d = ts[j] - time[out - 1] if out > p[u] else 0
            clean_s += int(d > threshold)
            assert bucket[out] == min(31, int(np.log2(1 + d))) and session[out] == clean_s
            audit[7] += int(d != gap)
            audit[8] += int(bucket[out] != min(31, int(np.log2(1 + gap))))
            audit[9] += int(session[out] != raw_s)
            audit[10] += int((d > threshold) != (gap > threshold))
            any_shift |= session[out] != raw_s
            out += 1
        assert out == p[u + 1]
        audit[11] += int(count > 0)
        audit[12] += int(count > 1)
        audit[13] += int(any_shift)
        audit[14] += int(count == 1 and act[stop - 1] == -1)
        audit[15] += int(clean_s != raw_s)
    return audit


def test_replay_null_actions():
    files = sorted((ROOT / "seq").glob("*.parquet"))
    if not files:
        pytest.skip("raw sequence shards required")
    uid, p, *features = map(arr, ("uid", "ptr", "hist_row", "ts", "act", "log_dt_bucket", "session_id"))
    k = 0
    stats = np.zeros(16, np.int64)
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(8192, use_threads=False):
            seq = batch.column("seq")
            off = seq.offsets.to_numpy()
            flat = seq.flatten()
            end = k + len(batch)
            assert np.array_equal(uid[k:end], batch.column("user_id").to_numpy())
            stats += _compare(
                off - off[0],
                flat.field("item_id").to_numpy(),
                flat.field("timestamp").to_numpy(),
                flat.field("action_type").fill_null(-1).to_numpy(),
                p[k : end + 1],
                *features,
                read("timeline")["session_sec"],
                tuple(read("events")["cuts"]),
            )
            k = end
    print("D1 raw replay", stats.tolist())
    assert k == len(uid) and stats[:3].sum() == 790581 and stats[6] == 7 and stats[11] == 344817


@njit(cache=True)
def _groups(p, t, a, r, salt, cuts, q, y):
    idx = label = eligible = excess = va = 0
    for u in range(len(p) - 1):
        j = p[u]
        n = 0
        last_va = last_vb = -1
        while j < p[u + 1] and t[j] < cuts[1]:
            end = j + 1
            while end < p[u + 1] and t[end] == t[j]:
                end += 1
            if j > p[u] and np.any(a[j:end] == 2):
                if t[j] < cuts[0]:
                    n += 1
                    assert q[idx, 4] == 0 and q[idx, 0] == u and q[idx, 1] == j and q[idx, 2] == label
                    for h in range(j, end):
                        if a[h] == 2:
                            assert y[label] == r[h]
                            label += 1
                    assert label == q[idx, 2] + q[idx, 3]
                    idx += 1
                elif salt[u] == 0:
                    va += 1
                    last_va = j
                else:
                    last_vb = j
            j = end
        eligible += n
        excess += max(n - 10, 0)
        if last_va >= 0 or last_vb >= 0:
            assert q[idx, 4] == 1 + salt[u] and q[idx, 0] == u and q[idx, 1] == max(last_va, last_vb)
            idx += 1
        if idx < len(q) and q[idx, 0] == u:
            assert q[idx, 4] == 3
            idx += 1
        if idx < len(q):
            label = q[idx, 2]
    assert idx == len(q)
    return eligible, excess, va


def test_train_groups_and_sampling():
    q, y, rank, f = map(arr, ("requests", "targets", "rank", "train_target_freq"))
    stats = _groups(
        *map(arr, ("ptr", "ts", "act", "hist_row", "rank_val")), tuple(read("events")["cuts"]), q, y
    )
    print("train, dropped if capped, VA eligible", stats)
    assert stats[0] == 6690422 and stats[1] > 0
    chosen = np.repeat(q[:, 4] == 0, q[:, 3])
    slots = rank[y[chosen]]
    assert slots.min() >= 0 and np.array_equal(np.bincount(slots, minlength=len(f)), f)
    for n in (200000, 500000):
        prior = (f[:n] + 1) / (f[:n].sum() + n)
        np.testing.assert_allclose(arr(f"logq_{n}"), np.log(0.9 * prior + 0.1 / n), atol=1e-6)


def test_salts():
    val, ab, uid = map(arr, ("rank_val", "csid_ab", "uid"))
    idx = np.random.default_rng(74).choice(len(uid), 4096, replace=False)
    for tag, col in (("rank_val", val), ("csid_ab", ab)):
        assert all(
            hashlib.blake2b(f"{tag}:{uid[i]}".encode(), digest_size=8).digest()[0] % 2 == col[i]
            for i in idx
        )
    assert abs(np.corrcoef(val, ab)[0, 1]) < 0.005


@pytest.mark.parametrize("n", [200000, 500000])
def test_projections_pairs_and_slots(n):
    row, rank, cat, p, t, r, a = map(
        arr, ("emb82_row", "rank", "catalog", "ptr", "ts", "hist_row", "act")
    )
    good = arr("has_text")
    assert row[good].min() >= 0 and row[good].max() < len(arr("emb82"))
    assert np.array_equal(rank[cat[:n]], np.arange(n))
    assert r.min() > 0 and r.max() < len(rank)
    ids = np.random.default_rng(91).choice(np.flatnonzero(good), 512, replace=False)
    with np.load(OUT / f"pca_{n}.npz", mmap_mode="r", allow_pickle=False) as w:
        proj = (arr("emb82")[row[ids]].astype("f4") - w["mean"]) @ w["W"]
        for part, key in ((proj[:, :64], "z64"), (proj[:, 64:], "content")):
            norm = part / np.linalg.norm(part, axis=1, keepdims=True)
            np.testing.assert_allclose(norm, arr(f"{key}_{n}")[ids], atol=0.0006)
    pairs = arr(f"pairs_{n}")
    u, end, pos, neg, split, prior = pairs.T
    assert np.all((p[u] < end) & (end <= neg) & (end <= pos) & (neg < p[u + 1]) & (pos < p[u + 1]))
    assert np.all((t[end - 1] < t[end]) & (t[end] == t[neg]) & (t[neg] == t[pos]) & (prior == 0))
    assert np.all((a[pos] == 2) & (a[neg] == 1) & (r[pos] != r[neg]))
    for x in (pos, neg):
        k = rank[r[x]]
        assert k.min() >= 0 and k.max() < n and np.array_equal(cat[k], r[x])
    assert np.all(t[pos[split == 0]] < read("events")["cuts"][0])


@njit(cache=True)
def _edge_check(p, t, a, r, rank, side, t1, n, z):
    # Independently sum each other RID directly (one coordinate, FP64).
    counts = np.zeros((2, n), np.int32)
    mu = 0.0
    seen = np.zeros(len(rank), np.int64)
    keys = np.empty(100, np.int32)
    for u in range(len(p) - 1):
        size = 0
        for j in range(p[u], p[u + 1]):
            if t[j] >= t1:
                break
            i = r[j]
            if a[j] == 2 and seen[i] != u + 1:
                seen[i] = u + 1
                keys[size] = i
                size += 1
        if size < 2:
            continue
        for j in range(size):
            slot = rank[keys[j]]
            if 0 <= slot < n:
                counts[side[u], slot] += 1
                for k in range(size):
                    if j != k:
                        mu += z[keys[k]] / (size - 1)
    return counts, mu / counts.sum()


@pytest.mark.parametrize("n", [200000, 500000])
def test_contributors(n):
    d = 17
    count, mu = _edge_check(
        *map(arr, ("ptr", "ts", "act", "hist_row", "rank", "csid_ab")),
        read("events")["cuts"][0],
        n,
        arr(f"z64_{n}")[:, d].astype("f8"),
    )
    assert np.array_equal(count[0], arr(f"n_a_{n}"))
    assert np.array_equal(count[1], arr(f"n_b_{n}"))
    assert abs(mu - arr(f"mu_{n}")[d]) < 1e-7


def test_cold_pool_visibility():
    """Upper bound only. Admit a new RID after its first strictly earlier V-B record."""
    t1, t2 = read("events")["cuts"]
    p, t, r, salt, q, y, rank, text = map(
        arr, ("ptr", "ts", "hist_row", "rank_val", "requests", "targets", "rank", "has_text")
    )
    first = np.full(len(rank), 2**60, dtype=np.int64)
    for i in range(0, len(salt), 16384):
        j = min(len(salt), i + 16384)
        sl = slice(p[i], p[j])
        chosen = (np.repeat(salt[i:j], np.diff(p[i : j + 1])) == 1) & (t[sl] >= t1) & (t[sl] < t2)
        np.minimum.at(first, r[sl][chosen], t[sl][chosen])
    vb = q[q[:, 4] == 2]
    lengths = vb[:, 3]
    starts = lengths.cumsum() - lengths
    ids = y[np.repeat(vb[:, 2] - starts, lengths) + np.arange(lengths.sum())]
    slots = rank[ids]
    lag = np.repeat(t[vb[:, 1]], lengths) - first[ids]
    new = (slots < 0) & text[ids]
    for n in (200000, 500000):
        base = np.logical_or.reduceat((slots >= 0) & (slots < n), starts)
        for delay in (0, 3600):
            extra = np.logical_or.reduceat(new & (lag > delay), starts) & ~base
            print("V-B cold visibility", n, delay, extra.sum(), (base | extra).mean())
            assert extra.any() and not (extra & base).any()


@pytest.mark.parametrize("n", [200000, 500000])
@pytest.mark.parametrize("variant", ["pairs", "pairs_p95"])
def test_balanced_intersection(n, variant):
    prefix = f"sid/sid_{n // 1000}k_"
    if not all((OUT / f"{prefix}{tag}.npy").exists() for tag in ("g0", "g3")):
        pytest.skip("formal SID snapshots required")
    pairs = arr(f"{variant}_{n}")
    rows = pairs[(pairs[:, 4] == 0) | (pairs[:, 4] == 2)]
    x, y = arr("rank")[arr("hist_row")[rows[:, 2:4]]].T
    assert min(x.min(), y.min()) >= 0 and max(x.max(), y.max()) < n
    first, other = arr(prefix + "g0"), arr(prefix + "g3")
    assert np.array_equal(first[:, 0], other[:, 0])
    levels = []
    for sid in (first, other):
        levels.append(np.argmax(np.c_[sid[x] != sid[y], np.ones(len(x))], axis=1))
    for split in (0, 2):
        ok = (rows[:, 4] == split) & (levels[0] < 3) & (levels[1] < 3)
        matrix = np.bincount(levels[0][ok] * 3 + levels[1][ok], minlength=9).reshape(3, 3)
        fine = ok & (levels[0] > 0)
        print(n, split, matrix, ok.sum(), fine.sum(), len(np.unique(rows[fine, 0])))
        assert not matrix[0, 1:].any() and not matrix[1:, 0].any()
        spec = read("tokenizer_sid_report")[str(n)]["preferences"][variant][
            "train" if split == 0 else "vb"
        ]
        assert spec["common"] == ok.sum() and spec["fine"] == fine.sum()
        same = (rows[:, 5] == 0) & ok
        assert spec["common_same"] == same.sum()
        print(variant, "same/fine", same.sum(), (same & fine).sum())
        assert np.array_equal(np.asarray(spec["matrix"])[1:, 1:], matrix)
