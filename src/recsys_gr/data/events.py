"""Chronological stream, stable group dedup, timestamp-only splits."""

import numpy as np
from numba import njit

from .common import I, U, batches, check, hasher, new, qtile, report, save


@njit(cache=True)
def clean(i, t, a, ptr):
    # Sort only disordered users. Keep source order within ties.
    out = np.empty_like(ptr)
    out[0] = 0
    n = 0
    audit = np.zeros(10, np.int64)
    for u in range(len(ptr) - 1):
        lo, hi = ptr[u], ptr[u + 1]
        inv = 0
        for k in range(lo + 1, hi):
            if t[k] < t[k - 1]:
                inv += 1
        if inv:
            audit[0] += 1
            audit[1] += inv
            order = np.argsort(t[lo:hi], kind="mergesort")
            t[lo:hi] = t[lo:hi][order]
            i[lo:hi] = i[lo:hi][order]
            a[lo:hi] = a[lo:hi][order]
        first = n
        pos = 0
        start = n
        missing = 0
        for k in range(lo, hi):
            if a[k] < 0:
                missing += 1
                continue
            if n == first or t[k] != t[n - 1]:
                start = n
            dup = False
            for h in range(start, n):
                if i[h] == i[k] and a[h] == a[k]:
                    dup = True
            if dup:
                audit[2] += 1
                continue
            if n > first and t[k] == t[n - 1]:
                audit[3] += 1
            if n == start + 1:
                audit[4] += 1
            i[n] = i[k]
            a[n] = a[k]
            t[n] = t[k]
            pos += int(a[n] == 1)
            n += 1
        audit[5] += int(n - first >= 50 and pos == n - first)
        audit[6] += int(n - first >= 50 and t[first] == t[n - 1])
        audit[7] += int(missing > 0)
        audit[8] += int(first == n)
        audit[9] += int(n - first >= 50 and pos == 0)
        out[u + 1] = n
    return i[:n], t[:n], a[:n], out, audit


def events():
    counts = np.zeros(10, "i8")
    n = m = raw = missing = empty = negative = 0
    users = np.empty(U, "i4")
    seen = np.zeros(U + 1, bool)
    ptr = np.zeros(U + 1, "i8")
    # Write bounded shards to the final single-file arrays after measuring length.
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        chunks = []
        for b in batches("seq", 8192):
            uid = b.column("user_id").to_numpy()
            check(
                uid.min() > 0
                and uid.max() <= U
                and len(np.unique(uid)) == len(uid)
                and not seen[uid].any(),
                "duplicate user",
            )
            seen[uid] = True
            s = b.column("seq")
            check(not s.null_count, "null sequence")
            p = s.offsets.to_numpy().astype("i8")
            p -= p[0]
            empty += int((np.diff(p) == 0).sum())
            x = s.flatten()
            ii = x.field("item_id").to_numpy()
            ts = x.field("timestamp").to_numpy()
            ac = x.field("action_type")
            missing += ac.null_count
            raw += len(x)
            v = ac.fill_null(-1).to_numpy()
            check(
                int((v == -1).sum()) == ac.null_count
                and v.max() <= 1
                and v.min() >= -1
                and ii.min() > 0
                and ii.max() <= I,
                "unexpected event",
            )
            negative += int((v == 0).sum())
            i, t, a, o, st = clean(ii.astype("i4"), ts.copy(), v.astype("i1"), p)
            counts += st
            h = len(uid)
            ptr[m + 1 : m + h + 1] = o[1:] + n
            users[m : m + h] = uid
            n += len(i)
            m += h
            f = Path(tmp) / f"{m}.npz"
            np.savez(f, i=i, t=t, a=a + 1)
            chunks.append(f)
        check(m == U and seen[1:].all(), "missing sequence")
        rid = new("hist_row", "i4", n)
        ts = new("ts", "i8", n)
        act = new("act", "u1", n)
        pos = 0
        for f in chunks:
            with np.load(f) as b:
                h = len(b["i"])
                rid[pos : pos + h] = b["i"]
                ts[pos : pos + h] = b["t"]
                act[pos : pos + h] = b["a"]
                pos += h
    save("uid", users)
    save("ptr", ptr)
    val = hasher("rank_val", users)
    cs = hasher("csid_ab", users)
    save("rank_val", val)
    save("csid_ab", cs)
    quant = np.quantile(ts, [0, 0.1, 0.5, 0.8, 0.9, 1], method="higher")
    c1, c2 = map(int, quant[3:5])
    check(c1 < c2, "cannot split")
    unit = (
        1 if 1e9 < quant[0] and quant[-1] < 2e9 else 1000 if 1e12 < quant[0] and quant[-1] < 2e12 else 0
    )
    info = dict(
        zip(
            [
                "users_inverted",
                "inversions",
                "duplicates",
                "equal_deltas",
                "tie_groups",
                "long_all_click",
                "long_zero_span",
                "users_missing",
                "users_empty",
                "long_all_expose",
            ],
            counts,
        )
    )
    info.update(
        raw=raw,
        raw_empty=empty,
        missing_action=missing,
        raw_exp=negative,
        raw_click=raw - negative - missing,
        events=n,
        clicks=int(np.count_nonzero(act == 2)),
        time=quant,
        cuts=[c1, c2],
        scale=unit,
        lengths=qtile(np.diff(ptr)),
        salt_joint=np.bincount(val * 2 + cs, minlength=4),
    )
    report("events", info)


if __name__ == "__main__":
    events()
