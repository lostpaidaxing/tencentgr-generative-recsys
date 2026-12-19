"""Re-evaluate all same-second exposures after the same full-window purge."""

import numpy as np
from numba import njit

from ..data.common import arr, read
from ..tokenizer.build import ROOT, digest, tag


@njit(cache=True)
def select(rows, ptr, ts, rid, act, rank, z, g0, g3, t1):
    out = rows.copy()
    options = np.zeros(len(rows), np.int32)
    for i in range(len(rows)):
        u, start, pos, original, fold, prior = rows[i]
        if fold or prior or ts[start] != ts[pos] or ts[pos] >= t1:
            raise ValueError("expected same-second train only")
        s = rank[rid[pos]]
        if s < 0 or s >= len(g0):
            raise ValueError("invalid positive")
        best = -2.0
        for j in range(start, ptr[u + 1]):
            if ts[j] != ts[pos]:
                break
            b = rank[rid[j]]
            if act[j] != 1 or b < 0 or b >= len(g0) or s == b:
                continue
            if np.all(g0[s] == g0[b]) or np.all(g3[s] == g3[b]):
                continue
            clicked = False
            for h in range(ptr[u], ptr[u + 1]):
                if ts[h] >= t1:
                    break
                if act[h] == 2 and rid[h] == rid[j]:
                    clicked = True
                    break
            if clicked:
                continue
            options[i] += 1
            cos = np.dot(z[s], z[b])
            if cos > best or (cos == best and j == original):
                best = cos
                out[i, 3] = j
        if not options[i]:
            raise ValueError("no legal exposure")
    return out, options


def mine(data, rows):
    z = arr(f"z64_{data.n}")[data.catalog[: data.n]].astype("f4")
    z /= np.linalg.norm(z, axis=1, keepdims=True).clip(min=1e-8)
    tables = []
    for g in ("g0", "g3"):
        sid = np.load(ROOT / f"sid_{tag(data.n, g)}.npy")
        if digest(sid) != data.groups[g]["sid_hash"]:
            raise ValueError("SID version mismatch")
        tables.append(sid)
    return select(
        rows, data.ptr, data.ts, data.rid, data.act, data.rank, z, *tables, read("events")["cuts"][0]
    )


if __name__ == "__main__":
    from ..data.common import report
    from .batches import Dataset

    results = {}
    for n in (200000, 500000):
        d = Dataset(n)
        for key in ("pairs", "pairs_p95"):
            rows = d.common_training_pairs(key)
            out, count = mine(d, rows)
            results[f"{key}_{n}"] = {
                "total": len(rows),
                "alternatives": int((count > 1).sum()),
                "changed": int((out[:, 3] != rows[:, 3]).sum()),
            }
    report("generative_hard_audit", results)
