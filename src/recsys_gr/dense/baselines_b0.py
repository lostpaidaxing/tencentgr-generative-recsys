"""Deterministic V-B only replay. All results use catalog slots."""

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix

from recsys_gr.data.common import arr, read, report
from recsys_gr.eval.metrics import paired_bootstrap, preferences, retrieval


@njit(cache=True)
def _clicks(p, t, a, r, rank, cut, n, capacity):
    ptr = np.zeros(len(p), np.int32)
    cols = np.empty(capacity, np.int32)
    weights = np.zeros(len(p) - 1, np.float64)
    seen = np.zeros(len(rank), np.int32)
    used = 0
    for u in range(len(weights)):
        total = 0
        for h in range(p[u], p[u + 1]):
            if t[h] >= cut:
                break
            i = r[h]
            if a[h] != 2 or seen[i] == u + 1:
                continue
            seen[i] = u + 1
            total += 1
            s = rank[i]
            if 0 <= s < n:
                if used >= capacity:
                    raise ValueError("click count exceeds manifest")
                cols[used] = s
                used += 1
        ptr[u + 1] = used
        if total:
            weights[u] = 1 / np.log1p(total)
    return ptr, cols[:used], weights


@njit(cache=True)
def _neighbors(ptr, col, data, offset, degree, ids, scores):
    for i in range(len(ptr) - 1):
        x = offset + i
        start, end = ptr[i], ptr[i + 1]
        neighbors = col[start:end]
        sim = data[start:end] / np.sqrt(degree[x] * degree[neighbors].astype(np.float64))
        # CSR sorted by slot. Stable sort breaks ties in catalog order.
        k = 0
        for j in np.argsort(-sim, kind="mergesort"):
            if neighbors[j] != x:
                ids[x, k] = neighbors[j]
                scores[x, k] = sim[j]
                k += 1
                if k == ids.shape[1]:
                    break


def graph(ptr, cols, weights, n, k=100):
    x = csr_matrix((np.ones(len(cols)), cols, ptr), shape=(len(weights), n))
    xt = x.T.tocsr()
    degree = np.diff(xt.indptr)
    xt.data *= weights[xt.indices]
    ids = np.full((n, k), -1, np.int32)
    scores = np.zeros((n, k), np.float32)
    for start in range(0, n, 4096):
        block = xt[start : start + 4096] @ x
        block.sort_indices()
        _neighbors(block.indptr, block.indices, block.data, start, degree, ids, scores)
    return ids, scores


@njit(cache=True)
def replay(requests, p, a, r, rank, n, cf, ids, scores, compare):
    # compare contains two slots per preference request, scored before top-k.
    out = np.full((len(requests), 50), -1, np.int32)
    pair = np.zeros((len(compare), 2), np.float64)
    buf = np.zeros(n, np.float64)
    seen = np.zeros(n, np.int32)
    touched = np.empty(n, np.int32)
    for i in range(len(requests)):
        u, end = requests[i, 0], requests[i, 1]
        size = 0
        for h in range(end - 1, p[u] - 1, -1):
            if a[h] != (2 if cf else 1):
                continue
            s = rank[r[h]]
            if s < 0 or s >= n or seen[s] == i + 1:
                continue
            seen[s] = i + 1
            if cf:
                for j in range(ids.shape[1]):
                    dst = ids[s, j]
                    if dst < 0:
                        break
                    if buf[dst] == 0:
                        touched[size] = dst
                        size += 1
                    buf[dst] += scores[s, j]
            else:
                touched[size] = s
                size += 1
                buf[s] = h - p[u] + 1
        if len(compare):
            pair[i, 0] = buf[compare[i, 0]]
            pair[i, 1] = buf[compare[i, 1]]
        elif cf:
            items = np.sort(touched[:size])
            order = np.argsort(-buf[items], kind="mergesort")
            k = min(size, 50)
            out[i, :k] = items[order[:k]]
        else:
            k = min(size, 50)
            out[i, :k] = touched[:k]
        for j in range(size):
            buf[touched[j]] = 0
    return out, pair


def run(n):
    q, y, p, t, a, r, rank, cat, counts = map(
        arr, ("requests", "targets", "ptr", "ts", "act", "hist_row", "rank", "catalog", "counts")
    )
    vb = q[q[:, 4] == 2]
    pairs = arr(f"pairs_{n}")
    pairs = pairs[(pairs[:, 4] == 2) & (pairs[:, 5] == 0)]
    t1, t2 = read("events")["cuts"]
    for requests in (vb, pairs):
        end = requests[:, 1]
        if not np.all((t[end] >= t1) & (t[end] < t2) & (t[end - 1] < t[end])):
            raise ValueError("not V-B")
    compare = rank[r[pairs[:, 2:4]]]
    if compare.min() < 0 or compare.max() >= n:
        raise ValueError("invalid pair")
    lengths = vb[:, 3]
    idx = np.repeat(vb[:, 2] - lengths.cumsum() + lengths, lengths) + np.arange(lengths.sum())
    target = rank[y[idx]]
    target[target >= n] = -1
    click_users = counts[2, cat[:n]]
    hot = counts[3, cat[:n]]
    pop = np.argsort(-hot, kind="stable")[:50].astype("i4")
    result = {
        "preference_protocol": {
            "source": f"pairs_{n}",
            "same_second_only": True,
            "followup_seconds": read("pairs")[str(n)]["margin"],
        }
    }
    hits = {}

    def record(name, pred, s):
        metrics, hits[name] = retrieval(pred, target, lengths, click_users)
        metrics["preference"] = preferences(pairs[:, 1], s[:, 0], s[:, 1])
        result[name] = metrics
        print(n, name, metrics["full_hr50"], flush=True)

    record("popular", np.broadcast_to(pop, (len(vb), 50)), hot[compare])
    ids = np.empty((0, 0), np.int32)
    scores = np.empty((0, 0), np.float32)
    for cf, name in enumerate(("recent_exposure", "itemcf")):
        if cf:
            ptr, cols, weights = _clicks(p, t, a, r, rank, t1, n, read("timeline")["train_click"])
            if not np.array_equal(np.bincount(cols, minlength=n), click_users):
                raise ValueError("training click graph mismatch")
            ids, scores = graph(ptr, cols, weights, n)
        args = (p, a, r, rank, n, cf, ids, scores)
        pred, _ = replay(vb, *args, compare[:0])
        _, s = replay(pairs, *args, compare)
        record(name, pred, s)
        del pred
    result["itemcf_minus_popular"] = paired_bootstrap(vb[:, 0], hits["itemcf"], hits["popular"])
    return result


if __name__ == "__main__":
    report(
        "b0_vb_baselines",
        {
            "split": "V-B",
            "k": 50,
            "neighbors": 100,
            "fill": False,
            "scoring": "IUF over all distinct train clicks, cosine denominator on unweighted degree. Sum unique in-catalog prefix click neighbors. Slot ascending ties. Pair score ties count 0.5.",
            "catalogs": {str(n): run(n) for n in (200000, 500000)},
        },
    )
