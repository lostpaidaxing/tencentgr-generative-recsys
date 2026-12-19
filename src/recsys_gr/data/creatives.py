"""Exhaustive threshold join on real 82 vectors, with orthogonal range pruning."""

import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .common import OUT, arr, batches, check, read, report, unit


def read_sources(slots, raw):
    oid = arr("rid_oid")[arr("catalog")[slots]]
    order = np.argsort(oid)
    keys = oid[order]
    seen = np.zeros(len(keys), bool)
    for batch in batches("mm_emb/emb_82_1024_parquet"):
        x = batch.column("anonymous_cid").cast(pa.int64()).to_numpy()
        at = np.minimum(np.searchsorted(keys, x), len(keys) - 1)
        keep = keys[at] == x
        loc = order[at[keep]]
        check(not seen[loc].any() and len(np.unique(loc)) == len(loc), "duplicate source")
        vec = batch.column("emb").filter(pa.array(keep))
        check((vec.value_lengths().to_numpy() == raw.shape[1]).all(), "unexpected source width")
        raw[loc] = vec.flatten().to_numpy().reshape(len(loc), raw.shape[1])
        seen[loc] = True
    check(seen.all(), "missing source")


def threshold_join(raw, basis, threshold=0.9999):
    # Orthogonal projection never lengthens a chord. Re-orthogonalize the FP32 PCA
    # basis in FP64. The inflated radius protects boundary pairs from roundoff.
    q, _ = np.linalg.qr(basis.astype("f8"))
    proj = np.empty((len(raw), q.shape[1]), "f8")
    for k in range(0, len(raw), 4096):
        x = raw[k : k + 4096]
        check(np.isfinite(x).all() and (np.linalg.norm(x, axis=1) > 1e-10).all(), "bad source")
        proj[k : k + len(x)] = unit(x) @ q
    radius = np.sqrt(2 * (1 - threshold)) + 1e-10
    edges = cKDTree(proj).query_pairs(radius, eps=0, output_type="ndarray")
    same = np.zeros(len(edges), bool)
    near = np.zeros(len(edges), bool)
    for k in range(0, len(edges), 2048):
        ij = edges[k : k + 2048]
        a, b = raw[ij[:, 0]], raw[ij[:, 1]]
        same[k : k + len(ij)] = (a.view("u8") == b.view("u8")).all(axis=1)
        near[k : k + len(ij)] = (unit(a) * unit(b)).sum(axis=1) > threshold
    check((~same | near).all(), "exact matches must be near")
    return edges[same], edges[near], len(edges)


def clusters(size, edges):
    graph = coo_matrix((np.ones(len(edges), "u1"), edges.T), shape=(size, size))
    n, labels = connected_components(graph, directed=False)
    counts = np.bincount(labels)
    multi = counts[counts > 1]
    return {
        "pairs": len(edges),
        "clusters": len(multi),
        "cluster_fraction": len(multi) / n,
        "items": int(multi.sum()),
        "item_fraction": float(multi.sum() / size),
        "largest": int(counts.max()),
        "excess": int(size - n),
    }


def main():
    ids = arr("catalog")[:500000]
    slots = np.flatnonzero(arr("has_text")[ids])
    with np.load(OUT / "pca_500000.npz") as rep:
        basis = rep["components"][:, :8]
    tmp = Path("work/tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=tmp) as f:
        raw = np.memmap(f, mode="w+", dtype="f8", shape=(len(slots), 1024))
        read_sources(slots, raw)
        print("82 sources loaded", len(slots), flush=True)
        exact, near, total = threshold_join(raw, basis)
        del raw
    out = {"threshold": 0.9999, "projected_candidates": total}
    for n in (200000, 500000):
        size = int(np.searchsorted(slots, n))
        x = exact[(exact < size).all(axis=1)]
        y = near[(near < size).all(axis=1)]
        a, b = clusters(size, x), clusters(size, y)
        check(a["excess"] == read(f"calibrate_{n}")["exact_collisions"], "fingerprint disagreement")
        result = {
            "real": size,
            "exact": a,
            "near_including_exact": b,
            "distinct_near_pairs": len(y) - len(x),
            "lower_bound_real": a["excess"] / size,
            "lower_bound_catalog": a["excess"] / n,
        }
        for tag in ("g0", "g3"):
            sid = arr(f"pilot_{tag}_sid_{n}")

            def split_count(edges, sid=sid):
                u, v = slots[edges].T
                return int((sid[u] != sid[v]).any(axis=1).sum())

            result[tag] = {"exact_split": split_count(x), "near_split": split_count(y)}
        out[str(n)] = result
    report("creatives", out)


if __name__ == "__main__":
    main()
