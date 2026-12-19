"""Frozen catalog acceptance. No query labels are used to fit books."""

import json
from pathlib import Path

import numpy as np

from ..data.calibrate import assign
from ..data.common import SPLITS, arr, check
from ..data.preferences import common_pairs
from .balanced import GROUPS
from .build import ROOT, digest, tag
from .trie import arrays, export, load


def stats(sid, present, k=256):
    key = sid.astype("i4") @ np.array([k * k, k, 1], "i4")
    _, rev, sizes = np.unique(key, return_inverse=True, return_counts=True)
    freq = np.stack([np.bincount(x, minlength=k) for x in sid.T])
    p = freq / len(sid)
    miss = np.bincount(rev[~present], minlength=len(sizes))
    return {
        "used": (freq > 0).sum(1).tolist(),
        "perplexity": np.exp(-(p * np.log(np.maximum(p, 1e-30))).sum(1)).tolist(),
        "leaves": len(sizes),
        "collision": 1 - len(sizes) / len(sid),
        "p95": float(np.quantile(sizes, 0.95)),
        "max": int(sizes.max()),
        "missing_leaves": int((miss > 0).sum()),
        "max_missing": int(miss.max()),
        "max_touching_missing": int(sizes[miss > 0].max(initial=0)),
        "real_collision": 1 - len(np.unique(key[present])) / int(present.sum()),
    }


def capacity_audit(n, ids, sid, books, g):
    """Nearest-code audit conditioned on the actual prefix. Keep the same books."""
    x = arr(f"z64_{n}")[ids].astype("f4")
    changed = []
    for j, book in enumerate(books):
        nearest = assign(x, book)
        changed.append(int((nearest != sid[:, j]).sum()))
        if j == 2:
            prefix = sid[:, 0].astype("i4") * 256 + sid[:, 1]
            _, sizes = np.unique(prefix * 256 + nearest, return_counts=True)
            greedy_mse = float(np.square(x - book[nearest]).sum(1).mean())
        x -= book[sid[:, j]]
        if j == 0 and g == "g3":
            x += 0.5 * np.linalg.norm(x, axis=1, keepdims=True) * arr(f"c_{n}") * arr(f"g_{n}")[:, None]
    return {
        "changed": changed,
        "nearest_last_collision": 1 - len(sizes) / n,
        "nearest_last_max": int(sizes.max()),
        "nearest_last_residual": greedy_mse,
        "actual_residual": float(np.square(x).sum(1).mean()),
    }


def migration(rows, sid0, sid3, n, variant):
    ok, div = common_pairs(rows, arr("hist_row"), arr("rank"), sid0, sid3)
    check(np.array_equal(div[:, 0] == 1, div[:, 1] == 1), "first split")
    np.savez(
        ROOT / f"common_{variant}_{n // 1000}k.npz",
        mask=ok,
        levels=div,
        source_hashes=np.array([digest(rows), digest(sid0), digest(sid3), digest(arr("catalog")[:n])]),
    )
    out = {}
    for w in (0, 2, 3):
        pick = rows[:, 4] == w
        matrix = np.bincount(4 * div[pick, 0] + div[pick, 1], minlength=16).reshape(4, 4)
        out[SPLITS[w]] = {
            "rows": int(pick.sum()),
            "common": int(matrix[1:, 1:].sum()),
            "fine": int(matrix[2:, 2:].sum()),
            "matrix": matrix.tolist(),
            "common_same": int((ok & pick & (rows[:, 5] == 0)).sum()),
            "fine_same": int((ok & pick & (rows[:, 5] == 0) & (div[:, 0] > 1)).sum()),
        }
    return out


def analyze(n, ema=True):
    root = ROOT
    ids = arr("catalog")[:n]
    present = arr("has_text")[ids]
    data = json.loads((root / f"build_{n}.json").read_text("utf8"))
    check(data["catalog_hash"] == digest(ids) and data["real"] == present.sum(), "catalog")
    tables = {}
    if ema:
        for variant in ("ema82", "ema82_slow"):
            name = tag(n, variant)
            if variant.endswith("_slow") and not (root / f"{name}.json").exists():
                continue
            meta = json.loads((root / f"{name}.json").read_text("utf8"))
            check(
                meta["fit"] == present.sum() and meta["catalog_hash"] == data["catalog_hash"],
                "EMA scope",
            )
            data["groups"][variant] = meta
    for g, meta in data["groups"].items():
        name = tag(n, g)
        sid = np.load(root / f"sid_{name}.npy")
        check(sid.shape == (n, 3) and digest(sid) == meta["sid_hash"], "version")
        tables[g] = sid
        meta.update(stats(sid, present))
        if g in GROUPS:
            book = np.load(root / f"books_{name}.npy")
            check(digest(book) == meta["books_hash"], "book")
            if g == "g0":
                first = book[0]
            check(
                np.array_equal(first, book[0]) and np.array_equal(tables["g0"][:, 0], sid[:, 0]),
                "first layer",
            )
            check(meta["max"] <= data["leaf_cap"], "leaf capacity")
            if g in ("g0", "g3"):
                meta["assignment_audit"] = capacity_audit(n, ids, sid, book, g)
        t = arrays(sid)
        meta["trie_hash"] = export(root, name, t, data["catalog_hash"])
        loaded = load(root, name, meta["trie_hash"])
        check(
            np.array_equal(
                loaded["leaf_keys"].repeat(np.diff(loaded["leaf_ptr"])),
                sid[loaded["leaf_slots"]].astype("i4") @ np.array([65536, 256, 1]),
            ),
            "CSR",
        )
    check(np.array_equal(tables["g0"], tables["g1"]), "zero refit control")
    check(data["groups"]["g0"]["books_hash"] == data["groups"]["g1"]["books_hash"], "zero books")
    data["preferences"] = {
        s: migration(arr(f"{s}_{n}"), tables["g0"], tables["g3"], n, s) for s in ("pairs", "pairs_p95")
    }
    return data


if __name__ == "__main__":
    out = {str(n): analyze(n) for n in [200000, 500000]}
    Path("reports/tokenizer_sid_report.json").write_text(
        json.dumps(out, indent=2, allow_nan=False), encoding="utf8"
    )
