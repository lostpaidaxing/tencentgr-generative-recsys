"""Full offline validation separate from unit tests. Raises on the first violated invariant."""

import hashlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit

from .common import OUT, ROOT, arr, check, read, report
from .download import digest, metadata
from .preferences import common_pairs
from .reader import Snapshot


@njit(cache=True)
def check_pairs(rows, p, t, rid, a, salt, cuts, margin, near):
    """Independently recheck every available click and follow-up within the fold."""
    for u, end, pos, neg, w, prior in rows:
        lo, hi = p[u], p[u + 1]
        if not (lo < end <= neg < hi and end <= pos < hi and t[end - 1] < t[end] == t[neg]):
            return False
        if a[neg] != 1 or a[pos] != 2 or rid[neg] == rid[pos]:
            return False
        if prior == 0 and t[pos] != t[neg]:
            return False
        if prior and not (0 < t[pos] - t[neg] <= near):
            return False
        if w not in (0, 2, 3) or (w == 2 and salt[u] != 1):
            return False
        left = 0 if w == 0 else cuts[0] if w == 2 else cuts[1]
        right = cuts[0] if w == 0 else cuts[1] if w == 2 else 2**62
        if not (left <= t[neg] <= t[pos] and t[pos] + margin < right):
            return False
        observed = False
        for j in range(lo, hi):
            if left <= t[j] < right:
                if rid[j] == rid[neg] and a[j] == 2:
                    return False
                if t[j] >= t[pos] + margin:
                    observed = True
        if not observed:
            return False
    return True


def files():
    entries = metadata()
    expected = {f["path"]: f for f in read("files")["files"]}
    check(set(expected) == {e["rfilename"] for e in entries}, "incomplete manifest")
    for e in entries:
        path = e["rfilename"]
        check(digest(ROOT / path, e) == expected[path]["sha256"], path)
    # Validate every source key, including those with no RID in the historical universe.
    for mid, width in [(81, 32), (82, 1024)]:
        arrays = []
        for f in (ROOT / f"mm_emb/emb_{mid}_{width}_parquet").glob("*.parquet"):
            arrays.append(
                pq.read_table(f, columns=["anonymous_cid"]).column(0).cast(pa.int64()).to_numpy()
            )
        ids = np.concatenate(arrays)
        check(len(np.unique(ids)) == len(ids), "duplicate embedding OID")
    return len(entries)


def validate():
    count = files()
    t, p, a, q, rank, keys = map(arr, ["ts", "ptr", "act", "requests", "rank", "catalog"])
    check(len(t) == p[-1] and np.all(np.diff(p) >= 0), "csr")
    check(np.array_equal(rank[keys], np.arange(len(keys))), "slot order")
    check(len(q) == read("samples")["groups"], "query count")
    cut = np.array(read("events")["cuts"])
    for i in range(0, len(q), 65536):
        b = q[i : i + 65536]
        u, end = b[:, 0], b[:, 1]
        check(np.all((end > p[u]) & (end < p[u + 1]) & (t[end - 1] < t[end])), "bad anchor")
        check(
            np.all(np.searchsorted(cut, t[end], side="right") == np.array([0, 1, 1, 2])[b[:, 4]]),
            "bad time",
        )
    for n in [200000, 500000]:
        check(abs(np.exp(arr(f"logq_{n}").astype("f8")).sum() - 1) < 1e-6, "sampled softmax")
        check(
            arr("train_target_freq")[:n].sum() == read("samples")[str(n)]["train"]["reachable"],
            "logQ scope",
        )
        for variant in ("pairs", "pairs_p95"):
            spec = read(variant)[str(n)]
            if variant == "pairs_p95":
                check(spec["margin"] == int(np.ceil(read("timeline")["delay_quantiles"][7])), "P95")
            check(
                check_pairs(
                    arr(f"{variant}_{n}"),
                    p,
                    t,
                    arr("hist_row"),
                    a,
                    arr("rank_val"),
                    cut,
                    spec["margin"],
                    spec["near"],
                ),
                "censored or false negative",
            )
        pairs = arr(f"pairs_{n}")
        check(np.all(t[pairs[:, 1] - 1] < t[pairs[:, 3]]), "preference leakage")
        check(np.all((a[pairs[:, 2]] == 2) & (a[pairs[:, 3]] == 1)), "preference actions")
        masks, levels = common_pairs(
            pairs, arr("hist_row"), rank, arr(f"pilot_g0_sid_{n}"), arr(f"pilot_g3_sid_{n}")
        )
        check(
            np.array_equal(masks, arr(f"pilot_common_{n}"))
            and np.array_equal(levels, arr(f"pilot_levels_{n}")),
            "pair intersection",
        )
        check(np.all((arr(f"g_{n}") >= 0) & (arr(f"g_{n}") <= arr(f"g2m_{n}"))), "gate range")
        snap = Snapshot(n)
        for i in np.r_[0, len(q) - 1, np.random.default_rng(42).integers(len(q), size=256)]:
            x, y = snap.request(i)
            xf, yf = snap.request(i, True)
            check(
                np.array_equal(y["target_rid"], yf["target_rid"]) and len(x["ts"]) >= len(xf["ts"]),
                "RLE disagreement",
            )
    outputs = {}
    for f in sorted(OUT.glob("*.npy")):
        x = arr(f.stem)
        outputs[f.name] = {"shape": x.shape, "dtype": str(x.dtype), "bytes": f.stat().st_size}
    for f in sorted(OUT.glob("*.npz")):
        outputs[f.name] = {"bytes": f.stat().st_size}
    for name, entry in outputs.items():
        with (OUT / name).open("rb") as f:
            entry["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    report(
        "validation",
        {"raw_sha256_files": count, "anchors": len(q), "read_checks": 516, "outputs": outputs},
    )


if __name__ == "__main__":
    validate()
