"""Sequential FP16 stores with explicit RID->file-row indirection."""

import argparse
import hashlib
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .common import ROOT, I, arr, check, metadata, new, report, save, unit


def stage(mid, width, wait):
    folder = f"mm_emb/emb_{mid}_{width}_parquet/"
    files = sorted(
        (
            e
            for e in metadata()
            if e["rfilename"].startswith(folder) and e["rfilename"].endswith(".parquet")
        ),
        key=lambda x: x["rfilename"],
    )
    keys, ids = arr("oid_sorted"), arr("oid_rid")
    rank = arr("rank")
    path_index = np.full(I + 1, -1, "i4")
    has = np.zeros(I + 1, bool)
    table = new(f"emb{mid}", "f2", (I, width))
    top = new(f"top{mid}", "f2", (500000, width))
    raw = nullkey = empty = nullvec = unmatched = bad = pos = 0
    fingerprints = new("source_hash" + str(mid), "S16", 500000)
    for e in files:
        f = ROOT / e["rfilename"]
        deadline = time.monotonic() + wait
        while not f.exists() and time.monotonic() < deadline:
            time.sleep(4)
        check(f.exists() and f.stat().st_size == e["size"], f)
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=4096, columns=["anonymous_cid", "emb"], use_threads=False):
            col = b.column(0)
            nullkey += col.null_count
            oid = col.fill_null("-1").cast(pa.int64())
            check(oid.cast(pa.string()).equals(col.fill_null("-1")), "OID format")
            oid = oid.to_numpy()
            v = b.column(1)
            lens = v.value_lengths().fill_null(-1).to_numpy()
            empty += int((lens == 0).sum())
            nullvec += v.null_count
            check(np.isin(lens, [width, -1, 0]).all(), "width")
            raw += len(oid)
            loc = np.searchsorted(keys, oid).clip(0, len(keys) - 1)
            ok = keys[loc] == oid
            unmatched += int((~ok).sum())
            ix = ids[loc[ok]]
            check((path_index[ix] < 0).all() and len(np.unique(ix)) == len(ix), "duplicate mapped CID")
            path_index[ix] = np.arange(pos, pos + len(ix))
            z = v.flatten().fill_null(float("nan")).to_numpy().reshape(-1, width)
            if len(z) != len(lens):
                buf = np.zeros((len(lens), width), z.dtype)
                buf[lens == width] = z
                z = buf
            z = z[ok]
            sel = rank[ix]
            mask = (sel >= 0) & (sel < len(top))
            for row, slot in zip(z[mask], sel[mask]):
                fingerprints[slot] = hashlib.blake2b(row, digest_size=16).digest()
            x = z.astype("f4")
            good = np.isfinite(x).all(1) & (np.linalg.norm(x, axis=1) > 1e-10)
            bad += int((~good).sum())
            x[~good] = 0
            has[ix] = good
            norm = unit(x)
            top[sel[mask]] = norm[mask]
            table[pos : pos + len(ix)] = norm
            pos += len(ix)
        print(mid, f.name[:10], raw, flush=True)
    table.flush()
    top.flush()
    save(f"emb{mid}_row", path_index)
    save("has_text" if mid == 82 else "has_81", has)
    report(
        f"emb{mid}",
        {
            "shards": len(files),
            "rows": raw,
            "mapped": pos,
            "null_keys": nullkey,
            "empty": empty,
            "null_lists": nullvec,
            "unmatched": unmatched,
            "nonfinite_or_zero": bad,
            "valid": int(has.sum()),
            "missing": I - int(has.sum()),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wait", type=int, default=0)
    opts = p.parse_args()
    stage(81, 32, opts.wait)
    stage(82, 1024, opts.wait)
