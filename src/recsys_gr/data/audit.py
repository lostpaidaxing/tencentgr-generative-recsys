"""Validate physical schema and build feature tables keyed by RID."""

import hashlib
import pickle
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .common import (
    ITEM_COLS,
    MULTI,
    ROOT,
    SINGLE,
    I,
    U,
    arr,
    batches,
    check,
    metadata,
    new,
    report,
    save,
)
from .download import digest


class IndexReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {("collections", "defaultdict"), ("builtins", "dict"), ("builtins", "int")}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError((module, name))


def index():
    e = next(e for e in metadata() if e["rfilename"] == "indexer.pkl")
    check(digest(ROOT / "indexer.pkl", e), "bad index digest")
    with (ROOT / "indexer.pkl").open("rb") as f:
        d = IndexReader(f).load()
    stats = {"feature_sizes": {k: len(v) for k, v in d["f"].items()}, "actions": d.get("a")}
    for k, n in [("u", U), ("i", I)]:
        mapping = d[k]
        r = np.fromiter(mapping.values(), "i8")
        check(len(mapping) == n and r.min() == 1 and r.max() == n and np.bincount(r)[1:].min() == 1, k)
        stats[k] = [len(r), type(next(iter(mapping))).__name__, int(r.min()), int(r.max())]
        if k == "i":
            oid = np.fromiter(mapping.keys(), "i8")
            out = new("rid_oid", "i8", n + 1)
            out[r] = oid
            order = np.argsort(oid)
            save("oid_sorted", oid[order])
            save("oid_rid", r[order].astype("i4"))
    report("index", stats)


def schema():
    stats = {}
    for f in sorted(ROOT.rglob("*.parquet")):
        group = f.parent.name
        pf = pq.ParquetFile(f)
        sig = pf.schema_arrow.remove_metadata()
        code = hashlib.sha256(sig.serialize().to_pybytes()).hexdigest()
        r = stats.setdefault(
            group,
            {
                "schema": str(sig),
                "arrow_sha256": code,
                "shards": 0,
                "rows": 0,
                "bytes": 0,
                "leaf_nulls": Counter(),
            },
        )
        check(code == r["arrow_sha256"], f)
        r["shards"] += 1
        r["rows"] += pf.metadata.num_rows
        r["bytes"] += f.stat().st_size
        for g in range(pf.num_row_groups):
            rg = pf.metadata.row_group(g)
            for j in range(rg.num_columns):
                c = rg.column(j)
                st = c.statistics
                if st and st.has_null_count:
                    r["leaf_nulls"][c.path_in_schema] += st.null_count
                else:
                    r.setdefault("stats_missing", Counter())[c.path_in_schema] += 1
    report("schema", stats)


def ids(b, n, seen):
    x = b.column(0).to_numpy()
    check(
        x.min() >= 1 and x.max() <= n and not seen[x].any() and len(np.unique(x)) == len(x),
        "invalid or repeated RID",
    )
    seen[x] = True
    return x


def integer(a):
    check(pa.types.is_int64(a.type), a.type)
    x = a.fill_null(-1).to_numpy()
    check(x.min() >= -1 and x.max() < 2**31, "invalid feature")
    return x


def attributes():
    stats = {}
    for table, n, cols, name in [
        ("item_feat", I, ITEM_COLS, "item_cat"),
        ("user_feat", U, SINGLE, "user_cat"),
    ]:
        seen = np.zeros(n + 1, bool)
        out = new(name, "i4", (n + 1, len(cols)))
        nulls, empty, clip, inner = Counter(), Counter(), Counter(), Counter()
        if table == "user_feat":
            multi = new("user_multi", "i4", (n + 1, 4, 32))
            lengths = new("user_lengths", "i2", (n + 1, 4))
        for b in batches(table, 32768):
            r = ids(b, n, seen)
            for j, col in enumerate(cols):
                a = b.column(col)
                nulls[col] += a.null_count
                out[r, j] = integer(a)
            if table == "user_feat":
                for j, col in enumerate(MULTI):
                    a = b.column(col)
                    v = a.value_lengths().fill_null(-1).to_numpy()
                    nulls[col] += a.null_count
                    empty[col] += int((v == 0).sum())
                    clip[col] += int((v > 32).sum())
                    inner[col] += a.flatten().null_count
                    lengths[r, j] = np.minimum(v, 32)
                    buf = np.full((len(v), 32), -1, "i4")
                    flat = a.flatten()
                    if len(flat):
                        vals = integer(flat)
                        counts = np.maximum(v, 0)
                        ix = np.repeat(np.arange(len(v)), counts)
                        pos = np.arange(len(ix)) - np.repeat(counts.cumsum() - counts, counts)
                        good = pos < 32
                        buf[ix[good], pos[good]] = vals[good]
                    multi[r, j, :] = buf
        check(seen.sum() == n, table)
        stats[table] = {
            "keys": int(seen.sum()),
            "null": nulls,
            "empty": empty,
            "truncated": clip,
            "inner_null": inner,
        }
    oid = arr("oid_sorted")
    seen = np.zeros(660000, bool)
    keys = []
    nulls, field_nulls = Counter(), Counter()
    for b in batches("candidate", 16384):
        key = b.column("item_id").to_numpy()
        r = b.column("retrieval_id").to_numpy()
        check(
            r.min() >= 0 and r.max() < len(seen) and not seen[r].any() and len(np.unique(r)) == len(r),
            "candidate",
        )
        seen[r] = True
        keys.append(key)
        for col in ITEM_COLS:
            f = b.column(col)
            nulls[col] += f.null_count
            for a in ("cold_start", "feature_value"):
                field_nulls[col + "." + a] += f.field(a).null_count
    keys = np.concatenate(keys)
    check(seen.all() and len(np.unique(keys)) == len(seen), "candidate duplicates")
    stats["candidate"] = {
        "keys": len(keys),
        "overlap": int(np.isin(keys, oid, kind="sort").sum()),
        "null": nulls,
        "field_null": field_nulls,
    }
    report("attrs", stats)


if __name__ == "__main__":
    index()
    attributes()
