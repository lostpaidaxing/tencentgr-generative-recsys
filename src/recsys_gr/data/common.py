import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .download import ROOT, metadata

OUT = Path(os.getenv("GR_OUT", "data/processed"))
REPORT = Path(os.getenv("GR_REPORT", "reports"))
OUT.mkdir(parents=True, exist_ok=True)
REPORT.mkdir(parents=True, exist_ok=True)
I = 4783154
U = 1001845
ITEM_COLS = ["100", "101", "102", "112", "114", "115", "116", "117", "118", "119", "120", "121", "122"]
SINGLE = ["103", "104", "105", "109"]
MULTI = ["106", "107", "108", "110"]
SPLITS = ("train", "va", "vb", "test")


def save(name, a):
    np.save(OUT / (name + ".npy"), a, allow_pickle=False)


def new(name, dtype, shape):
    if np.isscalar(shape):
        shape = (int(shape),)
    return np.lib.format.open_memmap(OUT / (name + ".npy"), "w+", dtype=dtype, shape=shape)


def arr(name):
    return np.load(OUT / (name + ".npy"), mmap_mode="r", allow_pickle=False)


def report(name, data):
    s = json.dumps(data, ensure_ascii=False, indent=2, default=lambda x: x.tolist(), allow_nan=False)
    temp = REPORT / (name + ".tmp")
    temp.write_text(s, encoding="utf8")
    temp.replace(REPORT / (name + ".json"))
    print(name, s[:580], flush=True)


def read(name):
    return json.loads((REPORT / (name + ".json")).read_text(encoding="utf8"))


def batches(folder, batch=4096):
    files = sorted((ROOT / folder).glob("*.parquet"))
    expected = [
        e
        for e in metadata()
        if e["rfilename"].startswith(folder + "/") and e["rfilename"].endswith(".parquet")
    ]
    if len(files) != len(expected) or not files:
        raise ValueError((folder, len(files), len(expected)))
    for p, e in zip(files, expected):
        if p != ROOT / e["rfilename"] or p.stat().st_size != e["size"]:
            raise ValueError(p)
        yield from pq.ParquetFile(p).iter_batches(batch_size=batch, use_threads=False)


def qtile(a):
    return np.quantile(a, [0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1]).tolist() if len(a) else []


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-10)


def check(ok, label):
    if not ok:
        raise ValueError(label)


def hasher(salt, values):
    # Stable across Python processes, operating systems and data-loader workers.
    return np.fromiter(
        (
            hashlib.blake2b((salt + ":" + str(int(u))).encode(), digest_size=8).digest()[0] & 1
            for u in values
        ),
        dtype="u1",
        count=len(values),
    )
