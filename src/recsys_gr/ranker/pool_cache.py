"""Opt-in local V1 pool store. No per-item feature copies, labels or learned IDs."""

import json
import shutil
from pathlib import Path

import numpy as np
import torch

from .cache import cohort_binding, file_hash, request_columns

# The fourth field is validity. The final three integer arrays are losslessly
# compacted on disk; callers see int64 again. IDs fit the 500k, 256^3 contract.
FIELDS = (
    "query",
    "history",
    "history_mask",
    "valid",
    "slots",
    "joint",
    "path_logp",
    "leaf_size",
    "cosine",
    "leaf_id",
)
IDS = ("slots", "leaf_size", "leaf_id")
DTYPES = {
    k: np.dtype("i4" if k in IDS else "?" if k in ("valid", "history_mask") else "f4") for k in FIELDS
}


class PoolCache:
    """Publish the manifest last. A partial or mismatched directory cannot be reused."""

    def __init__(self, root, split, q, binding):
        base = Path(root).resolve()
        if "phase2" not in base.parts or split not in ("va", "vb"):
            raise PermissionError("new phase2 validation cache required")
        self.root = base / split
        self.meta = {"format": 1, "cohort": cohort_binding(q, split), "source": binding}
        self.identity = request_columns(q)
        self.path = self.root / "manifest.json"
        self.reuse = self.root.exists()
        self.n = len(q)
        self.position = 0
        if self.reuse:
            if not self.path.is_file():
                raise ValueError("incomplete pool")
            stored = json.loads(self.path.read_text("utf8"))
            if stored["meta"] != self.meta:
                raise ValueError("wrong generator, codebook, precision or request cohort")
            for k in (*FIELDS, *self.identity):
                if file_hash(self.root / f"{k}.npy") != stored["hashes"][k]:
                    raise ValueError("pool digest mismatch " + k)
            if any(
                not np.array_equal(np.load(self.root / f"{k}.npy", allow_pickle=False), x)
                for k, x in self.identity.items()
            ):
                raise ValueError("pool request mismatch")
            self.trace = stored["survival"]
            # Private mappings protect files even if an in-place torch op slips in.
            self.arrays = {
                k: np.load(self.root / f"{k}.npy", mmap_mode="c", allow_pickle=False) for k in FIELDS
            }
        else:
            self.root.mkdir(parents=True, exist_ok=False)
            for k, v in self.identity.items():
                np.save(self.root / f"{k}.npy", v, allow_pickle=False)
            self.arrays = {}

    def append(self, packed):
        count = len(packed[0])
        if self.reuse or not count or self.position + count > self.n:
            raise ValueError("invalid pool append")
        if not self.arrays:
            required = self.n * sum(
                x[0].numel() * DTYPES[k].itemsize for k, x in zip(FIELDS, packed, strict=True)
            )
            if required + 2**20 > shutil.disk_usage(self.root).free:
                raise OSError(f"pool store requires {required} bytes")
        for key, x in zip(FIELDS, packed, strict=True):
            if key not in self.arrays:
                self.arrays[key] = np.lib.format.open_memmap(
                    self.root / f"{key}.npy", mode="w+", dtype=DTYPES[key], shape=(self.n, *x.shape[1:])
                )
            a = self.arrays[key]
            if x.shape != (count, *a.shape[1:]):
                raise ValueError("pool shape changed")
            a[self.position : self.position + count] = x.detach().cpu().numpy()
        self.position += count

    def finish(self, trace):
        if self.reuse or self.position != self.n:
            raise ValueError("incomplete or read-only pool")
        for x in self.arrays.values():
            x.flush()
        hashes = {k: file_hash(self.root / f"{k}.npy") for k in (*FIELDS, *self.identity)}
        tmp = self.path.with_suffix(".partial")
        tmp.write_text(
            json.dumps(
                {"meta": self.meta, "hashes": hashes, "survival": trace}, sort_keys=True, allow_nan=False
            ),
            encoding="utf8",
        )
        tmp.replace(self.path)
        self.reuse = True
        self.trace = trace

    def tensors(self):
        return [torch.from_numpy(self.arrays[k]) for k in FIELDS]
