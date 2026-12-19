"""Read-only adapters. Absolute D1 prefix ends become inclusive, user-local anchors."""

import json
from pathlib import Path

import numpy as np
import torch

from ..data.common import arr
from ..tokenizer.build import ROOT, digest, tag


class Dataset:
    def __init__(self, n=200000, group="g0", device="cpu", *, behavior=False):
        self.n, self.group, self.device = n, group, device
        (
            self.ptr,
            self.rid,
            self.act,
            self.ts,
            self.dt,
            self.rank,
            self.catalog,
            self.cat,
            self.text,
            self.q,
            self.y,
        ) = map(
            arr,
            (
                "ptr",
                "hist_row",
                "act",
                "ts",
                "log_dt_bucket",
                "rank",
                "catalog",
                "item_cat",
                "has_text",
                "requests",
                "targets",
            ),
        )
        self.behavior = behavior
        if behavior:
            self.gate, self.context = arr(f"g_{n}"), arr(f"c_{n}")
            if self.gate.shape != (n,) or self.context.shape != (n, 64):
                raise ValueError("behavior must be indexed by catalog slot")
        self.content = arr(f"content_{n}")
        self.sid = np.load(ROOT / f"sid_{tag(n, group)}.npy", allow_pickle=False)
        info = json.loads(Path("reports/tokenizer_sid_report.json").read_text(encoding="utf8"))[str(n)]
        self.groups = info["groups"]
        if (
            digest(self.sid) != info["groups"][group]["sid_hash"]
            or digest(self.catalog[:n]) != info["catalog_hash"]
        ):
            raise ValueError("SID version mismatch")
        self.trie_hash = self.groups[group]["trie_hash"]

    def tensor(self, a):
        return torch.as_tensor(a, device=self.device)

    def history(self, users, ends):
        if np.any((users < 0) | (users >= len(self.ptr) - 1)):
            raise ValueError("invalid user row")
        start = self.ptr[users]
        if np.any((ends <= start) | (ends >= self.ptr[users + 1])) or np.any(
            self.ts[ends - 1] >= self.ts[ends]
        ):
            raise ValueError("not a group boundary")
        offsets = np.arange((ends - start).max())
        valid = offsets[None, :] < (ends - start)[:, None]
        ix = start[:, None] + np.minimum(offsets, (ends - start - 1)[:, None])
        rid = np.where(valid, self.rid[ix], 0)
        slot = self.rank[rid]
        inside = valid & (slot >= 0) & (slot < self.n)
        codes = self.sid[np.where(inside, slot, 0)].astype("i4")
        codes[~inside] = -1
        batch = {
            k: self.tensor(v)
            for k, v in {
                "hist_sid": codes,
                "content": self.content[rid],
                "item_cat": self.cat[rid],
                "has_text": self.text[rid],
                "act": np.where(valid, self.act[ix], 0),
                "log_dt_bucket": np.where(valid, self.dt[ix], 0),
                "ts": np.where(valid, self.ts[ix], 0),
                "valid": valid,
            }.items()
        }

        if self.behavior:
            selected = slot[inside]
            x = np.zeros((*valid.shape, 64), dtype="f4")
            x[inside] = self.context[selected].astype("f4") * self.gate[selected, None]
            batch["behavior"] = self.tensor(x)
        return batch

    def anchors(self, row_ids):
        row_ids = np.asarray(row_ids)
        if row_ids.ndim != 1 or not len(row_ids) or np.any((row_ids < 0) | (row_ids >= len(self.q))):
            raise ValueError("invalid request index")
        q = self.q[row_ids]
        if np.any(q[:, 4] != 0):
            raise ValueError("training only")
        start = self.ptr[q[:, 0]]
        if (
            np.any(q[:, 1] <= start)
            or np.any(q[:, 1] >= self.ptr[q[:, 0] + 1])
            or np.any(self.ts[q[:, 1] - 1] >= self.ts[q[:, 1]])
        ):
            raise ValueError("bad anchor")
        source = np.repeat(np.arange(len(q)), q[:, 3])
        slots = self.rank[
            self.y[np.repeat(q[:, 2] - q[:, 3].cumsum() + q[:, 3], q[:, 3]) + np.arange(len(source))]
        ]
        keep = (slots >= 0) & (slots < self.n)
        if not keep.any():
            raise ValueError("no reachable labels")
        source = source[keep]
        users, u, counts = np.unique(q[source, 0], return_inverse=True, return_counts=True)
        ends = np.zeros(len(users), "i8")
        np.maximum.at(ends, u, q[source, 1])
        order = np.argsort(u, kind="stable")
        j = np.empty_like(order)
        j[order] = np.arange(len(order)) - np.repeat(counts.cumsum() - counts, counts)
        shape = (len(users), counts.max())
        weights = np.zeros(shape, "f4")
        anchor = np.zeros(shape, "i8")
        target = np.zeros((*shape, 3), "i8")
        weights[u, j] = 1 / np.bincount(source)[source]
        anchor[u, j] = q[source, 1] - self.ptr[users[u]] - 1
        target[u, j] = self.sid[slots[keep]]
        return self.history(users, ends), self.tensor(anchor), self.tensor(target), self.tensor(weights)

    def common_training_pairs(self, variant="pairs_p95", include_prior=False):
        if variant not in ("pairs", "pairs_p95") or self.group not in ("g0", "g3"):
            raise ValueError("common comparisons require G0 or G3")
        rows = arr(f"{variant}_{self.n}")
        with np.load(ROOT / f"common_{variant}_{self.n // 1000}k.npz") as bundle:
            expected = [
                digest(rows),
                self.groups["g0"]["sid_hash"],
                self.groups["g3"]["sid_hash"],
                digest(self.catalog[: self.n]),
            ]
            if not np.array_equal(bundle["source_hashes"], expected):
                raise ValueError("stale pair intersection")
            mask = bundle["mask"] & (rows[:, 4] == 0)
        if not include_prior:
            mask &= rows[:, 5] == 0
        return rows[mask]

    def preference(self, rows):
        if np.any(rows[:, 4] != 0):
            raise ValueError("training only")
        u, end = rows[:, 0], rows[:, 1]
        if np.any((u < 0) | (u >= len(self.ptr) - 1)):
            raise ValueError("invalid pair user")
        events = rows[:, 2:4]
        if np.any((events < end[:, None]) | (events >= self.ptr[u + 1, None])) or np.any(
            end <= self.ptr[u]
        ):
            raise ValueError("pair events outside user history or prefix")
        if np.any(self.ts[events[:, 1]] != self.ts[end]) or np.any(self.act[events] != [2, 1]):
            raise ValueError("incorrect preference anchor or actions")
        slots = self.rank[self.rid[rows[:, 2:4]]]
        if np.any((slots < 0) | (slots >= self.n)):
            raise ValueError("out-of-catalog pair")
        pair = self.tensor(self.sid[slots].astype("i8"))
        return (
            self.history(u, end),
            self.tensor((end - self.ptr[u] - 1)[:, None]),
            pair[:, :1],
            pair[:, 1:],
        )
