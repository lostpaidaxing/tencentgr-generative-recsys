"""Bounds-checked loader for chronological history. Indexes are global offsets, end exclusive."""

import numpy as np

from .common import arr
from .timeline import prefix_indices

TIME_FIELDS = (
    "session_id",
    "in_session_pos",
    "time_since_session_start",
    "log_dt_bucket",
    "hour_bj",
    "consec_exp_cnt",
)


def slots(row, rank, n):
    idx = rank[row]
    return np.where((idx >= 0) & (idx < n), idx, -1).astype("i4")


def read_history(ptr, user, end, reps, fold=False):
    if not 0 <= user < len(ptr) - 1 or not ptr[user] <= end <= ptr[user + 1]:
        raise IndexError("cross-user read")
    return prefix_indices(ptr[user], end, reps, fold)


class Snapshot:
    def __init__(self, n=200000):
        if n not in (200000, 500000):
            raise ValueError(n)
        self.n = n
        for k in (
            "ptr",
            "uid",
            "rank",
            "catalog",
            "hist_row",
            "ts",
            "act",
            *TIME_FIELDS,
            "requests",
            "targets",
            "has_text",
            "item_cat",
        ):
            setattr(self, k, arr(k))
        self.content = arr(f"content_{n}")

    def request(self, index, fold=False):
        if not 0 <= index < len(self.requests):
            raise IndexError(index)
        u, end, y, num, w = self.requests[index]
        ix = read_history(self.ptr, u, end, self.consec_exp_cnt, fold)
        if not len(ix) or self.ts[ix[-1]] >= self.ts[end]:
            raise ValueError("bad cutoff")
        rid = self.hist_row[ix]
        target = self.targets[y : y + num]
        return {
            "uid": int(self.uid[u]),
            "window": int(w),
            "hist_row": rid,
            "hist_slot": slots(rid, self.rank, self.n),
            "act": self.act[ix],
            "ts": self.ts[ix],
            **{name: getattr(self, name)[ix] for name in TIME_FIELDS},
            "valid": np.ones(len(ix), bool),
            "content": self.content[rid],
            "has_text": self.has_text[rid],
            "item_cat": self.item_cat[rid],
        }, {"target_rid": target, "target_slot": slots(target, self.rank, self.n)}
