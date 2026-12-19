"""Frozen evaluation statistics. Raw request arrays are for local audits only."""

from pathlib import Path

import numpy as np

from recsys_gr.data.common import arr
from recsys_gr.ranker.cache import digest, labels, requests
from recsys_gr.ranker.index import flat

from .metrics import bucket_transition, retrieval
from .summarize_suite import clustered_delta


def hits_at(slots, y, lengths):
    """Return ranks of individual positives, plus best rank per request. 0 means absent."""
    if slots.shape != (len(lengths), 100) or not np.issubdtype(slots.dtype, np.integer):
        raise ValueError("expected 100 integer predictions per row")
    ranks = np.zeros(len(y), dtype=np.uint8)
    rows = np.repeat(np.arange(len(lengths)), lengths)
    for i in range(0, len(y), 16384):
        sl = slice(i, i + 16384)
        x = slots[rows[sl]]
        order = np.sort(x, axis=1)
        if ((order[:, 1:] == order[:, :-1]) & (order[:, 1:] >= 0)).any():
            raise ValueError("duplicate candidate")
        match = (x == y[sl, None]) & (y[sl, None] >= 0)
        ranks[sl] = (1 + match.argmax(1)) * match.any(1)
    best = np.minimum.reduceat(np.where(ranks > 0, ranks, 101), lengths.cumsum() - lengths)
    return ranks, np.where(best == 101, 0, best).astype("u1")


def flags(rank, k):
    return (rank > 0) & (rank <= k)


def rate(use, hit):
    n = int(use.sum())
    h = int(hit[use].sum())
    return {"requests": n, "hits": h, "rate": h / n if n else None}


class Scorecard:
    def __init__(self, root, final, limit, cuts):
        self.root = Path(root)
        self.final = final
        t1, t2 = cuts
        if final and limit:
            raise ValueError("no partial final cohort")
        self.q, target = requests("test" if final else "vb", limit, final)
        q = self.q
        self.user = arr("uid")[q[:, 0]]
        self.end = q[:, 1]
        self.lengths = q[:, 3]
        self.rows = np.repeat(np.arange(len(q)), self.lengths)
        self.starts = self.lengths.cumsum() - self.lengths
        self.y = labels(q, target, 500000)
        self.gold = np.full((len(q), self.lengths.max()), -1, np.int64)
        self.gold[self.rows, np.arange(len(self.y)) - self.starts[self.rows]] = self.y
        ts = arr("ts")[self.end]
        if (
            len(np.unique(self.user)) != len(q)
            or (final and np.any(ts < t2))
            or (not final and np.any(ts >= t2))
        ):
            raise ValueError("invalid cohort")
        if not np.all(arr("ts")[self.end - 1] < ts):
            raise ValueError("history includes target second")
        self.covered = np.logical_or.reduceat(self.y >= 0, self.starts)
        self.pop = arr("counts")[2, arr("catalog")[:500000]]
        self.transition = bucket_transition(
            *map(arr, ("ptr", "ts", "hist_row", "act")),
            q,
            flat(target, q),
            t1,
            final_cut=t2 if final else None,
        )["bucket"]
        self.raw = {
            "uid": self.user,
            "end": self.end,
            "lengths": self.lengths,
            "transition": self.transition,
            "targets": self.y,
        }
        self.report = {
            "split": "test" if final else "vb",
            "requests": len(q),
            "covered": int(self.covered.sum()),
            "targets": len(self.y),
            "request_hash": digest(q),
            "labels_hash": digest(self.y),
            "metrics": {},
            "oracle": {},
            "paired": {},
        }
        self.contexts = None
        self.final_cut = t2 if final else None

    def oracle(self, key, h):
        if len(h) != len(self.q) or np.any(h & ~self.covered):
            raise ValueError("invalid oracle")
        self.report["oracle"][key] = rate(np.ones(len(h), bool), h)
        self.raw["oracle_" + key] = h

    def add(self, name, slots):
        if name in self.report["metrics"]:
            raise ValueError("duplicate result")
        m, hit = retrieval(slots, self.y, self.lengths, self.pop)
        ranks, best = hits_at(slots, self.y, self.lengths)
        if not np.array_equal(hit, flags(best, 50)):
            raise ValueError("inconsistent HR")
        self.raw["target_" + name] = ranks
        self.raw["rank_" + name] = best
        for k in (10, 50, 100):
            m[f"hits{k}"] = int(flags(best, k).sum())
            m[f"hr{k}"] = float(flags(best, k).mean())
        m["transition"] = {
            key: rate(self.transition == j, hit)
            for j, key in enumerate(
                ("no_history_click", "unsupported", "one_other", "multiple_others"), -1
            )
        }
        m["prediction_hash"] = digest(slots.astype("i4", copy=False))
        self.report["metrics"][name] = m

    def gauc(self, name, key, auc):
        if self.contexts is None:
            self.contexts = key
            self.raw["contexts"] = key
        if not np.array_equal(key, self.contexts) or not np.isfinite(auc).all():
            raise ValueError("unaligned exposure")
        self.raw["auc_" + name] = auc
        self.report["metrics"][name].update(gauc=float(auc.mean()), contexts=len(auc))

    def contrast(self, name, left, right):
        out = {}
        for k in (10, 50, 100):

            def ranks(group, k=k):
                return np.stack([flags(self.raw["rank_" + n], k) for n in group])

            out[f"hr{k}"] = clustered_delta(self.user, self.end, ranks(left), ranks(right))
        if all("auc_" + x in self.raw for x in left + right):

            def auc(group):
                return np.stack([self.raw["auc_" + n] for n in group])

            out["gauc"] = clustered_delta(*self.contexts.T, auc(left), auc(right))
        freq = self.pop[self.y.clip(min=0)]
        for label, mask in (("head", freq >= 51), ("mid", (freq >= 4) & (freq <= 50))):
            mask = mask & (self.y >= 0)
            if mask.any():

                def counts(group, mask=mask):
                    return np.stack(
                        [
                            np.add.reduceat(
                                (mask & flags(self.raw["target_" + n], 50)).astype(int), self.starts
                            )
                            for n in group
                        ]
                    )

                out[label] = clustered_delta(
                    self.user,
                    self.end,
                    counts(left),
                    counts(right),
                    denominator=np.add.reduceat(mask.astype(int), self.starts),
                )
        self.report["paired"][name] = out
