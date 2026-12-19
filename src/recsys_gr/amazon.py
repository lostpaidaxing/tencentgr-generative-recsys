"""Strict chronological splits. Item zero is padding. Item one is unknown."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from pyarrow import csv


def read_events(root, source):
    if source == "amazon":
        df = csv.read_csv(root / "Video_Games.csv.gz")
        uid = df["user_id"].combine_chunks().dictionary_encode().indices.to_numpy()
        values = df["parent_asin"].combine_chunks().dictionary_encode()
        return (
            uid,
            values.indices.to_numpy(),
            df["timestamp"].to_numpy(),
            (df["rating"].to_numpy() >= 4).astype("i1"),
            values.dictionary.to_numpy(zero_copy_only=False),
        )


def split_events(events, limit, min_clicks, length):
    u, i, t, a, keys = events
    cuts = np.quantile(t, [0.8, 0.9], method="higher")
    if cuts[0] >= cuts[1]:
        raise ValueError("Insufficient timestamp range")
    order = np.lexsort((t, u))
    u, i, t, a = (x[order] for x in (u, i, t, a))
    del order
    train = t < cuts[0]
    pop = np.bincount(i[train & (a == 1)], minlength=len(keys))
    kept = np.flatnonzero(pop >= min_clicks)
    # Tie breaking must not use held-out popularity.
    kept = kept[np.lexsort((keys[kept], -pop[kept]))][:limit]
    if len(kept) < 10:
        raise ValueError("Too few candidate items")
    lookup = np.ones(len(keys), "i4")
    lookup[kept] = np.arange(len(kept)) + 2
    item = lookup[i]
    # Remove every event in the target timestamp group from its input.
    start = np.flatnonzero(np.r_[True, u[1:] != u[:-1]]).astype("i4")
    n = len(u)
    starts = np.diff(np.r_[start, n])
    user_pos = np.repeat(start, starts)
    stamp = np.flatnonzero(np.r_[True, (u[1:] != u[:-1]) | (t[1:] != t[:-1])]).astype("i4")
    group = np.repeat(stamp, np.diff(np.r_[stamp, n]))
    eligible = (a == 1) & (group > user_pos)
    report = {
        "events": n,
        "users": len(start),
        "cutoffs": cuts.tolist(),
        "catalog": len(kept),
        "items": len(np.unique(i)),
        "positives": int(a.sum()),
        "no_history": int(((a == 1) & ~eligible).sum()),
        "max_history": length,
    }
    rows = {}
    period = np.searchsorted(cuts, t, side="right")
    for s, name in enumerate(["train", "valid", "test"]):
        r = np.flatnonzero(eligible & (period == s))
        known = item[r] > 1
        report[name] = {
            "eligible": len(r),
            "in_catalog": int(known.sum()),
            "coverage": float(known.mean()) if len(r) else 0.0,
        }
        if s == 0:
            r = r[known]
        if not len(r):
            raise ValueError(f"Empty {name} partition")
        end = group[r]
        rows[name] = np.stack([end, np.minimum(length, end - user_pos[r]), item[r]], 1).astype("i4")
    pos = train & (a == 1) & (item > 1)
    users = np.repeat(np.arange(len(start), dtype="i4"), starts)
    mat = sp.csr_matrix(
        (np.ones(int(pos.sum()), "f"), (users[pos], item[pos] - 2)), shape=(len(start), len(kept))
    )
    mat.data.fill(1)
    return item, a, rows, keys[kept], pop[kept], mat, report


def unit(z):
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)


def collaborative(mat, seed):
    # Random projection of normalized item-item co-occurrences without the self loop.
    w = 1 / np.maximum(np.asarray(mat.sum(1)).ravel(), 1)
    scale = np.asarray(mat.sum(0)).ravel() ** -0.5
    z = np.random.default_rng(seed).standard_normal((mat.shape[1], 64), dtype=np.float32)
    x = (mat.T @ ((mat @ (z * scale[:, None])) * w[:, None])) * scale[:, None]
    x -= (np.asarray(mat.T @ w).ravel() * scale**2)[:, None] * z
    x[np.linalg.norm(x, axis=1) < 1e-5] = 0
    return unit(x)


def amazon_features(root, keys, seed):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    ids = set(keys)
    titles = {}
    with gzip.open(root / "meta_Video_Games.jsonl.gz", "rt", encoding="utf8") as f:
        for line in f:
            d = json.loads(line)
            if d["parent_asin"] in ids:
                titles[d["parent_asin"]] = d.get("title", "") + " " + " ".join(d.get("categories") or [])
    docs = [titles.get(k, "") for k in keys]
    m = TfidfVectorizer(min_df=2, sublinear_tf=True, dtype=np.float32).fit_transform(docs)
    z = TruncatedSVD(64, random_state=seed).fit_transform(m)
    return unit(z), docs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", choices=["amazon"])
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=200000)
    p.add_argument("--min-clicks", type=int, default=1)
    p.add_argument("--length", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    c = p.parse_args()
    c.out.mkdir(parents=True, exist_ok=True)
    item, a, rows, keys, pop, mat, report = split_events(
        read_events(c.root, c.source), c.limit, c.min_clicks, c.length
    )
    report.update(source=c.source, seed=c.seed, limit=c.limit, min_clicks=c.min_clicks)
    print(report, flush=True)
    content, titles = amazon_features(c.root, keys, c.seed) if c.source == "amazon" else (None, [])
    collab = collaborative(mat, c.seed)
    report["content_missing"] = int((np.linalg.norm(content, axis=1) == 0).sum())
    report["collab_missing"] = int((np.linalg.norm(collab, axis=1) == 0).sum())
    np.savez(c.out / "events.npz", item=item, action=a + 1, pop=pop, **rows)
    np.savez(c.out / "features.npz", content=content, collab=collab, ids=keys.astype(str))
    if titles:
        (c.out / "titles.json").write_text(json.dumps(titles, ensure_ascii=False), encoding="utf8")
    (c.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
