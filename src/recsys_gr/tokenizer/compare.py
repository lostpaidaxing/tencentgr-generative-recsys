"""Append a T-Cmp variant without rebuilding existing tries or D1."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..data.common import arr, check, unit
from .balanced import level
from .build import ROOT, digest, tag
from .report import stats
from .trie import arrays, export, load


def balanced81(n, ids, present, seed=42):
    z = arr("top81")[:n].astype("f4")
    z[~present] = z[present].mean(0)
    x = unit(z)
    prefix = np.zeros(n, "i4")
    books = []
    labels = []
    overflow = []
    for depth in range(3):
        code, center, spills = level(x, present, prefix, depth, 256, 8, seed + depth, 8)
        prefix = prefix * 256 + code
        x -= center[code]
        books.append(center)
        labels.append(code)
        overflow.append(spills)
    name = tag(n, "b81")
    book = np.stack(books)
    sid = np.stack(labels, 1).astype("u2")
    np.save(ROOT / f"sid_{name}.npy", sid)
    np.save(ROOT / f"books_{name}.npy", book)
    return sid, {
        "catalog_hash": digest(ids),
        "fit": int(present.sum()),
        "seed": seed,
        "source": 81,
        "books_hash": digest(book),
        "marginal_overflow": overflow,
        "sid_hash": digest(sid),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["b81", "ema82_30"], default="b81")
    p.add_argument("--train-ema", action="store_true", help="train 30 epochs before registering")
    p.add_argument("--device", default="cuda")
    p.add_argument("--sizes", nargs="+", type=int, choices=[200000, 500000], default=[200000, 500000])
    args = p.parse_args()
    if args.train_ema and args.variant != "ema82_30":
        p.error("--train-ema requires --variant ema82_30")
    file = Path("reports/tokenizer_sid_report.json")
    doc = json.loads(file.read_text("utf8"))
    for n in args.sizes:
        source = doc[str(n)]
        ids = arr("catalog")[:n]
        check(digest(ids) == source["catalog_hash"], "catalog")
        name = tag(n, args.variant)
        if args.variant == "b81":
            present = arr("has_81")[ids]
            sid, meta = balanced81(n, ids, present)
        else:
            if args.train_ema:
                from .ema import train

                train(n, 82, args.device, 30)
            present = arr("has_text")[ids]
            sid = np.load(ROOT / f"sid_{name}.npy")
            meta = json.loads((ROOT / f"{name}.json").read_text("utf8"))
            check(len(meta["history"]) == 30, "expect 30 epochs")
        check(
            meta["fit"] == present.sum()
            and meta["catalog_hash"] == source["catalog_hash"]
            and digest(sid) == meta["sid_hash"],
            "artifact mismatch",
        )
        meta.update(stats(sid, present))
        meta["trie_hash"] = export(ROOT, name, arrays(sid), source["catalog_hash"])
        load(ROOT, name, meta["trie_hash"])
        source["groups"][args.variant] = meta
        print(n, meta["collision"], meta["max"], flush=True)
    tmp = file.with_suffix(".pending")
    tmp.write_text(json.dumps(doc, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(file)


if __name__ == "__main__":
    main()
