"""Full catalog build. Writes exclusively below sid/ and tokenizer reports."""

import argparse
import hashlib
import json
import time

import numpy as np

from ..data.common import OUT, arr
from .balanced import gate_table, quantize

ROOT = OUT / "sid"


def tag(n, group):
    return f"{n // 1000}k_{group}"


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def build(n, steps=8, seed=42, leaf_cap=8):
    ROOT.mkdir(parents=True, exist_ok=True)
    ids = arr("catalog")[:n]
    real = arr("has_text")[ids]
    if len(np.unique(ids)) != n or np.any(ids <= 0):
        raise ValueError("catalog keys")

    def table(s):
        return arr(f"{s}_{n}")

    gates = gate_table(table("n_a"), table("n_b"), table("g2m"), table("g"))
    z = table("z64")[ids].astype("f4")
    meta = {
        "n": n,
        "real": int(real.sum()),
        "seed": seed,
        "iterations": steps,
        "leaf_cap": leaf_cap,
        "catalog_hash": digest(ids),
        "alpha": 0.5,
        "groups": {},
    }
    start = time.perf_counter()
    for group, sid, books, spills, mse in quantize(
        z, real, table("c"), gates, steps=steps, seed=seed, leaf_cap=leaf_cap
    ):
        name = tag(n, group)
        np.save(ROOT / f"sid_{name}.npy", sid)
        np.save(ROOT / f"books_{name}.npy", books)
        meta["groups"][group] = {
            "marginal_overflow": spills,
            "residual_mse_sum": mse,
            "elapsed_s": time.perf_counter() - start,
            "sid_hash": digest(sid),
            "books_hash": digest(books),
        }
        print(name, meta["groups"][group], flush=True)
        start = time.perf_counter()
    (ROOT / f"build_{n}.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", nargs="+", choices=[200000, 500000], type=int, default=[200000, 500000])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--leaf-cap", type=int, default=8)
    args = p.parse_args()
    for n in args.sizes:
        build(n, args.steps, args.seed, args.leaf_cap)
