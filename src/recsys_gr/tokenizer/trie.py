"""Compact sorted-key CSR, plus constant-time dense legality masks."""

import hashlib
import json

import numpy as np


def arrays(sid, k=256):
    if (
        sid.ndim != 2
        or sid.shape[1] != 3
        or not len(sid)
        or sid.dtype.kind not in "iu"
        or sid.min() < 0
        or sid.max() >= k
    ):
        raise ValueError("invalid SID")
    code = sid.astype("i4") @ np.array([k * k, k, 1], "i4")
    slots = np.argsort(code, kind="stable").astype("i4")
    keys, start = np.unique(code[slots], return_index=True)
    ptr = np.append(start, len(slots)).astype("i4")
    l3 = np.zeros((k, k, k), bool)
    l3.ravel()[keys] = True
    l2 = l3.any(-1)
    return {
        "trie_L1": l2.any(-1),
        "trie_L2": l2,
        "trie_L3": l3,
        "leaf_keys": keys,
        "leaf_ptr": ptr,
        "leaf_slots": slots,
    }


def trie_hash(t, catalog_hash):
    h = hashlib.sha256(catalog_hash.encode("ascii"))
    for name in sorted(t):
        h.update(name.encode())
        h.update(np.ascontiguousarray(t[name]))
    return h.hexdigest()


def export(root, name, t, catalog_hash):
    h = trie_hash(t, catalog_hash)
    np.savez(root / f"trie_{name}.npz", **t)
    binding = {"catalog_hash": catalog_hash, "trie_hash": h}
    (root / f"trie_{name}.json").write_text(json.dumps(binding), encoding="utf8")
    return h


def load(root, name, expected_hash):
    binding = json.loads((root / f"trie_{name}.json").read_text(encoding="utf8"))
    with np.load(root / f"trie_{name}.npz", allow_pickle=False) as f:
        t = dict(f)
    if binding["trie_hash"] != expected_hash or trie_hash(t, binding["catalog_hash"]) != expected_hash:
        raise ValueError("checkpoint/trie mismatch")
    return t
