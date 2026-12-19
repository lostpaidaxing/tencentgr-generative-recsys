"""Inter-runtime top-100 contract. Request ids are absolute exclusive history ends."""

import hashlib
import json
from pathlib import Path

import numpy as np

from recsys_gr.data.common import arr, read

from .index import flat

SPLITS = {"va": 1, "va_last": 1, "vb": 2, "test": 3}


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def request_columns(q):
    """V1 identity keeps absolute end and its event time, never a history feature."""
    return {"uid": arr("uid")[q[:, 0]], "req_idx": q[:, 1], "ts": arr("ts")[q[:, 1]]}


def cohort_binding(q, split):
    if split not in ("va", "vb") or not len(q) or not (q[:, 4] == SPLITS[split]).all():
        raise ValueError("expected validation requests")
    return {
        "split": split,
        "request_hash": digest(q),
        **{k + "_hash": digest(x) for k, x in request_columns(q).items()},
    }


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inference_amp(*metadata):
    """Old untagged candidates stay readable. Reject conflicting declared precision."""
    declared = {m["inference"]["amp"] for m in metadata if "inference" in m}
    if len(declared) > 1 or not declared.issubset({"bf16", "fp32"}):
        raise ValueError("cache inference precision mismatch")
    return next(iter(declared), None)


def verify_amp(binding, bf16):
    if "amp" in binding and binding["amp"] != ("bf16" if bf16 else "fp32"):
        raise ValueError("replay precision differs from candidate export")


def require_ranker(path, *, allow_legacy=True):
    """Never infer successful training from an old checkpoint left in the run directory."""
    path = Path(path)
    status = path.parent / "ranker_status.json"
    if not status.exists() and allow_legacy:
        return
    info = json.loads(status.read_text(encoding="utf8"))
    if info["state"] == "rrf_only":
        raise RuntimeError("no V-A positives: RRF only; previous ranker weights are invalid")
    if info["state"] != "ready" or info["va_positive"] < 1:
        raise RuntimeError("ranker training incomplete")
    if info["weights"].get(path.name) != file_hash(path):
        raise ValueError("ranker checkpoint differs from the completed run")


def requests(split, limit=0, unlock_final_test=False):
    if split == "test" and not unlock_final_test:
        raise PermissionError("Test locked")
    if limit < 0:
        raise ValueError("negative limit")
    if split == "va":
        q, y = arr("ranker/va_all_requests"), arr("ranker/va_all_targets")
    else:
        q, y = arr("requests"), arr("targets")
        q = q[q[:, 4] == SPLITS[split]]
    return q[: limit or None], y


def labels(q, y, n):
    ids = arr("rank")[flat(y, q)]
    ids[ids >= n] = -1
    return ids


def check_arrays(d, n, size, gen):
    slots, scores, valid = d["slots"], d["scores"], d["valid"]
    for key, dt in [("slots", "i4"), ("scores", "f4"), ("valid", "?")] + (
        [("path_logp", "f4"), ("leaf_size", "i4")] if gen else []
    ):
        if d[key].shape != (size, 100) or d[key].dtype != dt:
            raise ValueError(f"invalid {key} layout")
    for i in range(0, size, 8192):
        sl = slice(i, i + 8192)
        x, s, v = slots[sl], scores[sl], valid[sl]
        if (
            np.any((x < -1) | (x >= n))
            or not np.array_equal(x >= 0, v)
            or not np.isfinite(s[v]).all()
            or not np.isneginf(s[~v]).all()
            or np.any(s[:, 1:] > s[:, :-1])
        ):
            raise ValueError("bad slot, mask or score")
        z = np.sort(x, axis=1)
        if ((z[:, 1:] == z[:, :-1]) & (z[:, 1:] >= 0)).any():
            raise ValueError("duplicate slot")
        if gen and (not np.isfinite(d["path_logp"][sl][v]).all() or (d["leaf_size"][sl][v] < 1).any()):
            raise ValueError("invalid path metadata")


def save_cache(
    path,
    split,
    n,
    q,
    slots,
    scores,
    model_hash,
    *,
    trie_hash="",
    path_logp=None,
    leaf_size=None,
    group="",
    width=100,
    amp=None,
    batch=None,
    device=None,
    phase2=None,
):
    if phase2 is not None:
        if Path(path).exists() or "phase2" not in Path(path).resolve().parts:
            raise PermissionError("new phase2 cache required")
        if not np.array_equal(phase2_requests(split, len(q), phase2)[0], q):
            raise ValueError("unbound temporal cohort")
    if not len(q) or not (q[:, 4] == SPLITS[split]).all() or not model_hash:
        raise ValueError("bad split or checkpoint")
    d = {
        "uid": arr("uid")[q[:, 0]],
        "req_idx": q[:, 1],
        "slots": np.asarray(slots, "i4"),
        "scores": np.asarray(scores, "f4"),
        "valid": slots >= 0,
    }
    if phase2 is not None:
        d["ts"] = arr("ts")[q[:, 1]]
    if trie_hash:
        d.update(path_logp=np.asarray(path_logp, "f4"), leaf_size=np.asarray(leaf_size, "i4"))
    check_arrays(d, n, len(q), bool(trie_hash))
    meta = {
        "split": split,
        "n": n,
        "catalog_hash": digest(arr("catalog")[:n]),
        "model_hash": model_hash,
        "trie_hash": trie_hash,
        "group": group,
        "width": width,
        "request_hash": digest(q),
        "source_hashes": {k: digest(v) for k, v in d.items()},
    }
    if phase2 is not None:
        meta["phase2"] = phase2
        meta["cohort"] = cohort_binding(q, split)
        meta["version_hash"] = version_hash(meta)
    if amp is not None:
        import torch

        if amp not in ("off", "fp32", "bf16") or (batch is not None and batch < 1):
            raise ValueError("invalid inference metadata")
        meta["inference"] = {
            "amp": "fp32" if amp == "off" else amp,
            "batch": batch,
            "device": str(device) if device is not None else None,
            "torch": str(torch.__version__),
        }
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **d, meta=json.dumps(meta, sort_keys=True))
    tmp.replace(path)
    return meta


def load_cache(path, split, gen=False, unlock_final_test=False):
    if split == "test" and not unlock_final_test:
        raise PermissionError("Test locked")
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        if meta["split"] != split or bool(meta["trie_hash"]) != gen:
            raise ValueError("split or route mismatch")
        d = {k: f[k] for k in f.files if k != "meta"}
    if "phase2" in meta:
        if version_hash(meta) != meta.get("version_hash"):
            raise ValueError("phase2 cache version")
        q, y = phase2_requests(split, len(d["slots"]), meta["phase2"])
        if meta.get("cohort") != cohort_binding(q, split) or not np.array_equal(
            d.get("ts"), arr("ts")[q[:, 1]]
        ):
            raise ValueError("phase2 timestamp or cohort mismatch")
    else:
        q, y = requests(split, len(d["slots"]), unlock_final_test)
    n = meta["n"]
    if (
        n not in (200000, 500000)
        or meta["catalog_hash"] != digest(arr("catalog")[:n])
        or meta["request_hash"] != digest(q)
        or not np.array_equal(d["req_idx"], q[:, 1])
        or not np.array_equal(d["uid"], arr("uid")[q[:, 0]])
        or {k: digest(v) for k, v in d.items()} != meta["source_hashes"]
    ):
        raise ValueError("cache version mismatch")
    check_arrays(d, n, len(q), gen)
    return q, y, d, meta


def version_hash(meta):
    keys = ("catalog_hash", "trie_hash", "model_hash", "group", "width", "phase2")
    return hashlib.sha256(json.dumps({k: meta[k] for k in keys}, sort_keys=True).encode()).hexdigest()


def phase2_requests(split, limit, config):
    from .verifier import time_split

    if split not in ("va", "vb"):
        raise PermissionError("phase2 is validation only")
    q, y = requests(split)
    cuts = read("events")["cuts"]
    if config["cuts"] != cuts or config["pool"] not in ("C100", "C+", "Cfull"):
        raise ValueError("phase2 protocol mismatch")
    keep = time_split(q, arr("ts"), cuts, split, config["protocol"])
    return q[keep][: limit or None], y
