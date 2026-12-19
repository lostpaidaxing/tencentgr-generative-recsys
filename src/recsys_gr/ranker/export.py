"""Frozen retriever adapters used for both cache export and live benchmarking."""

import argparse

import numpy as np
import torch

from recsys_gr.data.common import arr
from recsys_gr.dense.model import exact_topk
from recsys_gr.dense.training import FeatureStore, history_batch, load_model
from recsys_gr.generative.export import Predictor, loader
from recsys_gr.generative.search import beam, rank_leaves, user_mean

from .cache import file_hash, requests, save_cache


class Dense:
    def __init__(self, path, device):
        self.model, cfg = load_model(path, device)
        self.n = cfg["n"]
        self.store = FeatureStore(self.n, device, cfg["variant"] == "B2")
        self.ptr = arr("ptr")
        self.cols = tuple(map(arr, ("hist_row", "act", "log_dt_bucket", "ts")))
        self.index = None

    def prep(self, q):
        return history_batch(self.ptr, self.cols, q[:, 0], q[:, 1], self.store.device)

    def encode(self, h):
        rid, act, dt, t = h
        return self.model(self.store.features(rid), act, dt, t)

    def prepare_index(self):
        self.index = self.store.index(self.model, dtype=torch.float32)

    def predict(self, h):
        seq = self.encode(h)
        x = seq[torch.arange(len(seq), device=seq.device), (h[1] > 0).sum(1) - 1]
        with torch.autocast(x.device.type, enabled=False):
            scores, slots = exact_topk(x, self.index)
        return slots, scores, seq


class Gen:
    # Match M3's parameter creation and grad flags. Legacy attention can choose
    # a different FP32 kernel if parameters are created as inference tensors.
    @torch.inference_mode(False)
    def __init__(self, path, device, width=100):
        self.model, self.data = loader(path, device)
        self.n, self.group = self.data.n, self.data.group
        predictor = Predictor(self.data)
        self.trie, self.content = predictor.trie, predictor.catalog
        self.width = width

    def prep(self, q):
        return self.data.history(q[:, 0], q[:, 1])

    @torch.inference_mode()
    def decode(self, h):
        a = h["valid"].sum(1) - 1
        mem = self.model.encode(**h)
        paths, scores = beam(self.model, mem, a, self.trie, self.width)[-1]
        return paths, scores, user_mean(h, a)

    @torch.inference_mode()
    def rank(self, trace, diagnostics=False):
        paths, lp, user = trace
        values = rank_leaves(self.trie, paths, lp, user, self.content, details=diagnostics)
        k = 100 - values[0].size(1)
        return tuple(
            torch.nn.functional.pad(x, (0, k), value=v) if k else x
            for x, v in zip(values, (-1, -torch.inf, -torch.inf, 0))
        )


@torch.inference_mode()
def export(
    route,
    checkpoint,
    split,
    out,
    device="cpu",
    batch=64,
    limit=0,
    width=100,
    unlock_final_test=False,
    amp=None,
):
    if (
        batch < 1
        or width < 1
        or route not in ("dense", "gen")
        or amp not in (None, "bf16", "fp32", "off")
    ):
        raise ValueError("invalid replay settings")
    q, _ = requests(split, limit, unlock_final_test)
    gen = route == "gen"
    sha = file_hash(checkpoint)
    engine = Gen(checkpoint, device, width) if gen else Dense(checkpoint, device)
    if not gen:
        engine.prepare_index()
    arrays = [np.empty((len(q), 100), dt) for dt in (("i4", "f4", "f4", "i4") if gen else ("i4", "f4"))]
    kind = torch.device(device).type
    bf16 = kind == "cuda" if amp is None else amp == "bf16"
    if bf16:
        torch.backends.mha.set_fastpath_enabled(False)
    for i in range(0, len(q), batch):
        h = engine.prep(q[i : i + batch])
        with torch.autocast(kind, dtype=torch.bfloat16, enabled=bf16):
            values = engine.rank(engine.decode(h), True) if gen else engine.predict(h)[:2]
        for dst, v in zip(arrays, values, strict=True):
            dst[i : i + len(v)] = v.cpu().numpy()
        if i % (batch * 100) == 0:
            print(route, split, i, len(q), flush=True)
    if sha != file_hash(checkpoint):
        raise ValueError("checkpoint changed during export")
    extra = (
        {
            "trie_hash": engine.data.trie_hash,
            "path_logp": arrays[2],
            "leaf_size": arrays[3],
            "group": engine.group,
            "width": width,
        }
        if gen
        else {}
    )
    return save_cache(
        out,
        split,
        engine.n,
        q,
        *arrays[:2],
        sha,
        amp="bf16" if bf16 else "fp32",
        batch=batch,
        device=device,
        **extra,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("route", choices=["dense", "gen"])
    p.add_argument("checkpoint")
    p.add_argument("split", choices=["va", "va_last", "vb", "test"])
    p.add_argument("out")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--width", type=int, default=100)
    p.add_argument("--amp", choices=["bf16", "fp32"])
    p.add_argument("--unlock-final-test", action="store_true")
    export(**vars(p.parse_args()))
