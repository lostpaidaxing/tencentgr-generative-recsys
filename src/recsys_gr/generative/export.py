"""Top-100 M3 cache. The shared ranker loader owns split selection and provenance."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..ranker.cache import file_hash, requests, save_cache
from ..tokenizer.build import ROOT, tag
from .batches import Dataset
from .legacy import make_model
from .search import Trie, beam, rank_leaves, user_mean


def loader(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    info = state["meta"]
    if info.get("behavior", False) and "behavior_proj.weight" not in state["model"]:
        raise ValueError("missing behavior projection")
    n, g = info["n"], info["group"]
    data = Dataset(n, g, device, behavior=info.get("behavior", False))
    if data.trie_hash != info["trie_hash"]:
        raise ValueError("checkpoint/trie mismatch")
    model = make_model(info.get("legacy", False))
    model.load_state_dict(state["model"])
    return model.to(device).eval(), data


class Predictor:
    def __init__(self, data):
        self.data = data
        self.trie = Trie.from_disk(ROOT, tag(data.n, data.group), data.trie_hash).to(data.device)
        self.catalog = data.tensor(data.content[data.catalog[: data.n]])

    @torch.inference_mode()
    def batches(self, model, q, batch, width, amp="off"):
        if model.training or batch < 1 or width < 1:
            raise ValueError("eval mode and positive sizes required")
        device = torch.device(self.data.device)
        for i in range(0, len(q), batch):
            chunk = q[i : i + batch]
            history = self.data.history(chunk[:, 0], chunk[:, 1])
            anchor = history["valid"].sum(1) - 1
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp == "bf16"):
                trace = beam(model, model.encode(**history), anchor, self.trie, width)
            result = rank_leaves(
                self.trie, *trace[-1], user_mean(history, anchor), self.catalog, details=True
            )
            yield i, result

    def predict(self, model, q, batch, width, amp="off"):
        arrays = [
            np.full((len(q), 100), v, dtype=t)
            for v, t in [(-1, "i4"), (-np.inf, "f4"), (-np.inf, "f4"), (0, "i4")]
        ]
        for i, result in self.batches(model, q, batch, width, amp):
            for out, x in zip(arrays, result):
                out[i : i + len(x), : x.shape[1]] = x.cpu().numpy()
        return arrays


def export(
    checkpoint,
    split,
    output,
    device="cpu",
    batch=32,
    width=100,
    limit=0,
    amp="off",
    unlock_final_test=False,
):
    split = {"va_all": "va", "va_all_requests": "va"}.get(split, split)
    q, _ = requests(split, limit, unlock_final_test)
    if Path(output).suffix != ".npz":
        raise ValueError("expected .npz cache")
    if amp == "bf16":
        torch.backends.mha.set_fastpath_enabled(False)
    sha = file_hash(checkpoint)
    model, data = loader(checkpoint, device)
    slots, scores, logp, size = Predictor(data).predict(model, q, batch, width, amp)
    if file_hash(checkpoint) != sha:
        raise ValueError("checkpoint changed during export")
    return save_cache(
        output,
        split,
        data.n,
        q,
        slots,
        scores,
        sha,
        trie_hash=data.trie_hash,
        path_logp=logp,
        leaf_size=size,
        group=data.group,
        width=width,
        amp=amp,
        batch=batch,
        device=device,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument(
        "--split", choices=["va", "va_all", "va_all_requests", "va_last", "vb", "test"], required=True
    )
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", default=32, type=int)
    p.add_argument("--width", default=100, type=int)
    p.add_argument("--limit", default=0, type=int)
    p.add_argument("--amp", choices=["off", "bf16"], default="off")
    p.add_argument("--unlock-final-test", action="store_true")
    torch.set_num_threads(4)
    print(export(**vars(p.parse_args())))
