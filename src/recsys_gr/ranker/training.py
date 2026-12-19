"""Train on natural V-A lists. Select RRF and evaluate on aligned V-B requests."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from recsys_gr.data.common import arr, read
from recsys_gr.dense.training import history_batch

from .cache import file_hash, inference_amp, labels, load_cache, require_ranker, verify_amp
from .export import Dense
from .model import Ranker, listwise, merge, rrf, statistics, top


class Features:
    def __init__(self, dense, group, trie_hash):
        self.dense = dense
        self.device = dense.store.device
        n = dense.n
        meta = read("tokenizer_sid_report")[str(n)]["groups"][group]
        if meta["trie_hash"] != trie_hash:
            raise ValueError("ranker trie mismatch")
        sid = arr(f"sid/sid_{n // 1000}k_{group}").astype("i4")
        code = sid @ np.array([65536, 256, 1], "i4")
        _, inv, size = np.unique(code, return_counts=True, return_inverse=True)
        ids = arr("catalog")[:n]
        counts = arr("counts")
        prior = np.stack(
            [np.log1p(size[inv]), arr(f"g_{n}"), np.log1p(counts[2, ids]), np.log1p(counts[1, ids])], -1
        )
        self.prior = torch.tensor(prior, device=self.device, dtype=torch.float32)
        self.uid, self.scalar, self.multi = map(arr, ("uid", "user_cat", "user_multi"))

    def stats(self, h, pool, scores):
        rid, a, _, ts = h
        s = self.dense.store.get("rank", rid)
        return statistics(pool, scores, self.prior, (s, a, ts))

    def forward(self, model, rows, h, pool, stats, hidden=None):
        valid = pool[0] >= 0
        if model.mode != "din":
            return model(stats, valid)
        if hidden is None:
            with torch.no_grad():
                hidden = self.dense.encode(h)
        rid = self.dense.store.get("catalog", pool[0].clamp_min(0)).long()
        content = self.dense.store.get(f"content_{self.dense.n}", rid)
        cat = self.dense.store.get("item_cat", rid)
        profile = None
        if model.user:
            uid = self.uid[rows[:, 0]]
            profile = tuple(
                torch.as_tensor(x[uid], device=self.device) for x in (self.scalar, self.multi)
            )
        return model(stats, valid, hidden, h[1] > 0, content, cat, profile)


class Replay:
    def __init__(self, root, split, unlock=False):
        root = Path(root)
        self.split = split
        self.q, y, self.a, ma = load_cache(root / f"dense_{split}.npz", split, False, unlock)
        q, _, self.b, mb = load_cache(root / f"gen_{split}.npz", split, True, unlock)
        if not np.array_equal(q, self.q) or ma["n"] != mb["n"]:
            raise ValueError("misaligned routes")
        self.n = ma["n"]
        self.binding = {
            "catalog_hash": ma["catalog_hash"],
            "dense_hash": ma["model_hash"],
            "gen_hash": mb["model_hash"],
            "trie_hash": mb["trie_hash"],
            "group": mb["group"],
            "width": mb["width"],
            "n": self.n,
        }
        if "phase2" in ma or "phase2" in mb:
            if ma.get("phase2") != mb.get("phase2"):
                raise ValueError("phase2 route protocol mismatch")
            self.binding.update(phase2=mb["phase2"], verified_hash=mb["version_hash"])
        amp = inference_amp(ma, mb)
        if amp is not None:
            self.binding["amp"] = amp
        self.y = labels(q, y, self.n)
        self.lengths = q[:, 3]
        self.gold = np.full((len(q), self.lengths.max()), -2, np.int32)
        for i in range(self.gold.shape[1]):
            select = self.lengths > i
            self.gold[select, i] = self.y[(self.lengths.cumsum() - self.lengths)[select] + i]
        self.gold[self.gold < 0] = -2
        self.union = np.zeros(len(q), bool)
        for start in range(0, len(q), 4096):
            sl = slice(start, start + 4096)
            for d in (self.a, self.b):
                self.union[sl] |= (d["slots"][sl, :, None] == self.gold[sl, None, :]).any((1, 2))

    def pool(self, idx, device):
        return merge(*(torch.as_tensor(x["slots"][idx], device=device) for x in (self.a, self.b)))

    def inputs(self, idx, features):
        device = features.device
        q = self.q[idx]
        dense = features.dense
        h = history_batch(dense.ptr, dense.cols, q[:, 0], q[:, 1], device)
        pool = self.pool(idx, device)
        scores = tuple(torch.as_tensor(x["scores"][idx], device=device) for x in (self.a, self.b))
        return q, h, pool, features.stats(h, pool, scores)

    def batches(self, size):
        for i in range(0, len(self.q), size):
            yield slice(i, i + size)

    def grid(self, device):
        if self.split != "vb":
            raise ValueError("RRF selection restricted to V-B")
        weights = [0.5, 0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0]
        hits = torch.zeros(len(weights), dtype=torch.long, device=device)
        for sl in self.batches(2048):
            pool = self.pool(sl, device)
            gold = torch.as_tensor(self.gold[sl], device=device)
            for j, w in enumerate(weights):
                hits[j] += (rrf(pool, w)[:, :, None] == gold[:, None, :]).any(2).any(1).sum()
        return weights[int(hits.argmax())], dict(zip(weights, hits.tolist(), strict=True))


def fit(data, features, model, batch, epochs, seed, bf16, fitted_norm=None):
    if data.split not in ("va", "va_last") or epochs < 1:
        raise ValueError("V-A training only")
    ix = np.flatnonzero(data.union)
    if not len(ix):
        raise ValueError("no natural positives; expand V-A or use RRF")

    def stream():
        for sl in data.batches(batch):
            _, _, pool, stats = data.inputs(sl, features)
            yield stats, pool[0] >= 0

    if fitted_norm is None:
        model.norm.fit(stream(), data.split)
    else:
        model.norm.load_state_dict(fitted_norm)
    model.train()
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(epochs):
        rng.shuffle(ix)
        for start in range(0, len(ix), batch):
            idx = ix[start : start + batch]
            q, h, pool, stats = data.inputs(idx, features)
            gold = torch.as_tensor(data.gold[idx], device=features.device)
            positive = (pool[0][:, :, None] == gold[:, None, :]).any(2)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(features.device.type, dtype=torch.bfloat16, enabled=bf16):
                logits = features.forward(model, q, h, pool, stats)
            loss = listwise(logits, positive, pool[0] >= 0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    return model.eval()


@torch.no_grad()
def evaluate(data, features, models, w, batch, bf16):
    pred = {"Dense": data.a["slots"][:, :50], "Gen": data.b["slots"][:, :50]}
    pred.update({key: np.empty((len(data.q), 50), "i4") for key in ("RRF", *models)})
    for sl in data.batches(batch):
        q, h, pool, stats = data.inputs(sl, features)
        pred["RRF"][sl] = rrf(pool, w).cpu().numpy()
        with torch.autocast(features.device.type, dtype=torch.bfloat16, enabled=bf16):
            for name, model in models.items():
                score = features.forward(model, q, h, pool, stats)
                pred[name][sl] = top(pool[0], score).cpu().numpy()
    return pred


def write_status(root, state, **metadata):
    dest = root / "ranker_status.json"
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps({"state": state, **metadata}, indent=2), encoding="utf8")
    tmp.replace(dest)


def restore(path, binding, device):
    require_ranker(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["binding"] != binding:
        raise ValueError("ranker version mismatch")
    model = Ranker(**ckpt["config"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt["weight"]


def main():
    from recsys_gr.eval.case_cards import cards
    from recsys_gr.eval.summarize_suite import summarize

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--dense", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", choices=["bf16", "fp32"])
    p.add_argument("--va-last", action="store_true")
    p.add_argument("--user", action="store_true")
    p.add_argument("--no-gate", action="store_true")
    p.add_argument("--no-uncertainty", action="store_true")
    p.add_argument("--unlock-final-test", action="store_true")
    args = p.parse_args()
    root = args.root
    if not args.unlock_final_test:
        if (root / "release.json").exists():
            raise PermissionError("sealed ranker: train in a separate run directory")
    else:
        require_ranker(root / "din.pt")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    bf16 = args.amp == "bf16" or (args.amp is None and device.type == "cuda")
    split = "test" if args.unlock_final_test else "vb"
    data = Replay(root, split, args.unlock_final_test)
    bind = data.binding
    verify_amp(bind, bf16)
    if file_hash(args.dense) != bind["dense_hash"]:
        raise ValueError("wrong M1")
    dense = Dense(args.dense, device)
    feat = Features(dense, bind["group"], bind["trie_hash"])
    models = {}
    modes = ["linear", "mlp", "din"]
    if split == "vb":
        va = Replay(root, "va_last" if args.va_last else "va")
        if va.binding != bind:
            raise ValueError("V-A and V-B must share frozen models")
        write_status(root, "training")
        w, grid = data.grid(device)
        print("RRF", w, grid, "V-A lists with positives", int(va.union.sum()), len(va.q), flush=True)
        status = {
            "split": va.split,
            "va_lists": len(va.q),
            "va_positive": int(va.union.sum()),
            "weight": w,
            "grid": grid,
            "binding": bind,
        }
        if not va.union.any():
            modes = []
            print(
                "No natural V-A positives: skipping linear, MLP and DIN training. RRF only. "
                "Previous checkpoints cannot be served.",
                flush=True,
            )
            write_status(root, "rrf_only", **status)
        fitted_norm = None
        for name in modes:
            config = {
                "dim": dense.index.size(1) if dense.index is not None else dense.model.proj.out_features,
                "mode": name,
                "user": args.user,
                "gate": not args.no_gate,
                "uncertainty": not args.no_uncertainty,
            }
            ranker = Ranker(**config).to(device)
            models[name] = fit(va, feat, ranker, args.batch, args.epochs, args.seed, bf16, fitted_norm)
            fitted_norm = ranker.norm.state_dict()
            torch.save(
                {
                    "config": config,
                    "model": ranker.state_dict(),
                    "binding": bind,
                    "weight": w,
                    "va_lists": len(va.q),
                    "va_positive": int(va.union.sum()),
                    "grid": grid,
                },
                root / f"{name}.pt",
            )
    else:
        for name in modes:
            models[name], w = restore(root / f"{name}.pt", bind, device)
    pred = evaluate(data, feat, models, w, args.batch, bf16)
    summarize(data, pred, root / split)
    cards(data, pred, root / split)
    if split == "vb" and models:
        weights = {f"{name}.pt": file_hash(root / f"{name}.pt") for name in models}
        write_status(root, "ready", weights=weights, **status)


if __name__ == "__main__":
    main()
