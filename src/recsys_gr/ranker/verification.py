"""Frozen W100 replay, verifier fitting and separately versioned fusion inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from recsys_gr.data.common import arr, read
from recsys_gr.eval.metrics import pool_oracle, retrieval
from recsys_gr.eval.summarize_suite import verifier_contrasts
from recsys_gr.generative.probe import development_rows
from recsys_gr.generative.search import (
    _cached_pool,
    _rank_pool,
    beam,
    expand_scored,
    recent_states,
    trace_stats,
    user_mean,
)

from .cache import digest, file_hash, labels, load_cache, phase2_requests, save_cache
from .export import Gen
from .verifier import FrozenVerifier, MatchedDIN, from_pool, set_mass_loss, time_split


def ordered(slots, scores, limit, *fields):
    """Score descending, then ascending slot. Pad only after ordering."""
    ix = slots.argsort(dim=1, stable=True)
    rank = scores.gather(1, ix).argsort(dim=1, descending=True, stable=True)
    ix = ix.gather(1, rank[:, :limit])
    return tuple(
        torch.nn.functional.pad(x.gather(1, ix), (0, limit - ix.size(1)), value=v)
        for x, v in zip((slots, scores, *fields), (-1, -torch.inf, -torch.inf, 0))
    )


class Source:
    """Construct only frozen training-snapshot features. Labels never enter this class."""

    @torch.no_grad()
    def __init__(self, checkpoint, device="cpu", bf16=False):
        self.device = torch.device(device)
        self.bf16 = bf16
        self.sha = file_hash(checkpoint)
        self.gen = g = Gen(checkpoint, self.device, 100)
        self.n = n = g.n
        if g.group != "g0" or len(g.trie.offsets) > 8:
            raise ValueError("expected balanced G0 leaves")
        self.codes = torch.tensor(g.data.sid.astype("i4"), device=self.device)
        self.behavior = torch.tensor(arr(f"c_{n}"), device=self.device, dtype=torch.float32)
        self.behavior.mul_(torch.tensor(arr(f"g_{n}"), device=self.device)[:, None])
        if self.sha != file_hash(checkpoint):
            raise ValueError("generator changed")

    @torch.no_grad()
    def decode(self, h, skip_beam=False):
        g = self.gen
        anchor = h["valid"].sum(1) - 1
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            states = g.model.encode_states(**h)
            trace = (
                None
                if skip_beam
                else beam(g.model, g.model.memory(states, h["valid"]), anchor, g.trie, 100)
            )
        return recent_states(states, h["valid"], anchor), user_mean(h, anchor), trace

    @torch.no_grad()
    def expand(self, decoded, pool="Cfull", cached=None, limit=None):
        states, user, trace = decoded
        g = self.gen
        if pool not in ("C100", "C+", "Cfull") or (pool == "Cfull" and cached is not None):
            raise ValueError("pool mismatch")
        if cached is None:
            expanded = expand_scored(g.trie, *trace[-1], user, g.content)
            items = _rank_pool(expanded, 100 if pool != "Cfull" else None)
            if pool == "C+":
                cached = {**items, "scores": items["joint"]}
        if cached is not None:
            items = _cached_pool(g.trie, cached, user, g.content, pool)
        return (
            states["query"],
            states["history"],
            states["history_mask"],
            user,
            *(
                items[k][:, :limit]
                for k in ("slots", "joint", "path_logp", "leaf_size", "cosine", "leaf_id")
            ),
        )

    @torch.no_grad()
    def features(self, packed):
        query, h, mask, _, slots, joint, path, size, cosine, leaf_id = packed
        pool = {
            "query": query,
            "history": h,
            "history_mask": mask,
            "slots": slots,
            "joint": joint,
            "path_logp": path,
            "leaf_size": size,
            "cosine": cosine,
            "leaf_id": leaf_id,
            "valid": slots >= 0,
        }
        return from_pool(pool, self.gen.model, self.codes, self.gen.content, self.behavior, check=False)

    def score(self, model, batch, mode="full"):
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            return model(batch, chunk=64, mode=mode, check=False)


def positive_mask(slots, gold):
    return (slots >= 0) & (slots[:, :, None] == gold[:, None, :]).any(2)


def update(model, opt, source, parts):
    """Exactly one effective batch. Weight by supervised rows, not microbatch count."""
    opt.zero_grad(set_to_none=True)
    n = 0
    total = 0.0
    for packed, gold in parts:
        b = source.features(packed)
        pos = positive_mask(b.slots, gold)
        rows = (pos.any(1) & (b.valid & ~pos).any(1)).sum().item()
        if rows:
            loss = set_mass_loss(source.score(model, b), pos, b.valid, "sum")
            loss.backward()
            total = total + loss.detach()
            n += rows
    if n:
        for p in model.parameters():
            if p.grad is not None:
                p.grad.div_(n)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return float(total) / max(1, n), n


class Cohort:
    """Materialize frozen states once on CPU. Keep only supervised rows for fitting."""

    def __init__(self, source, split, config, limit=0, batch=64, baseline=None):
        q, y = phase2_requests(split, limit, config)
        if not len(q):
            raise ValueError("empty temporal cohort")
        self.q, self.split, self.config = q, split, config
        self.y = labels(q, y, source.n)
        self.uid = arr("uid")[q[:, 0]]
        self.dev = np.isin(q[:, 0], development_rows(0)[0][:, 0])
        self.gold = np.full((len(q), q[:, 3].max()), -1, "i4")
        rows = np.repeat(np.arange(len(q)), q[:, 3])
        self.gold[rows, np.arange(len(rows)) - np.repeat(q[:, 3].cumsum() - q[:, 3], q[:, 3])] = self.y
        self.oracle = {"requests": len(q), "hits": 0, "empty": 0, "no_positive": 0, "unsupervised": 0}
        self.storage = None
        self.active = []
        self.candidate_hash = hashlib.sha256()
        self.lengths = np.empty(len(q), dtype="i4")
        self.trace = {}
        cache = None
        if baseline is not None and config["pool"] != "Cfull":
            full, _, cache, m = load_cache(Path(baseline) / f"gen_{split}.npz", split, True)
            indices = np.searchsorted(full[:, 1], q[:, 1])
            if (
                (indices >= len(full)).any()
                or not np.array_equal(full[indices], q)
                or m["model_hash"] != source.sha
                or m["trie_hash"] != source.gen.data.trie_hash
                or m["width"] != 100
                or m.get("inference", {}).get("amp") != config["amp"]
            ):
                raise ValueError("incompatible C100 cache")
        for i in range(0, len(q), batch):
            ix = slice(i, i + batch)
            decoded = source.decode(source.gen.prep(q[ix]), cache is not None)
            saved = (
                None
                if cache is None
                else {
                    key: torch.as_tensor(cache[key][indices[ix]], device=source.device)
                    for key in ("slots", "scores", "path_logp", "leaf_size")
                }
            )
            packed = source.expand(decoded, config["pool"], saved, config["limit_n"])
            if decoded[-1] is not None:
                flags = trace_stats(
                    decoded[-1],
                    {"slots": packed[4], "valid": packed[4] >= 0},
                    torch.as_tensor(self.gold[ix], device=source.device),
                    source.codes,
                )
                for key, flag in flags.items():
                    self.trace[key] = self.trace.get(key, 0) + flag.sum()
            slots = packed[4].cpu().numpy()
            self.candidate_hash.update(np.ascontiguousarray(slots, dtype="i4"))
            self.lengths[ix] = (slots >= 0).sum(1)
            report = pool_oracle(slots, self.gold[ix])
            self.oracle["hits"] += int(report["hits"].sum())
            for k in ("empty", "no_positive", "unsupervised"):
                self.oracle[k] += report[k]
            pos = ((slots[:, :, None] == self.gold[ix, None, :]) & (slots[:, :, None] >= 0)).any(2)
            self.active.append(report["hits"] & ((slots >= 0) & ~pos).any(1))
            if self.storage is None:
                self.storage = [
                    torch.empty(
                        (len(q), *x.shape[1:]),
                        dtype=torch.int32 if x.dtype == torch.int64 else x.dtype,
                        device="cpu",
                    )
                    for x in packed
                ]
            for array, x in zip(self.storage, packed, strict=True):
                array[ix].copy_(x)
        self.active = np.concatenate(self.active)
        self.oracle["rate"] = self.oracle["hits"] / len(q)
        self.trace = {k: int(v) for k, v in self.trace.items()}

    def get(self, idx, device):
        width = max(1, int(self.lengths[idx].max()))
        return tuple(
            (x[idx] if i < 4 else x[idx, :width]).to(device) for i, x in enumerate(self.storage)
        ), torch.as_tensor(self.gold[idx], device=device)

    def batches(self, rows, batch, device):
        for i in range(0, len(rows), batch):
            yield self.get(rows[i : i + batch], device)

    def check(self, split):
        time_split(
            self.q, arr("ts"), self.config["cuts"], split, self.config["protocol"], assert_selected=True
        )


@torch.no_grad()
def predict(source, data, model, rows, batch=64, mode="full"):
    data.check(data.split)
    result = []
    for packed, _ in data.batches(rows, batch, source.device):
        b = source.features(packed)
        s = b.joint if model is None else source.score(model, b, mode)
        result.append([x.cpu().numpy() for x in ordered(b.slots, s, 100, b.path, b.leaf_size)])
    return tuple(np.concatenate(x) for x in zip(*result, strict=True))


def fit(source, va, vb, variant, seed=42, epochs=5, micro=8):
    if not (1 <= epochs <= 5 and 1 <= micro <= 64 and va.config == vb.config):
        raise ValueError("protocol or budget")
    va.check("va")
    vb.check("vb")
    dev = np.flatnonzero(vb.dev)
    ix = np.flatnonzero(va.active)
    if not len(dev) or not len(ix):
        raise ValueError("no development rows or positive V-A lists")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = (MatchedDIN() if variant == "DIN" else FrozenVerifier(variant)).to(source.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    best = -1
    history = []
    for _ in range(epochs):
        rng.shuffle(ix)
        model.train()
        used = 0
        for i in range(0, len(ix), 64):
            _, n = update(model, optimizer, source, va.batches(ix[i : i + 64], micro, source.device))
            used += n
        if not used:
            raise ValueError("no mixed V-A lists")
        slots = predict(source, vb, model.eval(), dev, micro)[0]
        hit = pool_oracle(slots[:, :50], vb.gold[dev])["oracle"]
        history.append(hit)
        if hit > best:
            best = hit
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(weights)
    return model.eval(), history


def export_fusion(root, baseline, source, data, pred, config, batch):
    """Reindex frozen dense candidates to identical selected anchors before M4."""
    split = data.split
    q, _, dense, meta = load_cache(Path(baseline) / f"dense_{split}.npz", split)
    i = np.searchsorted(q[:, 1], data.q[:, 1])
    if (
        meta["n"] != source.n
        or not np.array_equal(q[i], data.q)
        or meta.get("inference", {}).get("amp") != config["amp"]
    ):
        raise ValueError("incompatible dense cache")
    save_cache(
        root / f"dense_{split}.npz",
        split,
        source.n,
        data.q,
        dense["slots"][i],
        dense["scores"][i],
        meta["model_hash"],
        phase2=config,
        **{k: meta["inference"].get(k) for k in ("amp", "batch", "device")},
    )
    slots, scores, path, size = pred
    return save_cache(
        root / f"gen_{split}.npz",
        split,
        source.n,
        data.q,
        slots,
        scores,
        source.sha,
        phase2=config,
        group=source.gen.group,
        trie_hash=source.gen.data.trie_hash,
        path_logp=path,
        leaf_size=size,
        amp=config["amp"],
        batch=batch,
        device=source.device,
    )


def run(args):
    root = Path(args.output).resolve()
    if "phase2" not in root.parts or root.exists() or args.limit < 0 or args.batch < 1:
        raise ValueError("new phase2 output directory and positive batch required")
    if args.pool == "C100" and args.limit_n == 200:
        raise ValueError("cannot enlarge C100")
    config = {
        "cuts": read("events")["cuts"],
        "protocol": args.protocol,
        "pool": args.pool,
        "limit_n": args.limit_n,
        "amp": args.amp,
        "seed": args.seed,
    }
    source = Source(args.checkpoint, args.device, args.amp == "bf16")
    root.mkdir(parents=True, exist_ok=False)
    va, vb = (
        Cohort(source, split, config, args.limit, args.batch, args.baseline) for split in ("va", "vb")
    )
    provenance = {
        **config,
        "model": source.sha,
        "sid": digest(source.gen.data.sid),
        "catalog": digest(source.gen.data.catalog[: source.n]),
        "trie": source.gen.data.trie_hash,
        "development": "SplitMix64 first half of V-B",
        "vb_seen": True,
    }
    for data in (va, vb):
        provenance[data.split] = {
            "oracle": data.oracle,
            "survival_counts": data.trace or None,
            "request_hash": digest(data.q),
            "candidates": data.candidate_hash.hexdigest(),
        }
    pop = arr("counts")[2, arr("catalog")[: source.n]]
    results = {}

    def evaluate(name, pred):
        rates, hits = retrieval(pred[0], vb.y, vb.q[:, 3], pop)
        for key, mask in (("dev", vb.dev), ("other", ~vb.dev)):
            rates[key] = float(hits[mask].mean()) if mask.any() else None
        rows = np.repeat(np.arange(len(vb.q)), vb.q[:, 3])
        hit_target = ((pred[0][rows, :50] == vb.y[:, None]) & (vb.y[:, None] >= 0)).any(1)
        freq = pop[vb.y.clip(min=0)]
        buckets = {}
        for label, mask in (("head", freq >= 51), ("mid", (freq >= 4) & (freq <= 50))):
            mask = mask & (vb.y >= 0)
            buckets[label] = np.bincount(rows, mask & hit_target, minlength=len(vb.q))
            buckets[label + "_den"] = np.bincount(rows, mask, minlength=len(vb.q))
        np.savez_compressed(
            root / f"{name}.npz", uid=vb.uid, end=vb.q[:, 1], value=hits, seed=args.seed, **buckets
        )
        results[name] = rates

    all_rows = np.arange(len(vb.q))
    evaluate("joint", predict(source, vb, None, all_rows, args.batch))
    for variant in args.models:
        model, hist = fit(source, va, vb, variant, args.seed, args.epochs, args.micro)
        ckpt = root / f"{variant}.pt"
        torch.save(
            {"model": model.state_dict(), "variant": variant, "history": hist, "source": provenance},
            ckpt,
        )
        pred = predict(source, vb, model, all_rows, args.micro)
        evaluate(variant, pred)
        results[variant]["dev_history"] = hist
        if variant == "Vb":
            if args.baseline is not None:
                binding = {
                    **config,
                    "variant": variant,
                    "verifier_hash": file_hash(ckpt),
                    "sid_hash": provenance["sid"],
                    "generator_hash": source.sha,
                }
                export_fusion(root, args.baseline, source, vb, pred, binding, args.micro)
                train_pred = predict(source, va, model, np.arange(len(va.q)), args.micro)
                export_fusion(root, args.baseline, source, va, train_pred, binding, args.micro)
            if args.pool != "C100" and args.limit_n is None:
                for mode in ("within", "cross"):
                    evaluate(mode, predict(source, vb, model, all_rows, args.micro, mode))
    report = {"source": provenance, "metrics": results}
    (root / "verification.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )
    if {"Vb", "V0"} <= results.keys():
        (root / "paired.json").write_text(
            json.dumps(verifier_contrasts([root]), indent=2, allow_nan=False), encoding="utf8"
        )
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--protocol", choices=["temporal", "concurrent"], default="temporal")
    p.add_argument("--pool", choices=["C100", "C+", "Cfull"], default="Cfull")
    p.add_argument("--limit-n", type=int, choices=[100, 200])
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu")
    p.add_argument("--amp", choices=["bf16", "fp32"], default="fp32")
    variants = ["NBV-proto", "V0", "Vb", "DIN"]
    p.add_argument("--models", nargs="*", choices=variants, default=variants)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
