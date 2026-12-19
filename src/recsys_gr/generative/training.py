"""Step-limited M3 training. A separate reference is required for continuation."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..tokenizer.build import digest
from .batches import Dataset
from .export import Predictor
from .legacy import make_model
from .objective import group_ce, mixed_loss, reference


class StratifiedPairs:
    """Two independent shuffled streams. Membership depends only on shared code 1."""

    def __init__(self, rows, first, seed):
        self.rows = rows
        self.rng = np.random.default_rng(seed)
        fine = first[:, 0] == first[:, 1]
        self.p = float(fine.mean())
        if not 0 < self.p < 1 or len(rows) != len(fine):
            raise ValueError("both strata required")
        self.pools = [np.flatnonzero(~fine), np.flatnonzero(fine)]
        self.cursors = [len(x) for x in self.pools]

    def take(self, i, count):
        indices = []
        pool = self.pools[i]
        while count:
            if self.cursors[i] == len(pool):
                self.rng.shuffle(pool)
                self.cursors[i] = 0
            lo = self.cursors[i]
            size = min(count, len(pool) - lo)
            indices.append(pool[lo : lo + size].copy())
            count -= size
            self.cursors[i] += size
        return np.concatenate(indices)

    def sample(self, size):
        if size < 4:
            raise ValueError("need at least four pairs")
        fine = size // 4
        return self.rows[np.r_[self.take(0, size - fine), self.take(1, fine)]]


def strata(data, variant, prior, seed, hard=False):
    rows = data.common_training_pairs(variant, prior)
    if hard:
        from .hard import mine

        selected, choices = mine(data, rows)
        print(
            "hard alternatives",
            int((choices > 1).sum()),
            "changed",
            int((rows[:, 3] != selected[:, 3]).sum()),
            flush=True,
        )
        rows = selected
    slots = data.rank[data.rid[rows[:, 2:4]]]
    if np.any((slots < 0) | (slots >= data.n)):
        raise ValueError("invalid pair slots")
    return StratifiedPairs(rows, data.sid[slots, 0], seed)


def grouped(data):
    q = data.q
    idx = np.flatnonzero(q[:, 4] == 0)
    # Unreachable groups are excluded only from the training objective.
    slots = data.rank[data.y]
    ok = np.logical_or.reduceat((slots >= 0) & (slots < data.n), q[:, 2])
    idx = idx[ok[idx]]
    users, counts = np.unique(q[idx, 0], return_counts=True)
    return idx, users, np.r_[0, counts.cumsum()]


class Stream:
    """Deterministic epoch permutation. Only the next batch offset is persisted."""

    def __init__(self, data, batch, seed):
        self.data, self.batch, self.seed = data, batch, seed
        self.idx, self.users, self.ptr = grouped(data)
        self.total = (len(self.users) + batch - 1) // batch
        self.epoch = -1
        self.cursor = 0

    def next_rows(self):
        epoch, offset = divmod(self.cursor, self.total)
        if epoch != self.epoch:
            self.order = np.random.default_rng(self.seed + epoch).permutation(len(self.users))
            self.epoch = epoch
        subset = self.order[offset * self.batch : (offset + 1) * self.batch]
        self.cursor += 1
        return np.concatenate([self.idx[self.ptr[j] : self.ptr[j + 1]] for j in subset]), len(subset)


def rng_state(device=None):
    cuda = torch.cuda.is_available() if device is None else device.type == "cuda"
    index = device.index if device is not None else None
    if cuda and index is None:
        index = torch.cuda.current_device()
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state()[1].tolist(),
        "np_rest": np.random.get_state()[2:],
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if cuda else [],
        "cuda_index": index if cuda else None,
    }


def set_rng(state, device=None):
    random.setstate(state["python"])
    np.random.set_state(("MT19937", np.asarray(state["numpy"], dtype=np.uint32), *state["np_rest"]))
    torch.set_rng_state(state["cpu"])
    if (device is None or device.type == "cuda") and state.get("cuda"):
        torch.cuda.set_rng_state_all(state["cuda"])


def check_resume(state, args, device):
    """Check a same-phase restart before loading mutable training state."""
    saved = state["config"]
    for key in (
        "mode",
        "batch",
        "amp",
        "accum",
        "pair_batch",
        "variant",
        "prior",
        "fine_boost",
        "warmup",
        "lr",
        "weight",
        "beta",
        "margin",
        "eval_limit",
        "eval_every",
        "eval_batch",
        "patience",
    ):
        if getattr(args, key) != saved.get(key):
            raise ValueError("resume configuration changed: " + key)
    if args.mode == "ce" and state["bad"] >= args.patience:
        raise ValueError("CE already early-stopped; use --init for a separate continuation")
    if state["steps"] >= args.steps:
        raise ValueError("steps is the total budget, must exceed saved step")
    previous = torch.device(saved["device"])
    if previous.type != device.type:
        raise ValueError("resume device type changed")
    rng = state.get("rng", {})

    def valid_rng(x):
        return isinstance(x, torch.Tensor) and x.dtype == torch.uint8 and x.ndim == 1 and x.numel() > 0

    if not valid_rng(rng.get("cpu")):
        raise ValueError("missing CPU RNG state")
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        if rng.get("cuda_index", previous.index or 0) != index:
            raise ValueError("resume CUDA device index changed")
        states = rng.get("cuda")
        if (
            not isinstance(states, (tuple, list))
            or len(states) != torch.cuda.device_count()
            or not 0 <= index < len(states)
            or not all(map(valid_rng, states))
        ):
            raise ValueError("missing CUDA RNG state or changed visible device count")


def pair_state(s):
    if s is None:
        return None
    return {
        "pools": [torch.from_numpy(x.copy()) for x in s.pools],
        "cursors": list(s.cursors),
        "rng": s.rng.bit_generator.state,
        "digest": digest(s.rows),
    }


def restore_pairs(s, state):
    if state["digest"] != digest(s.rows):
        raise ValueError("preference pool changed")
    s.pools = [x.numpy().copy() for x in state["pools"]]
    s.cursors = list(state["cursors"])
    s.rng.bit_generator.state = state["rng"]


def atomic(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, choices=[200000, 500000], default=200000)
    p.add_argument(
        "--group",
        choices=["g0", "g1", "g2", "g2m", "g3", "g-legacy", "b81", "ema82", "ema82_30"],
        default="g0",
        type=str.lower,
    )
    p.add_argument(
        "--mode", choices=["ce", "ce-eq", "prefix", "full", "margin", "simpo", "hard"], default="ce"
    )
    p.add_argument("--init", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--amp", choices=["off", "bf16"], default="off")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--benchmark-steps", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--pair-batch", type=int, default=32)
    p.add_argument("--variant", choices=["pairs", "pairs_p95"], default="pairs_p95")
    p.add_argument("--prior", action="store_true")
    p.add_argument("--fine-boost", action="store_true")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--weight", type=float, default=0.1)
    p.add_argument("--margin", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--eval-limit", type=int, default=0)
    p.add_argument("--eval-batch", type=int, default=32)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--save", action="store_true")
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--output", type=Path)
    p.add_argument("--threads", type=int, default=4)
    return p


@torch.inference_mode()
def validate_vb(model, predictor, args):
    from ..ranker.cache import labels, requests

    q, y = requests("vb", args.eval_limit)
    hits = 0
    model.eval()
    try:
        for i, values in predictor.batches(model, q, args.eval_batch, 100, args.amp):
            pred = values[0][:, :50].cpu().numpy()
            block = q[i : i + len(pred)]
            target = labels(block, y, args.n)
            matches = (np.repeat(pred, block[:, 3], axis=0) == target[:, None]).any(1) & (target >= 0)
            hits += np.logical_or.reduceat(matches, block[:, 3].cumsum() - block[:, 3]).sum()
    finally:
        model.train()
    return float(hits / len(q))


def main():
    p = parser()
    a = p.parse_args()
    if (
        min(a.threads, a.batch, a.accum, a.steps, a.eval_batch, a.patience) < 1
        or min(a.benchmark_steps, a.eval_every, a.warmup, a.eval_limit, a.save_every) < 0
        or a.lr <= 0
    ):
        p.error("invalid budget")
    if (
        a.resume
        and a.init
        or (a.mode == "ce" and a.init)
        or (a.mode != "ce" and not (a.init or a.resume))
    ):
        p.error("continuation requires --init or --resume, pretraining only --resume")
    if a.mode == "hard" and a.prior:
        p.error("hard negatives require same-second rows")
    if a.benchmark_steps:
        a.steps = a.benchmark_steps
        if a.eval_every or a.resume or a.save_every:
            p.error("benchmark without validation, resume or periodic I/O")
    if a.mode not in ("ce", "ce-eq") and (a.pair_batch < 4 or a.pair_batch % 4):
        p.error("pair batch must be divisible by four")
    if a.output and a.output.suffix != ".pt":
        p.error("expected .pt output")
    device = torch.device(a.device)
    if device.type == "cuda" and (
        not torch.cuda.is_available() or (a.amp == "bf16" and not torch.cuda.is_bf16_supported())
    ):
        p.error("CUDA / BF16 unavailable")
    torch.set_num_threads(a.threads)
    if a.amp == "bf16":
        torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    legacy = a.group == "g-legacy"
    group = "g0" if legacy else a.group
    data = Dataset(a.n, group, device)
    model = make_model(legacy).to(device)
    meta = {"n": a.n, "group": group, "seed": a.seed, "trie_hash": data.trie_hash, "legacy": legacy}
    if a.init or a.resume:
        state = torch.load(a.init or a.resume, map_location="cpu", weights_only=True)
        if {"legacy": False, **state["meta"]} != meta or (a.init and state["mode"] != "ce"):
            raise ValueError("incompatible checkpoint")
        if a.resume:
            check_resume(state, a, device)
        model.load_state_dict(state["model"])
    phase_start = state["steps"] if a.init else (state["phase_start"] if a.resume else 0)
    stream = Stream(data, a.batch, a.seed + phase_start)
    sampler = ref = None
    if a.mode not in ("ce", "ce-eq"):
        sampler = strata(data, a.variant, a.prior, a.seed, a.mode == "hard")
        if a.mode in ("prefix", "full", "hard"):
            ref = reference(model)
        print("training pairs", len(sampler.rows), "fine fraction", sampler.p, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / max(a.warmup, 1))
    )
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    best = -1.0
    bad = done = 0
    metrics = {}
    if a.resume:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        stream.cursor = state["cursor"]
        done, best, bad = state["steps"], state["best"], state["bad"]
        if sampler:
            restore_pairs(sampler, state["sampler"])
        if ref is not None:
            ref.load_state_dict(state["reference"])
        metrics = {k: v.to(device) for k, v in state["metrics"].items()}
        set_rng(state["rng"], device)
    if a.resume or a.init:
        del state
    default = (
        Path("work/m3")
        / f"{a.group}_{a.n}_{a.seed}_{a.mode}_{a.variant}_{int(a.prior)}_{a.steps}{'_boost' if a.fine_boost else ''}.pt"
    )
    path = a.output or default
    if a.init and path.resolve() == a.init.resolve():
        raise ValueError("cannot overwrite CE reference")

    def save(dest, step):
        atomic(
            dest,
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": rng_state(device),
                "config": cfg,
                "meta": meta,
                "steps": step,
                "mode": a.mode,
                "sampler": pair_state(sampler),
                "reference": ref.state_dict() if ref is not None else None,
                "cursor": stream.cursor,
                "phase_start": phase_start,
                "best": best,
                "bad": bad,
                "metrics": metrics,
            },
        )

    evaluator = Predictor(data) if a.eval_every else None

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync()
    warm_steps = min(20, (a.steps - done) // 2)
    start = time.perf_counter()
    samples = groups = 0
    for step in range(done + 1, a.steps + 1):
        if step == done + warm_steps + 1:
            sync()
            start = time.perf_counter()
            samples = groups = 0
        optimizer.zero_grad(set_to_none=True)
        micro = [stream.next_rows() for _ in range(a.accum)]
        count = sum(len(idx) for idx, _ in micro)
        groups += count
        for idx, num in micro:
            samples += num
            h, anchors, y, w = data.anchors(idx)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=a.amp == "bf16"):
                ce = group_ce(model(h, anchors, y), y, w) * (len(idx) / count)
                loss = ce
                if sampler:
                    pairs = data.preference(sampler.sample(a.pair_batch))
                    loss, stats = mixed_loss(
                        model,
                        ce,
                        ref,
                        pairs,
                        "prefix" if a.mode == "hard" else a.mode,
                        a.beta,
                        a.weight / a.accum,
                        0.25 if a.fine_boost else sampler.p,
                        a.margin,
                    )
                    for key, v in stats.items():
                        metrics[key] = metrics.get(key, 0) + v.float()
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step % 50 == 0 or step == done + 1:
            print("step", step, "last_micro_loss", float(loss.detach()), flush=True)
        if evaluator and step % a.eval_every == 0:
            hr = validate_vb(model, evaluator, a)
            print("V-B HR@50", hr, "step", step, flush=True)
            if hr > best:
                best, bad = hr, 0
                save(path.with_suffix(".best.pt"), step)
            else:
                bad += 1
        if a.save_every and step % a.save_every == 0:
            save(path, step)
        # Continuations use the terminal weight at the same fixed budget in all arms.
        if a.mode == "ce" and bad >= a.patience:
            break
    sync()
    elapsed = time.perf_counter() - start
    measured = step - done - (warm_steps if step - done > warm_steps else 0)
    result = {
        "steps": step,
        "timed_steps": measured,
        "ms_per_step": elapsed * 1000 / measured,
        "samples_per_sec": samples / elapsed,
        "groups_per_sec": groups / elapsed,
        "max_memory_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30
        if device.type == "cuda"
        else None,
        "estimated_epoch_minutes": elapsed * len(stream.users) / samples / 60,
        "users_per_epoch": len(stream.users),
        "validation_best": best if best >= 0 else None,
        "strata": {k: v.tolist() for k, v in metrics.items()},
        "config": cfg,
    }
    print(json.dumps(result), flush=True)
    if a.benchmark_steps:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    if a.save or a.save_every or a.output:
        save(path, step)


if __name__ == "__main__":
    main()
