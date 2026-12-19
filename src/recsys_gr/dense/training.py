"""D1 training batches. One forward per user, one loss term per reachable group."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from recsys_gr.data.common import arr, read

from .loss import SampledSoftmaxLogQLoss
from .model import DenseRetriever


def history_batch(p, columns, users, ends, device):
    """Right-pad physical histories without touching an event at or after end."""
    lengths = ends - p[users]
    if (lengths < 1).any() or (ends > p[users + 1]).any():
        raise ValueError("empty or cross-user prefix")
    i = np.arange(lengths.max())
    pad = i >= lengths[:, None]
    ix = p[users, None] + np.minimum(i, lengths[:, None] - 1)
    return tuple(
        torch.as_tensor(np.where(pad, 0, x[ix]), dtype=torch.long, device=device) for x in columns
    )


class TrainingData:
    def __init__(self, n, hard=False, pair_source="pairs"):
        self.n = n
        self.p, self.r, self.a, self.t, self.dt, self.rank, self.cat, self.y = map(
            arr, ("ptr", "hist_row", "act", "ts", "log_dt_bucket", "rank", "catalog", "targets")
        )
        self.logq = arr(f"logq_{n}").copy()
        q = arr("requests")
        self.q = q[q[:, 4] == 0]
        self.indptr = np.r_[0, np.bincount(self.q[:, 0], minlength=len(self.p) - 1).cumsum()]
        self.users = np.flatnonzero(np.diff(self.indptr))
        self.width = int(self.q[:, 3].max())
        self.hard = None
        self.hard_protocol = None
        if hard:
            if pair_source not in ("pairs", "pairs_p95"):
                raise ValueError("unknown preference source")
            pairs = arr(f"{pair_source}_{n}")
            rows = pairs[(pairs[:, 4] == 0) & (pairs[:, 5] == 0)]
            ends, idx = np.unique(rows[:, 1], return_index=True)
            slots = self.rank[self.r[rows[idx, 3]]]
            if not np.all((slots >= 0) & (slots < n)):
                raise ValueError("invalid hard negative")
            self.hard_protocol = {
                "source": f"{pair_source}_{n}",
                "same_second_only": True,
                "exclude_clicks_in_full_train_window": True,
                "followup_seconds": read(pair_source)[str(n)]["margin"],
                "eligible_groups": len(ends),
            }
            # Keep one sentinel even when filtering leaves zero eligible pairs.
            self.hard = (np.r_[ends, np.iinfo(np.int32).max], np.r_[slots, -1])

    def batch(self, users, device="cpu"):
        users = np.asarray(users)
        if (users < 0).any() or (users >= len(self.indptr) - 1).any():
            raise IndexError("invalid user")
        lo = self.indptr[users]
        sizes = self.indptr[users + 1] - lo
        if not len(users) or sizes.min() < 1:
            raise ValueError("expected users with train requests")
        row = np.repeat(np.arange(len(users)), sizes)
        offsets = np.repeat(lo + sizes - sizes.cumsum(), sizes) + np.arange(len(row))
        q = self.q[offsets]
        columns = np.arange(self.width)
        labels = self.rank[self.y[q[:, 2, None] + np.minimum(columns, q[:, 3, None] - 1)]]
        labels[(columns >= q[:, 3, None]) | (labels >= self.n)] = -1
        ok = (labels >= 0).any(1)
        if not ok.any():
            return None
        anchors = q[:, 1] - self.p[q[:, 0]] - 1
        # Each user stops immediately before its last training group.
        history = history_batch(
            self.p, (self.r, self.a, self.dt, self.t), users, self.q[lo + sizes - 1, 1], device
        )

        def tensor(x):
            return torch.as_tensor(x, dtype=torch.long, device=device)

        hard = None
        if self.hard is not None:
            ends, slots = self.hard
            end = q[ok, 1]
            at = np.searchsorted(ends, end)
            hard = tensor(np.where(ends[at] == end, slots[at], -1))
        return (*history, tensor(row[ok]), tensor(anchors[ok]), tensor(labels[ok]), hard)


class FeatureStore:
    """Private copies for device gathers. Files remain read-only. CPU can gather lazily."""

    def __init__(self, n, device="cpu", b2=False):
        self.device = torch.device(device)
        self.n = n
        self.b2 = b2
        self.tables = {}
        for key in ("rank", "catalog", "item_cat", "has_text", f"content_{n}"):
            x = arr(key)
            if key == "catalog":
                x = x[:n]
            self.tables[key] = x if self.device.type == "cpu" else torch.tensor(x, device=device)
        if b2:
            self.behavior = torch.tensor(arr(f"c_{n}") * arr(f"g_{n}")[:, None], device=device)

    def get(self, key, idx):
        table = self.tables[key]
        if isinstance(table, np.ndarray):
            return torch.from_numpy(table[idx.numpy()])
        return table[idx]

    def features(self, rid):
        slot = self.get("rank", rid).long()
        slot = torch.where((slot >= 0) & (slot < self.n), slot, -1)
        args = (
            slot,
            self.get(f"content_{self.n}", rid),
            self.get("item_cat", rid),
            self.get("has_text", rid),
        )
        if self.b2:
            return (*args, self.behavior[slot.clamp_min(0)])
        return args

    def candidates(self, slots):
        # Masked labels use a safe gather and never participate in the loss.
        return self.features(self.get("catalog", slots.clamp_min(0)).long())

    @torch.no_grad()
    def index(self, model, chunk=8192, dtype=torch.float16):
        slots = torch.arange(self.n, device=self.device)
        return torch.cat([model.items(*self.candidates(s)).to(dtype) for s in slots.split(chunk)])


def objective(model, store, criterion, batch, draws=None):
    rid, act, dt, ts, user, anchor, y, hard = batch
    hidden = model(store.features(rid), act, dt, ts)
    query = hidden[user, anchor]
    if draws is None:
        draws = criterion.sample()

    def encode(slots):
        return model.items(*store.candidates(slots))

    return criterion(
        query, y, encode(y), draws, encode(draws), hard, None if hard is None else encode(hard)
    )


def construct(config):
    return DenseRetriever(
        config["n"],
        dim=config.get("dim", 256),
        layers=config.get("layers"),
        hash_size=config.get("hash_size", 2**19),
        legacy=config["variant"] == "B1-Legacy",
        b2=config["variant"] == "B2",
    )


def load_model(path, device):
    from recsys_gr.ranker.cache import digest

    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    cfg = state["config"]
    if state["catalog_hash"] != digest(arr("catalog")[: cfg["n"]]):
        raise ValueError("dense catalog mismatch")
    model = construct(cfg)
    model.load_state_dict(state["model"])
    return model.to(device).requires_grad_(False).eval(), cfg


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, choices=(200000, 500000), default=200000)
    p.add_argument("--variant", choices=["B1", "B1-Legacy", "B1-HN", "B2"], default="B1")
    p.add_argument("--pair-source", choices=["pairs", "pairs_p95"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", choices=["bf16", "fp32"])
    p.add_argument("--steps", type=int, default=500, help="total optimizer steps, 0 for full epochs")
    p.add_argument("--benchmark-json", type=Path)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--layers", type=int, choices=[1, 2, 4, 8])
    p.add_argument("--dim", type=int, choices=[32, 64, 256, 512], default=256)
    p.add_argument("--hash-size", type=int, default=2**19)
    p.add_argument("--warmup", type=int, default=0, help="linear LR warmup steps")
    p.add_argument("--save", action="store_true")
    p.add_argument("--output")
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--resume")
    p.add_argument("--export", choices=["va", "va_last", "vb", "test"])
    p.add_argument("--cache")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--unlock-final-test", action="store_true")
    return p


def run(args):
    from recsys_gr.ranker.cache import digest

    if (
        min(args.batch, args.accum, args.epochs, args.hash_size) < 1
        or min(args.steps, args.save_every, args.warmup) < 0
        or args.lr <= 0
        or (args.pair_source and args.variant != "B1-HN")
    ):
        raise ValueError("invalid training parameters")
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    args.amp = args.amp or ("bf16" if cuda else "fp32")
    if args.amp == "bf16":
        torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(args.seed)
    data = TrainingData(args.n, args.variant == "B1-HN", args.pair_source or "pairs")
    if data.hard_protocol is not None:
        print("B1-HN", data.hard_protocol, flush=True)
        if not data.hard_protocol["eligible_groups"]:
            raise ValueError("no eligible B1-HN pairs")
    cfg = {
        k: vars(args)[k]
        for k in (
            "variant",
            "n",
            "seed",
            "amp",
            "batch",
            "accum",
            "layers",
            "dim",
            "lr",
            "warmup",
            "hash_size",
        )
    }
    cfg["hard_protocol"] = data.hard_protocol
    catalog_hash = digest(data.cat[: args.n])
    model = construct(cfg).to(device)
    store = FeatureStore(args.n, device, args.variant == "B2")
    loss_fn = SampledSoftmaxLogQLoss(data.logq).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(args.warmup, 1)))
    step = epoch = cursor = groups = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
        if state["config"] != cfg or state["catalog_hash"] != catalog_hash:
            raise ValueError("resume config or catalog mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        step, epoch, cursor, groups = [state[k] for k in ("steps", "epoch", "cursor", "groups")]
        torch.set_rng_state(state["cpu_rng"])
        if cuda:
            if state["cuda_rng"] is None:
                raise ValueError("missing CUDA RNG")
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state

    def checkpoint():
        suffix = "_p95" if args.pair_source == "pairs_p95" else ""
        path = Path(args.output or f"work/dense/{args.variant}{suffix}_{args.n}_{args.seed}_{step}.pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".partial")
        torch.save(
            {
                "config": cfg,
                "catalog_hash": catalog_hash,
                "steps": step,
                "groups": groups,
                "epoch": epoch,
                "cursor": cursor,
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if cuda else None,
                "scheduler": schedule.state_dict(),
                "optimizer": opt.state_dict(),
                "model": model.state_dict(),
            },
            tmp,
        )
        tmp.replace(path)
        return path

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    sync()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    initial = step
    start = time.perf_counter()
    warm = min(20, max(0, args.steps - step) // 2) if args.steps else 20
    steady = start
    while step < args.steps if args.steps else epoch < args.epochs:
        users = np.random.default_rng(args.seed + epoch).permutation(data.users)
        while cursor < len(users):
            micro = []
            for _ in range(args.accum):
                if cursor >= len(users):
                    break
                b = data.batch(users[cursor : cursor + args.batch], device)
                cursor += args.batch
                if b is not None:
                    micro.append(b)
            if not micro:
                continue
            size = sum(len(b[4]) for b in micro)
            opt.zero_grad(set_to_none=True)
            draws = loss_fn.sample()
            total = 0.0
            for b in micro:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp == "bf16"):
                    loss = objective(model, store, loss_fn, b, draws) * (len(b[4]) / size)
                loss.backward()
                total = total + loss.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            step += 1
            groups += size
            if step == initial + 1 or step % 50 == 0:
                print("epoch", epoch, "step", step, "groups", groups, "loss", total.item(), flush=True)
            if step == initial + warm:
                sync()
                steady = time.perf_counter()
            if args.save_every and step % args.save_every == 0 and step != args.steps:
                checkpoint()
            if step == args.steps:
                break
        if cursor >= len(users):
            epoch += 1
            cursor = 0
    sync()
    stop = time.perf_counter()
    elapsed = step - initial
    if elapsed:
        print("steps", step, "groups", groups, "ms/step", 1000 * (stop - start) / elapsed)
        if elapsed > warm:
            print("post_warmup_ms_per_step", 1000 * (stop - steady) / (elapsed - warm))
    if cuda:
        print(
            "peak_allocated",
            torch.cuda.max_memory_allocated(device),
            "peak_reserved",
            torch.cuda.max_memory_reserved(device),
        )
    if args.benchmark_json:
        if elapsed <= warm:
            raise ValueError("no timed steps")
        result = {
            "steps": step,
            "timed_steps": elapsed - warm,
            "ms_per_step": 1000 * (stop - steady) / (elapsed - warm),
            "max_memory_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30
            if cuda
            else None,
            "config": cfg,
            "users_per_epoch": len(data.users),
        }
        args.benchmark_json.parent.mkdir(parents=True, exist_ok=True)
        args.benchmark_json.write_text(json.dumps(result, indent=2), encoding="utf8")
    if args.save or args.output or args.export or args.save_every:
        return checkpoint()
    return None


def main():
    args = parser().parse_args()
    if args.export == "test" and not args.unlock_final_test:
        raise PermissionError("Test locked")
    path = run(args)
    if args.export:
        from recsys_gr.ranker.export import export

        export(
            "dense",
            path,
            args.export,
            args.cache or path.with_suffix(f".{args.export}.npz"),
            device=args.device,
            batch=args.batch,
            limit=args.limit,
            amp=args.amp,
            unlock_final_test=args.unlock_final_test,
        )


if __name__ == "__main__":
    main()
