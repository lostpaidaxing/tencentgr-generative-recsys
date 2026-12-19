"""RQ-VAE with FP32 residual matching and training-only EMA statistics."""

import argparse
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..data.calibrate import lookup
from ..data.common import ITEM_COLS, OUT, arr
from .build import ROOT, digest, tag


def nearest(x, c):
    return (c.square().sum(-1) - 2 * x @ c.T).argmin(-1)


@torch.no_grad()
def plusplus(x, k):
    if x.shape[0] < k:
        raise ValueError("need at least K real items")
    # Cache inner products once for the small initialization reservoir.
    norms = x.square().sum(1)
    dist = (norms[:, None] + norms[None, :] - 2 * x @ x.T).clamp_min_(0)
    indices = torch.empty(k, dtype=torch.long, device=x.device)
    indices[0] = torch.randint(len(x), (), device=x.device)
    best = torch.full_like(norms, torch.inf)
    available = torch.ones_like(norms)
    for j in range(1, k):
        prev = indices[j - 1 : j]
        available.index_fill_(0, prev, 0.0)
        best = torch.minimum(best, dist.index_select(0, prev).flatten())
        weights = best * available
        indices[j : j + 1] = torch.multinomial(torch.where(weights.sum() > 0, weights, available), 1)
    return x.index_select(0, indices)


class RQVAE(nn.Module):
    def __init__(self, width=1024, k=256, dim=64, decay=0.99, beta=0.25):
        super().__init__()
        self.k, self.decay, self.beta = k, decay, beta
        self.encoder = nn.Sequential(
            nn.Linear(width, 512),
            nn.SiLU(),
            nn.Linear(512, 128),
            nn.SiLU(),
            nn.Linear(128, dim),
            nn.LayerNorm(dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(dim, 128), nn.SiLU(), nn.Linear(128, 512), nn.SiLU(), nn.Linear(512, width)
        )
        self.register_buffer("books", torch.zeros(3, k, dim))
        self.register_buffer("totals", torch.zeros_like(self.books))
        self.register_buffer("mass", torch.ones(3, k))
        self.register_buffer("hits", torch.zeros(3, k))
        self.register_buffer("idle", torch.zeros(3, k, dtype=torch.long))

    @torch.no_grad()
    def initialize(self, x):
        r = self.encoder(x).float()
        for i in range(3):
            c = plusplus(r, self.k)
            self.books[i].copy_(c)
            r = r - c[nearest(r, c)]
        self.mass.fill_(1)
        self.totals.copy_(self.books)
        self.idle.zero_()
        self.hits.zero_()

    @torch.no_grad()
    def update(self, i, r, key):
        # Keep EMA work in fp32. A fixed-width scatter avoids CUDA bincount size sync.
        h = self.hits.new_zeros(self.k)
        h.scatter_add_(0, key, torch.ones_like(key, dtype=h.dtype))
        sums = torch.zeros_like(self.books[i]).index_add_(0, key, r)
        self.mass[i].lerp_(h, 1 - self.decay)
        self.totals[i].lerp_(sums, 1 - self.decay)
        self.hits[i].add_(h)
        self.books[i].copy_(self.totals[i] / self.mass[i].clamp_min(1e-8)[:, None])

    @torch.no_grad()
    def finish_epoch(self, epoch, x):
        if not self.training:
            raise RuntimeError("frozen codebook")
        self.idle.copy_(
            torch.where(self.hits > 0, 0, self.idle + 1) if epoch > 3 else torch.zeros_like(self.idle)
        )
        self.hits.zero_()
        r = self.encoder(x).float()
        restarted = []
        for i in range(3):
            c = self.books[i]
            dead = self.idle[i] >= 2
            count = int(dead.sum())
            restarted.append(count)
            if count:
                err = (r - c[nearest(r, c)]).square().sum(1)
                src = r[err.topk(count).indices]
                c[dead] = src
                self.totals[i, dead] = src
                self.mass[i, dead] = 1
                self.idle[i, dead] = 0
            r = r - c[nearest(r, c)]
        return restarted

    def forward(self, x):
        z = self.encoder(x).float()
        keys = []
        with torch.autocast(device_type=x.device.type, enabled=False):
            residual = z.detach()
            for i, c in enumerate(self.books):
                key = nearest(residual, c)
                keys.append(key)
                v = c[key]
                if self.training:
                    self.update(i, residual, key)
                residual = residual - v
            quant = z.detach() - residual
            commitment = F.mse_loss(z, quant)
        y = F.normalize(self.decoder(z + (quant - z).detach()).float(), dim=1)
        recon = (y - x.float()).square().sum(1).mean()
        return torch.stack(keys, 1), recon + self.beta * commitment, recon.detach()


def inputs(n, source):
    ids = arr("catalog")[:n]
    present = arr("has_text" if source == 82 else "has_81")[ids]
    x = np.array(arr(f"top{source}")[:n], copy=True)
    if source == 82:
        with np.load(OUT / f"pca_{n}.npz") as data:
            field = arr("item_cat")[ids[~present], ITEM_COLS.index(str(data["field"]))]
            x[~present] = data["centers"][lookup(field, data["groups"])]
    else:
        x[~present] = x[present].mean(0, dtype="f4")
    return torch.from_numpy(x), torch.from_numpy(np.flatnonzero(present))


def train(n, source=82, device="cpu", epochs=5, batch=2048, seed=42, slow=False):
    if epochs < 1 or batch < 1:
        raise ValueError("positive epochs and batch required")
    torch.manual_seed(seed)
    start = time.perf_counter()
    x, idx = inputs(n, source)
    x, idx = x.to(device), idx.to(device)

    def take(i):
        return F.normalize(x[i].float(), dim=-1)

    model = RQVAE(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 3e-5 if slow else 3e-4},
            {"params": model.decoder.parameters(), "lr": 3e-4},
        ]
    )

    def permute():
        return idx[torch.randperm(len(idx), device=device)]

    model.initialize(take(permute()[:4096]))
    history = []
    for epoch in range(1, epochs + 1):
        order = permute()
        sums = torch.zeros(2, device=device)
        for rows in order.split(batch):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
                _, loss, recon = model(take(rows))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            sums += torch.stack((loss.detach(), recon)) * len(rows)
        restarted = model.finish_epoch(epoch, take(order[:4096]))
        losses = (sums / len(idx)).tolist()
        history.append(
            {
                "epoch": epoch,
                "loss": losses[0],
                "reconstruction": losses[1],
                "restarts": restarted,
                "elapsed_s": time.perf_counter() - start,
            }
        )
        print(n, history[-1], flush=True)
    model.eval()
    with torch.no_grad():
        keys = torch.cat([model(take(i))[0] for i in torch.arange(n, device=device).split(batch)])
        sid = keys.cpu().numpy().astype("u2")
    ROOT.mkdir(parents=True, exist_ok=True)
    suffix = "_slow" if slow else ("_30" if epochs == 30 else "")
    name = tag(n, f"ema{source}" + suffix)
    np.save(ROOT / f"sid_{name}.npy", sid)
    torch.save(model.state_dict(), ROOT / f"model_{name}.pt")
    meta = {
        "fit": len(idx),
        "seed": seed,
        "batch": batch,
        "device": device,
        "source": source,
        "slow": slow,
        "catalog_hash": digest(arr("catalog")[:n]),
        "sid_hash": digest(sid),
        "history": history,
    }
    (ROOT / f"{name}.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--source", type=int, choices=[81, 82], default=82)
    p.add_argument("--sizes", nargs="+", type=int, choices=[200000, 500000], default=[200000, 500000])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--slow", action="store_true")
    opts = p.parse_args()
    torch.set_num_threads(opts.threads)
    for size in opts.sizes:
        train(size, opts.source, opts.device, opts.epochs, opts.batch, slow=opts.slow)
