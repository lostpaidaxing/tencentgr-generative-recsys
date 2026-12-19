"""Synchronized V-B serving replay and failure injection."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from recsys_gr.data.common import arr, read
from recsys_gr.ranker.cache import digest, file_hash, requests, require_ranker, verify_amp
from recsys_gr.ranker.export import Dense, Gen
from recsys_gr.ranker.model import merge, rrf, top
from recsys_gr.ranker.training import Features, restore

STAGES = ("feature_prep", "dense_hstu", "gen_beam_decode", "leaf_disambig", "fusion_ranker", "total_ms")
FAULTS = {
    "rank_timeout": "rrf",
    "gen_timeout": "dense",
    "empty_paths": "dense",
    "dense_error": "gen",
    "no_history": "popular",
    "both": "popular",
}


def hashes(dense, gen, ranker):
    require_ranker(ranker)
    state = torch.load(ranker, map_location="cpu", weights_only=True)
    bind = state["binding"]
    n = bind["n"]
    trie = read("tokenizer_sid_report")[str(n)]["groups"][bind["group"]]["trie_hash"]
    lock = {
        "catalog_hash": digest(arr("catalog")[:n]),
        "trie_hash": trie,
        "dense_hash": file_hash(dense),
        "gen_hash": file_hash(gen),
    }
    if any(bind[k] != v for k, v in lock.items()):
        raise ValueError("release binding mismatch")
    lock["model_hash"] = digest(
        np.frombuffer((lock["dense_hash"] + lock["gen_hash"]).encode(), dtype="u1")
    )
    return {**lock, "ranker_hash": file_hash(ranker)}, bind


def verify(expected, actual):
    for k in ("model_hash", "catalog_hash", "trie_hash", "ranker_hash", "dense_hash", "gen_hash"):
        if not expected.get(k) or actual.get(k) != expected[k]:
            raise ValueError("release mismatch " + k)


def resolve(dense, gen, ranked, rrf_items, popular, cold):
    """Routing is per request, including partially empty beam batches."""
    d = (dense >= 0).any(1) & ~cold
    g = (gen >= 0).any(1) & ~cold
    both = d & g
    out = torch.where(d[:, None], dense[:, :50], popular.expand(len(d), -1))
    out = torch.where((g & ~d)[:, None], gen[:, :50], out)
    out = torch.where(both[:, None], ranked if ranked is not None else rrf_items, out)
    return out


class Service:
    def __init__(self, dense, gen, ranker, device, expected, width=None, bf16=False):
        lock, binding = hashes(dense, gen, ranker)
        verify(expected, lock)
        verify_amp(binding, bf16)
        self.device = torch.device(device)
        self.bf16 = bf16
        if bf16:
            torch.backends.mha.set_fastpath_enabled(False)
        self.dense = Dense(dense, self.device)
        self.dense.prepare_index()
        self.gen = Gen(gen, self.device, width or binding["width"])
        self.features = Features(self.dense, binding["group"], binding["trie_hash"])
        self.ranker, self.w = restore(ranker, binding, self.device)
        ids = arr("catalog")[: binding["n"]]
        self.pop = torch.tensor(
            np.argsort(-arr("counts")[3, ids], kind="stable")[:50], device=self.device
        )

    def now(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    @torch.inference_mode()
    def run(self, q, fault=None, *, strict=False):
        if fault not in (None, *FAULTS):
            raise ValueError(fault)
        stamps = [self.now()]
        if fault == "no_history":
            return self.pop.expand(len(q), -1), None
        # Cold rows must not reach encoders which require a nonempty prefix.
        cold_rows = q[:, 1] == self.dense.ptr[q[:, 0]]
        if cold_rows.any():
            if strict:
                raise ValueError("cold requests in timed cohort")
            result = self.pop.expand(len(q), -1).clone()
            if not cold_rows.all():
                warm = torch.as_tensor(~cold_rows, device=self.device)
                result[warm] = self.run(q[~cold_rows], fault)[0]
            return result, None
        try:
            h = self.dense.prep(q)
        except (RuntimeError, TimeoutError):
            h = None
        try:
            hist = self.gen.prep(q)
        except (RuntimeError, TimeoutError):
            hist = None
        stamps.append(self.now())
        empty = torch.full((len(q), 100), -1, device=self.device, dtype=torch.long)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            try:
                if h is None or fault in ("dense_error", "both"):
                    raise RuntimeError("injected")
                d, ds, hidden = self.dense.predict(h)
            except (RuntimeError, TimeoutError):
                d = empty
            stamps.append(self.now())
            try:
                if hist is None or fault in ("gen_timeout", "both"):
                    raise TimeoutError("injected")
                trace = self.gen.decode(hist)
                stamps.append(self.now())
                g, gs = self.gen.rank(trace)
                if fault == "empty_paths":
                    g = empty
            except (RuntimeError, TimeoutError):
                if len(stamps) == 3:
                    stamps.append(self.now())
                g = empty
            stamps.append(self.now())
            ranked = None
            backup = empty[:, :50]
            if d is not empty and g is not empty:
                pool = merge(d, g)
                backup = rrf(pool, self.w)
                try:
                    if fault == "rank_timeout":
                        raise TimeoutError("injected")
                    stats = self.features.stats(h, pool, (ds, gs))
                    score = self.features.forward(self.ranker, q, h, pool, stats, hidden)
                    ranked = top(pool[0], score)
                except (TimeoutError, RuntimeError):
                    pass
            cold = (
                ~hist["valid"].any(1)
                if hist is not None
                else (
                    ~(h[1] > 0).any(1)
                    if h is not None
                    else torch.ones(len(q), device=self.device, dtype=torch.bool)
                )
            )
            result = resolve(d, g, ranked, backup, self.pop, cold)
        stamps.append(self.now())
        if strict and (d is empty or g is empty or ranked is None):
            raise RuntimeError("unexpected degradation during timing")
        if fault is not None:
            check = {
                "rrf": backup,
                "dense": d[:, :50],
                "gen": g[:, :50],
                "popular": self.pop.expand(len(q), -1),
            }
            expected = check[FAULTS[fault]]
            if not torch.equal(result, expected) or not (result >= 0).any():
                raise AssertionError(fault)
        return result, np.r_[np.diff(stamps), stamps[-1] - stamps[0]] * 1000


def benchmark(service, q, batch, warmup=200, runs=2000):
    if not len(q) or min(runs, batch) < 1 or warmup < 0:
        raise ValueError("invalid timing budget")
    if service.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(service.device)
    values = []
    for i in range(warmup + runs):
        subset = q[(i * batch + np.arange(batch)) % len(q)]
        result, times = service.run(subset, strict=True)
        if i >= warmup:
            values.append(times)
    if result.shape != (batch, 50):
        raise ValueError("bad result shape")
    x = np.asarray(values)
    return {
        "batch": batch,
        "warmup": warmup,
        "runs": runs,
        "device": str(service.device),
        "qps": 1000 * batch / x[:, -1].mean(),
        "max_memory_allocated": torch.cuda.max_memory_allocated(service.device)
        if service.device.type == "cuda"
        else None,
        "percentiles_ms": {
            stage: dict(
                zip(("p50", "p95", "p99"), np.percentile(col, [50, 95, 99]).tolist(), strict=True)
            )
            for stage, col in zip(STAGES, x.T, strict=True)
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--dense", required=True)
    p.add_argument("--gen", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--amp", choices=("fp32", "bf16"))
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--runs", type=int, default=2000)
    p.add_argument("--widths", type=int, nargs="+")
    p.add_argument("--seal", action="store_true")
    args = p.parse_args()
    paths = (args.dense, args.gen, args.root / "din.pt")
    release = args.root / "release.json"
    lock, binding = hashes(*paths)
    bf16 = args.amp == "bf16" or (args.amp is None and args.device.startswith("cuda"))
    verify_amp(binding, bf16)
    if args.seal and not release.exists():
        with release.open("x", encoding="utf8") as f:
            json.dump(lock, f, indent=2)
    expected = json.loads(release.read_text("utf8"))
    service = Service(*paths, args.device, expected, bf16=bf16)
    q, _ = requests("vb")
    faults = {}
    for fault, target in FAULTS.items():
        out, _ = service.run(q[:1], fault)
        if fault == "no_history" and not torch.equal(out[0], service.pop):
            raise AssertionError("cold start")
        faults[fault] = {"route": target, "slots": out[0].tolist()}
    results = {}
    for width in args.widths or [binding["width"]]:
        service.gen.width = width
        results[width] = [benchmark(service, q, b, args.warmup, args.runs) for b in (1, 64)]
        print(width, results[width], flush=True)
    (args.root / "bench.json").write_text(
        json.dumps(
            {
                "release": expected,
                "faults": faults,
                "fault_protocol": "injected failures and cold-user simulation; no live SLA measurement",
                "timings": results,
                "amp": "bf16" if bf16 else "fp32",
                "torch": str(torch.__version__),
            },
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()


@torch.inference_mode()
def verifier_benchmark(
    source,
    verifier,
    q,
    batch=1,
    *,
    route="Vb",
    warmup=200,
    runs=2000,
    dense=None,
    features=None,
    ranker=None,
):
    """Live history through W100 to Top-50. No candidate or query-state cache."""
    from recsys_gr.ranker.verification import ordered

    if route not in ("W100", "Cfull", "Vb", "M4") or not len(q) or (q[:, 4] != 2).any():
        raise ValueError("expected a V-B timing route")
    if min(batch, runs) < 1 or warmup < 0 or source.gen.width != 100:
        raise ValueError("invalid timing settings")
    if route == "M4" and (dense is None or features is None or ranker is None):
        raise ValueError("live dual-route M4 dependencies required")
    if route in ("Vb", "M4") and (verifier.training or verifier.mode != "Vb"):
        raise ValueError("expected Vb eval mode")
    device = source.device

    def stamp():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    def run(rows):
        stamps = [stamp()]
        h = source.gen.prep(rows)
        dh = dense.prep(rows) if route == "M4" else None
        stamps.append(stamp())
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=source.bf16):
            if route == "M4":
                ds, dscores, seq = dense.predict(dh)
        stamps.append(stamp())
        if route == "W100":
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=source.bf16):
                trace = source.gen.decode(h)
        else:
            decoded = source.decode(h)
        stamps.append(stamp())
        if route == "W100":
            slots, scores = source.gen.rank(trace)
        else:
            packed = source.expand(decoded)
            slots, scores = packed[4:6]
        stamps.append(stamp())
        if route in ("Vb", "M4"):
            scores = source.score(verifier, source.features(packed))
            slots, scores = ordered(slots, scores, 100)
        stamps.append(stamp())
        out = slots[:, :50]
        if route == "M4":
            pool = merge(ds, slots)
            stats = features.stats(dh, pool, (dscores, scores))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=source.bf16):
                out = top(pool[0], features.forward(ranker, rows, dh, pool, stats, seq))
        stamps.append(stamp())
        if out.shape != (batch, 50):
            raise ValueError("unexpected output shape")
        return np.r_[np.diff(stamps), stamps[-1] - stamps[0]] * 1000

    timings = []
    for i in range(warmup + runs):
        if i == warmup and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        elapsed = run(q[(i * batch + np.arange(batch)) % len(q)])
        if i >= warmup:
            timings.append(elapsed)
    names = (
        "feature_prep",
        "dense_hstu",
        "gen_beam_decode",
        "leaf_expand",
        "verifier",
        "fusion_ranker",
        "total_ms",
    )
    return {
        "route": route,
        "width": 100,
        "chunk": 64,
        "batch": batch,
        "warmup": warmup,
        "runs": runs,
        "device": str(device),
        "amp": "bf16" if source.bf16 else "fp32",
        "max_memory_allocated": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
        "percentiles_ms": {
            name: dict(
                zip(("p50", "p95", "p99"), np.percentile(col, [50, 95, 99]).tolist(), strict=True)
            )
            for name, col in zip(names, np.asarray(timings).T, strict=True)
        },
    }
