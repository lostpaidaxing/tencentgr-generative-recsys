"""Separate A/B processes share only durable outputs. No runtime provisioning."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from recsys_gr.data.common import arr
from recsys_gr.eval.metrics import retrieval
from recsys_gr.eval.summarize_suite import aggregate
from recsys_gr.ranker.cache import file_hash, labels, load_cache, require_ranker

SEEDS = (42, 123, 2026)
DENSE = "dense.training"
GEN = "generative.training"
FUSION_CANDIDATES = {"A": ("B1-42", "B2-42"), "B": ("g0-42", "g3-42")}


def matrix(role):
    if role == "A":
        for variant in ("B1", "B1-Legacy", "B1-HN", "B2"):
            for seed in SEEDS if variant == "B1" else SEEDS[:1]:
                yield f"{variant}-{seed}", ["--variant", variant, "--seed", seed], None
        for layers in (2, 4, 8):
            for d in (256, 512):
                if (layers, d) != (4, 256):
                    yield f"S1-{layers}-{d}", ["--layers", layers, "--dim", d], None
    else:
        for g in ("g0", "g1", "g2", "g2m", "g3", "g-legacy", "b81", "ema82_30"):
            for seed in SEEDS if g in ("g0", "g2", "g2m", "g3") else SEEDS[:1]:
                base = f"{g}-{seed}"
                common = ["--group", g, "--seed", seed]
                yield base, common, None
                if g in ("g0", "g3"):
                    modes = ["ce-eq", "prefix"]
                    if g == "g3" and seed == 42:
                        modes += ["full", "margin", "simpo", "hard", "boost"]
                    for mode in modes:
                        opts = (
                            ["--mode", "prefix", "--fine-boost"] if mode == "boost" else ["--mode", mode]
                        )
                        yield base + "-" + mode, common + opts + ["--variant", "pairs"], base


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def call(module, *args):
    cmd = [sys.executable, "-m", "recsys_gr." + module, *map(str, args)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def command(role, n, args):
    return [
        DENSE if role == "A" else GEN,
        "--device",
        args.device,
        "--amp",
        "bf16" if args.device == "cuda" else ("fp32" if role == "A" else "off"),
        "--n",
        n,
        "--batch",
        args.batch,
        "--accum",
        args.accum,
    ]


def runtime(args):
    if args.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("need BF16 CUDA device")
    if args.device == "cpu" and not args.smoke:
        raise ValueError("CPU mode requires --smoke")
    if args.smoke and args.unlock_final_test:
        raise PermissionError("no smoke Test")
    if not args.smoke and not os.getenv("PERSIST"):
        raise ValueError("set PERSIST to a shared persistent directory")
    root = Path(os.getenv("PERSIST", "work/colab_smoke")) / ("smoke" if args.smoke else "official")
    root.mkdir(parents=True, exist_ok=True)
    return root


def bundle_id():
    manifest = Path("BUNDLE.json")
    return file_hash(manifest) if manifest.exists() else None


def sizes():
    if bundle_id():
        return read(Path("BUNDLE.json"))["sizes"]
    return [n for n in (200000, 500000) if Path(f"data/processed/logq_{n}.npy").is_file()]


def calibrate(root, args):
    role = args.role
    start = time.monotonic()
    rows = {}
    for n in sizes():
        path = root / f"{role}_{n}.benchmark.json"
        steps = 2 if args.smoke else 500
        cmd = command(role, n, args)
        if role == "A":
            call(*cmd, "--steps", steps, "--benchmark-json", path)
        else:
            call(*cmd, "--benchmark-steps", steps, "--output", root / f"{role}_{n}.pt")
        stats = read(path)
        steps_total = sum(args.continue_steps if base else args.steps for _, _, base in matrix(role))
        rows[n] = {
            "ms": stats["ms_per_step"],
            "peak_gib": stats["max_memory_allocated_gib"],
            "estimated_training_hours": steps_total * stats["ms_per_step"] / 3600000,
            "budget": [args.steps, args.continue_steps, args.batch, args.accum],
        }
    atomic(
        root / f"calibration_{role}.json",
        {
            "rows": rows,
            "elapsed_seconds": time.monotonic() - start,
            "bundle": bundle_id(),
            "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
        },
    )
    print(rows)


def lock(root, args):
    cards = [read(root / f"calibration_{role}.json") for role in ("A", "B")]
    if any(card.get("bundle") != bundle_id() for card in cards):
        raise ValueError("different runtime bundles")
    slow = any(c["elapsed_seconds"] > 900 for c in cards)
    if slow and not args.accept_slow:
        raise ValueError("D2 exceeded 15 minutes; review timings before lock --accept-slow")
    qualified = {}
    for n in sizes():
        if not all(str(n) in c["rows"] for c in cards):
            continue
        rows = [c["rows"][str(n)] for c in cards]
        if any(x["budget"] != [args.steps, args.continue_steps, args.batch, args.accum] for x in rows):
            raise ValueError("calibration budget mismatch")
        hours = sum(x["estimated_training_hours"] for x in rows)
        if (
            hours * 4 + 12 <= args.budget_hours
            and max(x["peak_gib"] or 0 for x in rows) < args.memory_gib
        ):
            qualified[n] = hours
    if not qualified:
        raise ValueError("no calibrated catalog within budget")
    n = max(qualified)
    result = {
        "n": n,
        "bundle": bundle_id(),
        "training_gpu_hours": qualified[n],
        "reserved_gpu_hours": 4 * qualified[n] + 12,
        "budget": [args.steps, args.continue_steps, args.batch, args.accum],
        "over_15_minutes": slow,
    }
    dest = root / "locked.json"
    if dest.exists() and read(dest) != result:
        raise ValueError("new budget requires a new run directory")
    atomic(dest, result)
    print(result)


def score(cache, route, dest):
    q, y, d, m = load_cache(cache, "vb", route == "gen")
    n = m["n"]
    metrics, hits = retrieval(d["slots"], labels(q, y, n), q[:, 3], arr("counts")[2, arr("catalog")[:n]])
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "hits.npz", end=d["req_idx"], uid=d["uid"], model=hits)
    atomic(dest / "suite.json", {"n": n, "split": "vb", "binding": m, "metrics": {"model": metrics}})
    return metrics["full_hr50"]


def export(route, ckpt, split, path, args, width=100):
    batch = args.replay_batch
    if route == "gen" and Path(ckpt).stem.startswith("ema82_30-"):
        batch = min(batch, 4)
    opts = ["--batch", batch, "--device", args.device, "--width", width]
    if args.smoke:
        opts += ["--limit", args.limit]
    if split == "test":
        if not args.unlock_final_test:
            raise PermissionError("Test locked")
        opts += ["--unlock-final-test"]
    call("ranker.export", route, ckpt, split, path, *opts)


def ema_artifacts(dest, n, device):
    """Persist non-deterministic GPU artifacts before the first comparison checkpoint."""
    tag = f"{n // 1000}k_ema82_30"
    local = Path("data/processed/sid")
    saved = dest / "ema"
    saved.mkdir(exist_ok=True)
    manifest = saved / "hashes.json"
    files = [f"sid_{tag}.npy", f"{tag}.json", f"model_{tag}.pt"]
    if manifest.exists():
        hashes = read(manifest)
        for name in files:
            if not (saved / name).is_file() or file_hash(saved / name) != hashes.get(name):
                raise ValueError("persisted EMA artifact mismatch")
        for name in files:
            shutil.copyfile(saved / name, local / name)
    else:
        if any(dest.glob("ema82_30-*.pt")):
            raise ValueError("missing EMA manifest for existing M3 checkpoint; restore B/ema")
        call("tokenizer.ema", "--device", device, "--epochs", 30, "--sizes", n)
        for name in files:
            shutil.copyfile(local / name, saved / name)
        atomic(manifest, {k: file_hash(saved / k) for k in files})
    call("tokenizer.compare", "--variant", "ema82_30", "--sizes", n)


def train(root, n, args):
    role = args.role
    dest = root / role
    dest.mkdir(exist_ok=True)
    route = "dense" if role == "A" else "gen"
    scores = {}
    runs = []
    cache = Path(f"work/{role}_selection.npz")
    for name, opts, base in matrix(role):
        if args.smoke and name not in ("B1-42", "g0-42", "g0-42-prefix"):
            continue
        path = dest / f"{name}.pt"
        count = args.continue_steps if base else args.steps
        cmd = (
            command(role, n, args)
            + opts
            + ["--steps", count, "--output", path, "--save-every", args.interval]
        )
        if args.smoke and role == "A":
            cmd += ["--layers", 2, "--dim", 64, "--hash-size", 8192]
        if name == "ema82_30-42":
            ema_artifacts(dest, n, args.device)
        saved = 0
        if path.exists():
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            saved = state["steps"]
            del state
            cmd += ["--resume", path]
        elif base:
            cmd += ["--init", dest / f"{base}.pt"]
        if saved < count:
            call(*cmd)
        run = dest / name
        runs.append(run)
        if (run / "suite.json").exists() and read(run / "suite.json")["binding"][
            "model_hash"
        ] == file_hash(path):
            hr = read(run / "suite.json")["metrics"]["model"]["full_hr50"]
        else:
            export(route, path, "vb", cache, args)
            hr = score(cache, route, run)
        # T-Cmp and ablations stay in the table, never silently select a diagnostic.
        if name in FUSION_CANDIDATES[role]:
            scores[name] = hr
    best = max(scores, key=scores.get)
    path = dest / f"{best}.pt"
    for split in ("va", "vb"):
        export(route, path, split, root / f"{route}_{split}.npz", args)
    atomic(
        root / f"{role}_ready.json",
        {
            "checkpoint": path.name,
            "sha": file_hash(path),
            "scores": scores,
            "runs": [p.name for p in runs],
        },
    )


def selected(root, role):
    ready = read(root / f"{role}_ready.json")
    if ready["checkpoint"] not in {f"{name}.pt" for name in FUSION_CANDIDATES[role]}:
        raise ValueError("diagnostic checkpoint cannot be promoted to fusion")
    path = root / role / ready["checkpoint"]
    if file_hash(path) != ready["sha"]:
        raise ValueError("changed selected checkpoint")
    return path


def fusion(root, args):
    dense, gen = selected(root, "A"), selected(root, "B")
    if not (root / "release.json").exists():
        call(
            "ranker.training",
            root,
            "--device",
            args.device,
            "--dense",
            dense,
            "--batch",
            args.replay_batch,
        )
    require_ranker(root / "din.pt", allow_legacy=(root / "release.json").exists())
    widths = [25] if args.smoke else [20, 50, 100, 200]
    call(
        "eval.serving_bench",
        root,
        "--dense",
        dense,
        "--gen",
        gen,
        "--device",
        args.device,
        "--seal",
        "--widths",
        *widths,
        "--runs",
        2 if args.smoke else 2000,
        "--warmup",
        1 if args.smoke else 200,
    )
    pareto = {}
    timing = read(root / "bench.json")["timings"]
    for width in widths:
        cache = Path("work/beam_vb.npz")
        export("gen", gen, "vb", cache, args, width)
        hr = score(cache, "gen", root / f"beam_{width}")
        pareto[width] = {"hr50": hr, "timings": timing[str(width)]}
    atomic(root / "pareto.json", pareto)
    runs = [
        root / role / name for role in ("A", "B") for name in read(root / f"{role}_ready.json")["runs"]
    ]
    aggregate([*runs, root / "vb"], root / "matrix")
    atomic(
        root / "freeze.json",
        {
            key: file_hash(root / key)
            for key in (
                "release.json",
                "din.pt",
                "mlp.pt",
                "linear.pt",
                "A_ready.json",
                "B_ready.json",
                "ranker_status.json",
            )
            if key != "ranker_status.json" or (root / key).is_file()
        },
    )


def final(root, args):
    if not args.unlock_final_test:
        raise PermissionError("explicit --unlock-final-test required")
    for key, sha in read(root / "freeze.json").items():
        if file_hash(root / key) != sha:
            raise ValueError("freeze mismatch")
    dense, gen = selected(root, "A"), selected(root, "B")
    with (root / "test.started").open("x", encoding="utf8") as f:
        f.write(file_hash(root / "freeze.json"))
    for route, model in (("dense", dense), ("gen", gen)):
        export(route, model, "test", root / f"{route}_test.npz", args)
    call("ranker.training", root, "--dense", dense, "--device", args.device, "--unlock-final-test")


def main():
    if sys.argv[1:2] == ["phase2"]:
        if __package__:
            from .phase2 import main as phase2_main
        else:
            from phase2 import main as phase2_main

        return phase2_main(sys.argv[2:])
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=["A", "B"])
    p.add_argument("phase", choices=["plan", "calibrate", "lock", "train", "fusion", "final"])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--limit", type=int, default=8192)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--continue-steps", type=int, default=1000)
    p.add_argument("--interval", type=int, default=250)
    p.add_argument("--replay-batch", type=int, default=64)
    p.add_argument("--budget-hours", type=float, default=92)
    p.add_argument("--memory-gib", type=float, default=30)
    p.add_argument("--accept-slow", action="store_true")
    p.add_argument("--unlock-final-test", action="store_true")
    args = p.parse_args()
    if args.phase == "plan":
        print(json.dumps(list(matrix(args.role)), indent=2))
        return
    if args.role == "B" and args.phase not in ("calibrate", "train"):
        p.error("lock, fusion and final belong to card A")
    if args.unlock_final_test != (args.phase == "final"):
        p.error("only final requires --unlock-final-test")
    if args.smoke:
        args.steps, args.continue_steps, args.batch, args.accum = 4, 1, 8, 1
    if (
        min(
            args.steps,
            args.continue_steps,
            args.batch,
            args.accum,
            args.interval,
            args.limit,
            args.replay_batch,
        )
        < 1
    ):
        p.error("positive budgets required")
    root = runtime(args)
    if args.phase != "final" and (root / "freeze.json").exists():
        raise PermissionError("frozen run; choose a new PERSIST for any further experiments")
    if args.phase == "calibrate":
        return calibrate(root, args)
    if args.phase == "lock":
        return lock(root, args)
    config = read(root / "locked.json")
    if config["bundle"] != bundle_id():
        raise ValueError("bundle changed since D2")
    if config["budget"] != [args.steps, args.continue_steps, args.batch, args.accum]:
        raise ValueError("use locked budget")
    if args.phase == "train":
        return train(root, config["n"], args)
    if args.phase == "fusion":
        return fusion(root, args)
    final(root, args)


if __name__ == "__main__":
    main()
