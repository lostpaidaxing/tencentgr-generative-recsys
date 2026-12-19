"""Plan or execute independent M3 jobs. No Test access and no cloud provisioning."""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


def jobs(a):
    common = [
        "--n",
        str(a.n),
        "--device",
        a.device,
        "--amp",
        a.amp,
        "--batch",
        str(a.batch),
        "--accum",
        str(a.accum),
        "--eval-every",
        str(a.every),
        "--eval-limit",
        str(a.limit),
        "--save-every",
        str(a.save_every),
        "--warmup",
        str(a.warmup),
    ]
    out = a.root / str(a.n)
    for seed in a.seeds:
        groups = ["g0", "g2", "g2m", "g3"]
        if seed == a.seeds[0]:
            groups += ["g1", "g-legacy"]
            if a.compare:
                groups += ["b81", "ema82_30"]
        for group in groups:
            base = common + ["--seed", str(seed), "--group", group]
            ce = out / f"{seed}_{group}_ce.pt"
            if a.stage != "alignment":
                yield base + ["--steps", str(a.steps)], ce, None
            if a.stage == "ce" or group not in ("g0", "g3"):
                continue
            modes = ["ce-eq", "prefix"]
            if seed == a.seeds[0] and group == "g3":
                modes += ["full", "margin", "simpo", "prefix-boost"]
                if a.hard:
                    modes.append("hard")
            for mode in modes:
                opts = [
                    "--steps",
                    str(a.continue_steps),
                    "--variant",
                    "pairs",
                    "--mode",
                    mode.split("-boost")[0],
                ]
                if mode == "prefix-boost":
                    opts.append("--fine-boost")
                yield base + opts, out / f"{seed}_{group}_short_{mode}.pt", ce.with_suffix(".best.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["ce", "alignment", "all"], default="ce")
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", choices=["off", "bf16"], default="bf16")
    p.add_argument("--n", type=int, choices=[200000, 500000], default=200000)
    p.add_argument("--root", type=Path, default=Path("work/matrix"))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--continue-steps", type=int, default=500)
    p.add_argument("--every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--short-observation", action="store_true")
    p.add_argument("--hard", action="store_true")
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    if a.stage != "ce" and not a.short_observation:
        p.error("alignment is exploratory only: supply --short-observation")
    if not 0 < a.every <= a.steps or (a.stage != "ce" and a.every > a.continue_steps):
        p.error("each phase needs at least one V-B evaluation")
    for opts, path, init in jobs(a):
        cmd = [sys.executable, "-m", "recsys_gr.generative.training", *opts, "--output", str(path)]
        if init:
            cmd += ["--init", str(init)]
        print(shlex.join(cmd), flush=True)
        if a.run:
            if path.exists() or path.with_suffix(".best.pt").exists():
                raise FileExistsError(f"{path}: use training --resume or a fresh matrix root")
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
