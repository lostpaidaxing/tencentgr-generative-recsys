"""Validation-only phase two. One sequential ledger per PERSIST, no GPU provisioning."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from recsys_gr.ranker.cache import file_hash

CAPS = (18, 36, 36, 24, 6)
PLAN, HARD = 120, 140
SEEDS = (42, 123, 2026)
STAGE = {
    "constant": 0,
    "cosine": 0,
    "continue": 1,
    "oracle": 1,
    "verify": 1,
    "behavior": 2,
    "behavior-cont": 2,
    "compare": 2,
    "combine": 2,
    "fusion": 2,
    "timing": 2,
    "anchors": 3,
    "pilot": 3,
    "aligned": 3,
    "no-anchor": 3,
    "prefix": 3,
    "ce": 3,
    "p3-eval": 3,
}


def decisions(e):
    """All differences in rate units. No secondary confirmation on primary failure."""

    def passes(r):
        return r["delta"] >= 0.0005 and r["ci95"][0] > 0 and r["head_low"] > -0.001

    primary = "vb_v0" in e and passes(e["vb_v0"]) and e.get("vb_joint", 0) > 0
    behavior = "behavior" in e and passes(e["behavior"])
    p3 = e.get("p3", {})
    order = ("gauc", "hr50", "hr100", "hr10")
    ok = True
    checks = {}
    for metric, threshold in zip(order, (0, -0.0002, -0.0002, -0.0001), strict=True):
        ok = ok and metric in p3 and p3[metric]["ci95"][0] > threshold
        checks[metric] = ok
    return {
        "primary": primary,
        "behavior": behavior,
        "secondary_confirmable": primary and behavior,
        "p3": checks,
        "all_improved": ok and all(p3[k]["ci95"][0] > 0 for k in order),
    }


def gate(job, seed, completed, evidence):
    if job not in STAGE or seed not in SEEDS:
        raise PermissionError("validation jobs only")
    stage = STAGE[job]
    if stage > len(completed) or completed != list(range(len(completed))) or stage in completed:
        raise PermissionError("stages must be sequential")
    if stage == 0 and seed != 42 or job in ("prefix", "no-anchor", "pilot") and seed != 42:
        raise PermissionError("single seed pilot")
    if seed != 42 and not evidence.get("pilot_ok"):
        raise PermissionError("seed 42 cost and function check first")
    if (
        job == "verify"
        and seed != 42
        and not (evidence.get("oracle_delta", 0) >= 0.0005 and evidence.get("temporal_delta", 0) > 0)
    ):
        raise PermissionError("insufficient Cfull or temporal gain")
    if job == "combine" and not (
        evidence.get("temporal_delta", 0) > 0 and evidence.get("input_delta", 0) > 0
    ):
        raise PermissionError("no support for stacking")
    if job in ("fusion", "timing") and evidence.get("gen_exclusive", 0) <= 0:
        raise PermissionError("no independent hits")
    if stage == 3:
        if job not in ("anchors", "pilot") and not evidence.get("pilot100_ok"):
            raise PermissionError("need 100 step profile")
        if seed != 42 and not decisions(evidence)["p3"]["hr10"]:
            raise PermissionError("GAUC or HR noninferiority failed")


def allowance(spent, stage, estimate, actual, rate):
    """Reserve the full timeout before launch. Crashes leave the reservation charged."""
    if (
        len(spent) != 5
        or not 0 <= stage < 5
        or any(not math.isfinite(x) or x < 0 for x in [*spent, estimate, actual, rate])
        or min(estimate, rate) <= 0
    ):
        raise ValueError("invalid meter")
    total = max(sum(spent), actual)
    if total + estimate > HARD:
        raise PermissionError("140 CU hard stop")
    if total + estimate > PLAN or spent[stage] + estimate > CAPS[stage]:
        raise PermissionError("120 CU plan or stage cap")
    return estimate * 3600 / rate


def stem(job, seed, total):
    if STAGE[job] == 0:
        return f"{job}-{seed}"
    return f"{job}-{seed}-{total}"


def command(a, root):
    job = a.job
    device = ["--device", a.device]
    amp = ["--amp", "bf16" if a.device == "cuda" else "off"]
    run = root / stem(job, a.seed, a.total)
    if job in ("verify", "oracle", "combine"):
        run = root / f"{run.name}-{a.protocol}-{a.pool}-{a.limit_n or 'all'}"
        cmd = [
            "ranker.verification",
            "--checkpoint",
            a.init,
            "--output",
            run,
            *device,
            "--amp",
            "bf16" if a.device == "cuda" else "fp32",
            "--seed",
            a.seed,
            "--pool",
            a.pool,
            "--protocol",
            a.protocol,
        ]
        if a.baseline:
            cmd += ["--baseline", a.baseline]
        if a.pool_cache:
            cmd += ["--pool-cache", a.pool_cache]
        if a.limit_n:
            cmd += ["--limit-n", a.limit_n]
        if job == "oracle":
            cmd += ["--models"]
        return cmd
    if job == "anchors":
        return ["generative.anchors", a.init, run.with_suffix(".npz"), *device, *amp, "--seed", a.seed]
    if job in ("p3-eval", "compare"):
        return ["eval.phase2", "compare", a.init, a.other, run, *device, *amp]
    if job in ("fusion", "timing"):
        if a.init.resolve().parent.parent != root or a.init.name != "Vb.pt":
            raise ValueError("use Vb.pt from this phase2 run")
        if job == "fusion":
            return ["ranker.training", a.init.parent, "--dense", a.dense, *device]
        return [
            "eval.phase2",
            "timing",
            a.init,
            a.other,
            root / f"timing-{a.init.parent.name}",
            *device,
            *amp,
            "--dense",
            a.dense,
        ]
    init = job != "behavior"
    mode = {"aligned": "anchored", "pilot": "anchored", "prefix": "prefix", "no-anchor": "anchored"}.get(
        job, "ce-eq" if init else "ce"
    )
    cmd = [
        "generative.training",
        "--n",
        500000,
        "--group",
        "g0",
        "--mode",
        mode,
        "--seed",
        a.seed,
        "--batch",
        256,
        "--accum",
        2,
        *device,
        *amp,
        "--output",
        run.with_suffix(".pt"),
        "--benchmark-steps" if job == "pilot" else "--save-every",
        100 if job == "pilot" else 250,
    ]
    if init:
        cmd += ["--init", a.init, "--base-step", a.total if STAGE[job] == 3 else 6000]
    if job in ("behavior", "behavior-cont"):
        cmd += ["--behavior"]
    if STAGE[job] == 3:
        cmd += [
            "--steps",
            100 if job == "pilot" else 2000,
            "--lr",
            3e-5,
            "--pair-batch",
            32,
            "--variant",
            "pairs",
            "--weight",
            0.1 if job == "prefix" else 0.3,
        ]
        if mode == "anchored":
            cmd += [
                "--anchor-cache",
                root / (stem("anchors", a.seed, a.total) + ".npz"),
                "--anchor-weight",
                0 if job == "no-anchor" else 0.1,
            ]
    else:
        ratio = {"constant": 1.0, "cosine": 0.1, "behavior": 1.0}.get(job, a.ratio)
        cmd += ["--steps", 6000 if not init else a.total - 6000, "--lr", 3e-4, "--min-ratio", ratio]
        if init:
            cmd += ["--probe-steps", 6000, 7000, 9000, 12000]
            if a.total == 16000:
                cmd += [16000]
    return cmd


def atomic(path, state):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(state, sort_keys=True, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def check_inputs(root, a, state):
    """Only promote successful locked checkpoints. Rehash them at each dependency."""
    successful = [r for r in state["runs"] if r["status"] == "ok"]
    artifacts = {k: v for row in successful for k, v in row.get("artifacts", {}).items()}

    def require(name, path, seed=None):
        name = stem(name, a.seed if seed is None else seed, a.total) + ".pt"
        if path is None or path.resolve() != root / name or artifacts.get(name) != file_hash(path):
            raise ValueError("missing or changed upstream checkpoint " + name)

    base = (
        ("cosine" if a.ratio == 0.1 else "constant") if a.seed == 42 and a.total == 12000 else "continue"
    )
    if a.job == "behavior-cont":
        require("behavior", a.init)
    if a.job == "combine":
        require("behavior-cont", a.init)
    if a.job == "compare":
        require("behavior-cont", a.init)
        require(base, a.other)
    if a.job == "p3-eval":
        require("aligned", a.init)
        require("ce", a.other)
    elif a.job in ("verify", "oracle") or STAGE[a.job] == 3:
        require(base, a.init)
    if STAGE[a.job] == 3 and a.job not in ("anchors", "pilot"):
        require("pilot", root / (stem("pilot", 42, a.total) + ".pt"), 42)
    if a.job in ("fusion", "timing"):
        name = a.init.resolve().relative_to(root).as_posix()
        if artifacts.get(name) != file_hash(a.init):
            raise ValueError("unregistered Vb checkpoint")


def execute(a):
    root = Path(os.environ["PERSIST"]).resolve() / "phase2"
    root.mkdir(exist_ok=True, parents=True)
    ledger = root / "ledger.json"
    lock = root / "active.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        state = (
            json.loads(ledger.read_text("utf8"))
            if ledger.exists()
            else {"spent": [0.0] * 5, "completed": [], "runs": []}
        )
        if a.action == "close":
            stage = len(state["completed"])
            done = {r["job"] for r in state["runs"] if r["status"] == "ok" and r["seed"] == 42}
            required = [
                {"constant", "cosine"},
                {"oracle"},
                {"behavior", "behavior-cont", "compare"},
                {"anchors", "pilot", "ce", "aligned", "p3-eval"},
            ]
            if stage >= 4 or not required[stage] <= done:
                raise PermissionError("incomplete stage")
            if stage == 1 and "verify" not in done:
                if not a.oracle_stop or not a.oracle_stop.strip():
                    raise PermissionError("verify first or give --oracle-stop REASON")
                state["oracle_stop"] = a.oracle_stop.strip()
            if stage == 0:
                reports = [
                    json.loads((root / f"{k}-42.probe_12000.json").read_text("utf8"))
                    for k in ("constant", "cosine")
                ]
                if reports[0]["requests_hash"] != reports[1]["requests_hash"]:
                    raise ValueError("development cohort changed")
                state["ratio"] = (
                    0.1 if reports[1]["rates"]["item50"] >= reports[0]["rates"]["item50"] else 1.0
                )
            state["completed"].append(stage)
            atomic(ledger, state)
            return
        e = json.loads(a.evidence.read_text("utf8")) if a.evidence else {}
        gate(a.job, a.seed, state["completed"], e)
        if "oracle_stop" in state and a.job in ("combine", "fusion", "timing"):
            raise PermissionError("verifier stopped after oracle")
        if a.total == 16000 and not (e.get("last_delta", 0) > 0.0005 and e.get("last_lower", 0) > 0):
            raise PermissionError("no paired evidence to extend")
        a.ratio = state.get("ratio", 1.0)
        stage = STAGE[a.job]
        seconds = allowance(state["spent"], stage, a.reserve, a.actual, a.rate)
        check_inputs(root, a, state)
        cmd = command(a, root)
        if None in cmd:
            raise ValueError("missing input")
        cmd = list(map(str, cmd))
        if a.job == "p3-eval":
            cmd += ["--expected-reference", state[f"p3-{a.seed}"], "--expected-start", str(a.total)]
        inputs = {str(p): file_hash(p) for p in map(Path, cmd) if p.is_file()}
        if any(r["cmd"] == cmd for r in state["runs"]):
            raise PermissionError("job already registered")
        if a.actual < max((r["actual_before"] for r in state["runs"]), default=0):
            raise ValueError("cumulative meter decreased")
        if stage > 0 and state.setdefault("total", a.total) != a.total:
            raise ValueError("paired training budgets differ")
        if stage == 0 and a.total != 12000:
            raise ValueError("calibrate to 12k before extension")
        if a.job in ("verify", "combine") and not any(
            r["status"] == "ok" and r["job"] == "oracle" and r["seed"] == 42 for r in state["runs"]
        ):
            raise PermissionError("run the seed 42 oracle first")
        output = Path(cmd[cmd.index("--output") + 1]) if "--output" in cmd else None
        if output and output.exists():
            raise FileExistsError(output)
        key = (
            f"start-{a.seed}"
            if stage == 0
            else f"p3-{a.seed}"
            if stage == 3 and a.job != "p3-eval"
            else None
        )
        if key and state.setdefault(key, file_hash(a.init)) != file_hash(a.init):
            raise ValueError("unmatched starting checkpoint")
        record = {
            "seed": a.seed,
            "job": a.job,
            "cmd": cmd,
            "status": "reserved",
            "inputs": inputs,
            "actual_before": a.actual,
            "rate": a.rate,
            "reserve": a.reserve,
            "evidence": e,
            "gates": decisions(e),
            "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        state["spent"][stage] += a.reserve
        state["runs"].append(record)
        atomic(ledger, state)
        start = time.monotonic()
        try:
            subprocess.run(
                [sys.executable, "-m", "recsys_gr." + cmd[0], *cmd[1:]], check=True, timeout=seconds
            )
            if output:
                paths = [output] if output.is_file() else list(output.glob("*.pt"))
                record["artifacts"] = {p.relative_to(root).as_posix(): file_hash(p) for p in paths}
            record["status"] = "ok"
        finally:
            elapsed = time.monotonic() - start
            cost = elapsed * a.rate / 3600
            state["spent"][stage] += cost - a.reserve
            record.update(seconds=elapsed, estimated_cu=cost)
            if record["status"] != "ok":
                record["status"] = "stopped"
            atomic(ledger, state)
    finally:
        lock.unlink()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "run", "close"))
    p.add_argument("--job", choices=tuple(STAGE))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--seed", type=int, choices=SEEDS, default=42)
    p.add_argument("--pool", choices=("C100", "C+", "Cfull"), default="Cfull")
    p.add_argument("--limit-n", type=int, choices=(100, 200))
    p.add_argument("--oracle-stop", help="reason for closing stage 1 without verifier training")
    p.add_argument("--pool-cache", type=Path, help="optional reusable local phase2 pool directory")
    p.add_argument("--protocol", choices=("temporal", "concurrent"), default="temporal")
    p.add_argument("--total", type=int, choices=(12000, 16000), default=12000)
    for key in ("init", "other", "dense", "baseline", "evidence"):
        p.add_argument("--" + key, type=Path)
    for key in ("actual", "reserve", "rate"):
        p.add_argument(
            "--" + key, type=float, help="phase2 cumulative billed CU, reservation CU, CU/h respectively"
        )
    a = p.parse_args(argv)
    if a.action == "plan":
        print(
            json.dumps(
                {
                    "stages": STAGE,
                    "stage_caps": CAPS,
                    "plan": PLAN,
                    "hard": HARD,
                    "seeds": SEEDS,
                    "evaluation": "V-B only",
                    "meter": "CU and CU/h supplied before each run",
                },
                indent=2,
            )
        )
        return
    if a.action == "run" and None in (a.job, a.actual, a.rate, a.reserve):
        p.error("run requires job, actual, rate and reserve")
    execute(a)
