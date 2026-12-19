"""Run each memory-intensive stage in a clean process to release mapped pages."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

STAGES = (
    "download",
    "audit",
    "events",
    "timeline",
    "samples",
    "preferences",
    "embeddings",
    "schema",
    "calibrate",
    "csid",
    "creatives",
    "diagnostics",
    "verify",
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", choices=STAGES, default=STAGES[0])
    p.add_argument("--stop", choices=STAGES, default=STAGES[-1])
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=5)
    p.add_argument("--burst", type=int, default=5)
    p.add_argument("--margin", type=int, default=1800)
    p.add_argument("--near", type=int, default=600)
    p.add_argument("--gamma", type=float, default=0.05)
    p.add_argument("--strength", type=float, default=20)
    c = p.parse_args()
    if (
        STAGES.index(c.start) > STAGES.index(c.stop)
        or min(c.margin, c.burst, c.near) < 0
        or min(c.gamma, c.strength) <= 0
    ):
        p.error("invalid stage range or hyperparameters")
    root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    for name, rel in {
        "TEMP": "work/tmp",
        "TMP": "work/tmp",
        "TMPDIR": "work/tmp",
        "PIP_CACHE_DIR": "work/pip",
        "HF_HOME": "data/.hf_cache",
        "HF_HUB_CACHE": "data/.hf_cache/hub",
        "NUMBA_CACHE_DIR": "work/numba",
    }.items():
        target = root / rel
        target.mkdir(parents=True, exist_ok=True)
        env[name] = str(target)
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        PYTHONPATH=str(root / "src"),
        OPENBLAS_NUM_THREADS="5",
        MKL_NUM_THREADS="5",
        OMP_NUM_THREADS="5",
    )
    actions = {
        "schema": "from recsys_gr.data.audit import schema; schema()",
        "timeline": f"from recsys_gr.data.timeline import timeline; timeline({c.burst})",
        "preferences": f"from recsys_gr.data.preferences import run; run({c.margin},{c.near})",
        "calibrate": f"from recsys_gr.data.calibrate import diagnostic,materialize\nfor n in (200000,500000): diagnostic(n,{c.gamma},{c.strength}); materialize(n)",
    }
    for stage in STAGES[STAGES.index(c.start) : STAGES.index(c.stop) + 1]:
        print("stage", stage, flush=True)
        cmd = ["-c", actions[stage]] if stage in actions else ["-m", "recsys_gr.data." + stage]
        if stage == "download":
            cmd += ["--jobs", str(c.jobs)]
        subprocess.run([sys.executable, *cmd], check=True, env=env, cwd=root)


if __name__ == "__main__":
    main()
