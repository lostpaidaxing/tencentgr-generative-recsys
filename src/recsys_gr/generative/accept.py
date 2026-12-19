"""Optional full-data acceptance, including a read-only D1 SHA check."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..data.common import OUT
from .batches import Dataset
from .model import Generator
from .objective import group_ce
from .training import strata


def check_frozen():
    outputs = json.loads(Path("reports/validation.json").read_text("utf8"))["outputs"]
    for name, meta in outputs.items():
        with (OUT / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
                raise ValueError(name)
    return len(outputs)


@torch.no_grad()
def run():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model = Generator().eval()
    report = {}
    for n in (200000, 500000):
        samples = {}
        for g in ("g0", "g3"):
            d = Dataset(n, g)
            rows = np.flatnonzero(d.q[:300, 4] == 0)
            h, a, y, w = d.anchors(rows)
            active = w > 0
            j, i = torch.where(active)
            first = i == 0
            logits = model(h, a, y)
            cutoff = a[:, 0]
            future = torch.arange(h["act"].size(1)) > cutoff[:, None]
            changed = {k: v.clone() for k, v in h.items()}
            for v in changed.values():
                v[future] = 0
            after = model(changed, a, y)
            diff = (after[:, 0] - logits[:, 0]).abs().max().item()
            if diff >= 1e-6 or not ((i > 0).any() and (h["valid"] & future).any()):
                raise ValueError("causality")
            record = {
                "anchor_groups": int(w.sum().round()),
                "users": int(first.sum()),
                "anchors": len(j),
                "changed_events": int((h["valid"] & future).sum()),
                "max_logit_delta": diff,
                "ce_untrained": float(group_ce(logits, y, w)),
            }
            for variant in ("pairs", "pairs_p95"):
                s = strata(d, variant, False, 42)
                sample = s.sample(32)
                d.preference(sample)
                if g == "g0":
                    samples[variant] = sample
                elif not np.array_equal(sample, samples[variant]):
                    raise ValueError("unpaired sampling")
                record[variant] = {"same": len(s.rows), "fine_fraction": s.p}
            report[f"{n}_{g}"] = record
            print(n, g, record, flush=True)
    report["frozen_sha_matches"] = check_frozen()
    Path("reports/generative_accept.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    run()
