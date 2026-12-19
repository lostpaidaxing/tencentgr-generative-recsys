"""Full V-B direct generation contrasts, common context GAUC and live serving replay."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from recsys_gr.data.common import OUT, arr
from recsys_gr.generative.export import Predictor, loader
from recsys_gr.generative.objective import pair_gap
from recsys_gr.ranker.cache import digest, file_hash, labels, requests
from recsys_gr.ranker.export import Dense
from recsys_gr.ranker.training import Features, Replay, restore
from recsys_gr.ranker.verification import Source
from recsys_gr.ranker.verifier import FrozenVerifier

from .metrics import pool_oracle
from .serving_bench import verifier_benchmark
from .summarize_suite import clustered_delta


@torch.inference_mode()
def exposure(model, data, batch, amp, *, final_cut=None, smoke=False):
    rows = arr(f"pairs_{data.n}")
    with np.load(OUT / f"sid/common_pairs_{data.n // 1000}k.npz") as f:
        if not np.array_equal(
            f["source_hashes"],
            [
                digest(rows),
                data.groups["g0"]["sid_hash"],
                data.groups["g3"]["sid_hash"],
                digest(data.catalog[: data.n]),
            ],
        ):
            raise ValueError("pair snapshot mismatch")
        p = rows[f["mask"] & (rows[:, 4] == (2 if final_cut is None else 3)) & (rows[:, 5] == 0)]
    if (
        not len(p)
        or (final_cut is not None and np.any(data.ts[p[:, 1]] < final_cut))
        or np.any(p[:, 2:4] < p[:, 1, None])
        or np.any(p[:, 2:4] >= data.ptr[p[:, 0] + 1, None])
        or np.any(data.ts[p[:, 2:4]] != data.ts[p[:, 1, None]])
        or np.any(data.act[p[:, 2:4]] != [2, 1])
    ):
        raise ValueError("missing or invalid same-second pairs")
    if smoke:
        if final_cut is not None:
            raise ValueError("no partial final pairs")
        p = p[:32]
    gaps = []
    for i in range(0, len(p), batch):
        z = p[i : i + batch]
        h = data.history(z[:, 0], z[:, 1])
        slots = data.rank[data.rid[z[:, 2:4]]]
        if np.any((slots < 0) | (slots >= data.n)):
            raise ValueError("invalid preference item")
        sid = data.tensor(data.sid[slots].astype("i8"))
        with torch.autocast(torch.device(data.device).type, dtype=torch.bfloat16, enabled=amp == "bf16"):
            diff, _ = pair_gap(model, h, h["valid"].sum(1)[:, None] - 1, sid[:, :1], sid[:, 1:], "full")
        gaps.append(diff.flatten().cpu().numpy())
    gap = np.concatenate(gaps)
    if not np.isfinite(gap).all():
        raise ValueError("invalid GAUC gap")
    key, inv, n = np.unique(p[:, :2], axis=0, return_inverse=True, return_counts=True)
    return key, np.bincount(inv, (gap > 0) + 0.5 * (gap == 0)) / n


def validate_pair(a):
    def identity(path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        return {
            k: state[k] for k in ("mode", "reference_hash", "steps", "phase_start", "meta", "config")
        }

    left, right = identity(a.first), identity(a.second)
    if (
        any(left[k] != right[k] for k in ("steps", "phase_start"))
        or any(left["meta"][k] != right["meta"][k] for k in ("seed", "trie_hash", "group", "n"))
        or any(
            left["config"].get(k) != right["config"].get(k)
            for k in ("lr", "min_ratio", "warmup", "batch", "accum", "amp")
        )
    ):
        raise ValueError("unmatched seed, tokenizer or training budget")
    if left["mode"] == "ce-eq":
        if not left["meta"].get("behavior") or right["meta"].get("behavior") or right["mode"] != "ce-eq":
            raise ValueError("expected G0-B vs G0")
    elif (
        left["mode"] != "anchored"
        or right["mode"] != "ce-eq"
        or not left["reference_hash"]
        or left["reference_hash"] != right["reference_hash"]
    ):
        raise ValueError("expected aligned and CE from the same reference")
    if a.expected_reference is not None and (
        left["mode"] != "anchored"
        or left["reference_hash"] != a.expected_reference
        or left["phase_start"] != a.expected_start
        or left["steps"] != 2000
    ):
        raise ValueError("P3 reference or step budget differs from ledger")
    return left, right


def compare(a):
    left, right = validate_pair(a)
    q, y = requests("vb")
    y = labels(q, y, 500000)
    rows = np.repeat(np.arange(len(q)), q[:, 3])
    gold = np.full((len(q), int(q[:, 3].max())), -1, "i4")
    gold[rows, np.arange(len(y)) - np.repeat(q[:, 3].cumsum() - q[:, 3], q[:, 3])] = y
    pop = arr("counts")[2, arr("catalog")[:500000]]
    user = arr("uid")[q[:, 0]]
    rates = []
    for j, checkpoint in enumerate((a.first, a.second)):
        model, data = loader(checkpoint, a.device)
        if data.n != 500000 or data.group != "g0":
            raise ValueError("expected 500k G0")
        slots = Predictor(data).predict(model, q, 32, 100, a.amp)[0]
        key, auc = exposure(model, data, 64, a.amp)
        out = {f"hr{k}": pool_oracle(slots[:, :k], gold)["hits"] for k in (10, 50, 100)}
        out.update(gauc=auc, contexts=key, uid=user, end=q[:, 1])
        hit = (slots[rows, :50] == y[:, None]).any(1) & (y >= 0)
        for name, mask in (
            ("head", pop[y.clip(min=0)] >= 51),
            ("mid", (pop[y.clip(min=0)] >= 4) & (pop[y.clip(min=0)] <= 50)),
        ):
            mask = mask & (y >= 0)
            out[name] = np.bincount(rows, mask & hit, minlength=len(q))
            out[name + "_den"] = np.bincount(rows, mask, minlength=len(q))
        np.savez_compressed(a.output / f"arm{j}.npz", **out)
        rates.append(out)
    treatment, control = rates
    if not np.array_equal(treatment["contexts"], control["contexts"]):
        raise ValueError("unaligned exposure")
    result = {"gauc": clustered_delta(key[:, 0], key[:, 1], treatment["gauc"], control["gauc"])}
    for k in ("hr50", "hr100", "hr10", "head", "mid"):
        result[k] = clustered_delta(
            user, q[:, 1], treatment[k], control[k], denominator=treatment.get(k + "_den")
        )
    result.update(
        request_hash=digest(q),
        context_hash=digest(key),
        split="vb",
        vb_seen=True,
        seed=left["meta"]["seed"],
        steps=left["steps"] + left["phase_start"],
        references=[left["reference_hash"], right["reference_hash"]],
    )
    return result


def timing(a):
    v = torch.load(a.first, map_location="cpu", weights_only=True)
    data = Replay(a.first.parent, "vb")
    bind = data.binding
    if (
        bind["phase2"]["verifier_hash"] != file_hash(a.first)
        or bind["gen_hash"] != file_hash(a.second)
        or bind["dense_hash"] != file_hash(a.dense)
        or bind["phase2"]["pool"] != "Cfull"
        or bind["phase2"]["limit_n"] is not None
        or bind["amp"] != ("bf16" if a.amp == "bf16" else "fp32")
        or v["source"]["vb"]["request_hash"] != digest(data.q)
    ):
        raise ValueError("live W100 binding mismatch")
    device = torch.device(a.device)
    source = Source(a.second, device, a.amp == "bf16")
    verifier = FrozenVerifier("Vb").to(device).eval()
    verifier.load_state_dict(v["model"])
    ranker, _ = restore(a.first.parent / "din.pt", bind, device)
    dense = Dense(a.dense, device)
    dense.prepare_index()
    feat = Features(dense, bind["group"], bind["trie_hash"])
    return {
        route: [
            verifier_benchmark(
                source,
                verifier,
                data.q,
                b,
                route=route,
                dense=dense,
                features=feat,
                ranker=ranker,
                warmup=a.warmup,
                runs=a.runs,
            )
            for b in (1, 64)
        ]
        for route in ("W100", "Cfull", "Vb", "M4")
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("compare", "timing"))
    for k in ("first", "second", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--dense", type=Path)
    p.add_argument("--expected-reference")
    p.add_argument("--expected-start", type=int)
    p.add_argument("--device", default="cpu")
    p.add_argument("--amp", choices=("off", "bf16"), default="off")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--runs", type=int, default=2000)
    a = p.parse_args()
    if "phase2" not in a.output.resolve().parts:
        p.error("phase2 only")
    a.output.mkdir(exist_ok=False, parents=True)
    result = compare(a) if a.action == "compare" else timing(a)
    result.update(first=file_hash(a.first), second=file_hash(a.second))
    (a.output / "metrics.json").write_text(
        json.dumps(result, allow_nan=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
