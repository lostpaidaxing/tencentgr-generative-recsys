"""Single-pass frozen retrieval and ranking. No fitting or model selection."""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from recsys_gr.data.common import arr, read
from recsys_gr.generative.search import rank_leaves, user_mean
from recsys_gr.ranker.cache import digest, file_hash
from recsys_gr.ranker.export import Dense, Gen
from recsys_gr.ranker.model import Ranker, merge, top
from recsys_gr.ranker.training import Features
from recsys_gr.ranker.verification import Source, ordered
from recsys_gr.ranker.verifier import FrozenVerifier, MatchedDIN, restrict_scores

from .blind_metrics import Scorecard
from .phase2 import exposure

SEEDS = (42, 123, 2026)
DENSE = ("Legacy", "B1", "B2")
GEN = ("G0", "G3", "CE", "Prefix", *(f"{g}_{s}" for s in SEEDS for g in ("G0", "GB")))
CHECKS = {"G0_42": ("NBV", "V0", "Vb", "MatchedDIN"), "GB_42": ("GB_Vb", "GB_MatchedDIN")}
MODES = ("linear", "mlp", "din")
FUSION = {"base": ("G0", 0.8), "enhanced": ("Vb", 0.5)}
WEIGHTS = (*DENSE, *GEN, *sum(CHECKS.values(), ()), *(f"{n}_{m}" for n in FUSION for m in MODES))
PAIRS = [
    ("B1", "Legacy"),
    ("B2", "B1"),
    ("G3", "G0"),
    ("Prefix", "CE"),
    ("G0_42", "G0"),
    ("V0", "joint"),
    ("Vb", "joint"),
    ("Vb", "V0"),
    ("Vb", "NBV"),
    ("MatchedDIN", "Vb"),
    ("MatchedDIN", "joint"),
    ("within", "joint"),
    ("cross", "joint"),
    ("Vb", "within"),
    ("Vb", "cross"),
    ("GB_Vb", "GB_joint"),
    ("GB_MatchedDIN", "GB_joint"),
    ("GB_Vb", "Vb"),
    ("GB_MatchedDIN", "MatchedDIN"),
    ("GB_MatchedDIN", "GB_Vb"),
    ("Vb", "B2"),
    ("MatchedDIN", "B2"),
    ("enhanced_din", "base_din"),
    ("enhanced_RRF", "base_RRF"),
    *((f"{n}_{m}", "B2") for n in FUSION for m in (*MODES, "RRF")),
    *((f"{n}_din", f"{n}_RRF") for n in FUSION),
]
CONTRACT = {
    "n": 500000,
    "width": 100,
    "cuts": [1747554093, 1747809424],
    "tv": 1747681758,
    "requests": 411372,
    "covered": 104016,
    "targets": 412402,
    "amp": "bf16",
    "temperature": 0.1,
    "generation_batch": 64,
    "dense_batch": 256,
    "fusion_batch": 128,
    "chunk": 64,
    "rrf_dense": {"base": 0.8, "enhanced": 0.5},
    "protocol": "frozen temporal verifier trained before Tv; base M4 full VA; enhanced M4 early VA",
    "statistics": "paired whole users, 10000 draws seed 42, out-of-catalog included; target head 51+, mid 4-50",
    "exposure": "generator path gaps, common G0/G3 separable same-second 30min, ties half, macro context",
    "transition": "prior click group to target, distinct other users before T1",
    "primary": "GB minus G0 at 12000, seeds 42/123/2026, equal seed means per user, HR50",
    "contrasts": [list(pair) for pair in PAIRS],
    "oracle": "C100 sorted joint, C+ its complete leaves, Cfull all W100 leaves",
    "pools": {k: list(v) for k, v in CHECKS.items()},
    "modes": ["within", "cross"],
    "seeds": list(SEEDS),
}


def validate(root, manifest):
    if manifest["contract"] != CONTRACT or set(manifest["weights"]) != set(WEIGHTS):
        raise ValueError("incompatible protocol")
    for name, row in manifest["weights"].items():
        if file_hash(root / (name + ".pt")) != row["sha256"]:
            raise ValueError("changed weight " + name)
    if read("events")["cuts"] != CONTRACT["cuts"]:
        raise ValueError("changed time split")
    if digest(arr("catalog")[:500000]) != manifest["catalog"]:
        raise ValueError("changed catalog")


def claim(root, manifest_hash, approved):
    if approved.get("approved") is not True or approved.get("sha256") != manifest_hash:
        raise PermissionError("approval not bound to manifest")
    with (root / "blind.lock").open("x") as f:
        f.write(manifest_hash)


def write(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def weighted(pool, w):
    slots, a, b = pool
    score = (a > 0) * w / (60 + a) + (b > 0) * (1 - w) / (60 + b)
    return top(slots.masked_fill(score <= 0, -1), score, 100)


def oracles(slots, leaf, gold):
    correct = (slots[:, :, None] == gold[:, None, :]).any(-1) & (slots >= 0)
    first = correct[:, :100].any(1)
    same = (leaf[:, :, None] == leaf[:, None, :100]) & (slots[:, None, :100] >= 0)
    return first, (correct & same.any(-1)).any(1), correct.any(1)


class Run:
    def __init__(self, root, manifest, sc, device):
        self.root = root
        self.m = manifest["weights"]
        self.sc = sc
        self.device = torch.device(device)
        self.routes = {}

    def path(self, k):
        return self.root / (k + ".pt")

    def load(self, k):
        return torch.load(self.path(k), map_location="cpu", weights_only=True, mmap=True)

    def original(self, k):
        return self.m[k]["original_sha256"]

    def batches(self, n):
        for i in range(0, len(self.sc.q), n):
            if i % (n * 500) == 0:
                print("rows", i, len(self.sc.q), flush=True)
            sl = slice(i, i + n)
            yield sl, self.sc.q[sl]

    def record(self, k, slots, scores=None):
        self.sc.add(k, slots)
        if scores is not None:
            if not np.isfinite(scores[slots >= 0]).all():
                raise ValueError("nonfinite scores")
            self.routes[k] = (slots, scores)
        path = self.sc.root / (k + ".npz")
        with path.with_suffix(".partial").open("wb") as f:
            np.savez_compressed(f, slots=slots)
        path.with_suffix(".partial").replace(path)
        print("saved", k, flush=True)

    def dense(self, k):
        d = Dense(self.path(k), self.device)
        d.prepare_index()
        x = np.empty((len(self.sc.q), 100), "i4")
        y = np.empty_like(x, dtype="f4")
        for sl, q in self.batches(256):
            with torch.autocast(self.device.type, dtype=torch.bfloat16):
                slots, score, _ = d.predict(d.prep(q))
            x[sl] = slots.cpu().numpy()
            y[sl] = score.float().cpu().numpy()
        self.record(k, x, y if k == "B2" else None)

    def verifier(self, k, parent):
        state = self.load(k)
        meta = state["source"]
        if (
            meta["model"] != self.original(parent)
            or meta["pool"] != "Cfull"
            or meta["protocol"] != "temporal"
            or meta["cuts"] != CONTRACT["cuts"]
        ):
            raise ValueError("verifier binding")
        variant = state["variant"]
        if variant != self.m[k]["variant"]:
            raise ValueError("wrong variant")
        model = MatchedDIN() if variant == "DIN" else FrozenVerifier(variant)
        model.load_state_dict(state["model"])
        return model.to(self.device).eval()

    def gen(self, k):
        source = Source(self.path(k), self.device, True) if k in CHECKS else None
        engine = source.gen if source else Gen(self.path(k), self.device, 100)
        checks = {v: self.verifier(v, k) for v in CHECKS.get(k, ())}
        stem = "GB_" if k == "GB_42" else ""
        extra = [*checks, stem + "joint"] if source else []
        if k == "G0_42":
            extra += ["within", "cross"]
        slots = {v: np.empty((len(self.sc.q), 100), "i4") for v in [k, *extra]}
        scores = {
            v: np.empty_like(slots[v], dtype="f4") for v in (k, "Vb") if v in slots and v in ("G0", "Vb")
        }
        flags = np.empty((3, len(self.sc.q)), bool)
        for sl, q in self.batches(64):
            h = engine.prep(q)
            if source:
                pool, trace = source.pool(h, {"pool": "Cfull", "limit_n": None})
                paths, logp = trace[-1]
                user = user_mean(h, h["valid"].sum(1) - 1)
                b = source.features(pool)
                flags[:, sl] = (
                    torch.stack(
                        oracles(
                            b.slots, b.leaf_id, torch.as_tensor(self.sc.gold[sl], device=self.device)
                        )
                    )
                    .cpu()
                    .numpy()
                )
                slots[stem + "joint"][sl] = b.slots[:, :100].cpu().numpy()
                for name, model in checks.items():
                    s = source.score(model, b)
                    if not torch.isfinite(s[b.valid]).all():
                        raise ValueError("invalid verifier output")
                    items, values = ordered(b.slots, s, 100)
                    slots[name][sl] = items.cpu().numpy()
                    if name == "Vb":
                        scores[name][sl] = values.cpu().numpy()
                        for mode in ("within", "cross"):
                            shift = restrict_scores(b, s, mode)
                            slots[mode][sl] = ordered(b.slots, shift, 100)[0].cpu().numpy()
            else:
                with torch.autocast(self.device.type, dtype=torch.bfloat16):
                    paths, logp, user = engine.decode(h)
            x, y = rank_leaves(engine.trie, paths, logp, user, engine.content)
            slots[k][sl] = x.cpu().numpy()
            if k in scores:
                scores[k][sl] = y.float().cpu().numpy()
        if source:
            for name, hit in zip(("C100", "C+", "Cfull"), flags, strict=True):
                self.sc.oracle(stem + name, hit)
        for name, x in slots.items():
            self.record(name, x, scores.get(name))
        self.sc.gauc(
            k,
            *exposure(
                engine.model,
                engine.data,
                64,
                "bf16",
                final_cut=self.sc.final_cut,
                smoke=not self.sc.final,
            ),
        )

    def fusion(self, name, d):
        route, w = FUSION[name]
        parent = "G0" if name == "base" else "G0_42"
        models = {}
        for mode in MODES:
            state = self.load(name + "_" + mode)
            meta = state["binding"]
            if (
                meta["dense_hash"] != self.original("B2")
                or meta["gen_hash"] != self.original(parent)
                or state["weight"] != w
                or meta["width"] != 100
                or meta["amp"] != "bf16"
            ):
                raise ValueError("fusion route mismatch")
            if route == "Vb" and meta["phase2"]["verifier_hash"] != self.original("Vb"):
                raise ValueError("fusion verifier mismatch")
            model = Ranker(**state["config"])
            model.load_state_dict(state["model"])
            models[mode] = model.to(self.device).eval()
        f = Features(d, "g0", meta["trie_hash"])
        pred = {k: np.empty((len(self.sc.q), 100), "i4") for k in ("RRF", *models)}
        union = np.zeros(len(self.sc.q), bool)
        for sl, q in self.batches(128):
            (a, x), (b, y) = [
                (torch.as_tensor(s[sl], device=self.device), torch.as_tensor(t[sl], device=self.device))
                for s, t in (self.routes["B2"], self.routes[route])
            ]
            pool = merge(a, b)
            gold = torch.as_tensor(self.sc.gold[sl], device=self.device)
            union[sl] = (
                ((pool[0][:, :, None] == gold[:, None, :]) & (gold[:, None, :] >= 0))
                .any(2)
                .any(1)
                .cpu()
                .numpy()
            )
            pred["RRF"][sl] = weighted(pool, w).cpu().numpy()
            h = d.prep(q)
            stats = f.stats(h, pool, (x, y))
            with torch.autocast(self.device.type, dtype=torch.bfloat16):
                for mode, model in models.items():
                    score = f.forward(model, q, h, pool, stats)
                    if not torch.isfinite(score[pool[0] >= 0]).all():
                        raise ValueError("invalid fusion")
                    pred[mode][sl] = top(pool[0], score, 100).cpu().numpy()
        self.sc.oracle(name + "_union200", union)
        for mode, slots in pred.items():
            key = name + "_" + mode
            self.record(key, slots)
            m = self.sc.report["metrics"][key]
            if ((self.sc.raw["rank_" + key] > 0) & ~union).any():
                raise ValueError("outside union")
            m["capture"] = m["hits"] / int(union.sum()) if union.any() else None

    @torch.inference_mode()
    def execute(self, manifest_hash):
        sc = self.sc
        sc.report["registration"] = manifest_hash
        for k in (*DENSE, *GEN):
            print("start", k, time.time(), flush=True)
            if k in DENSE:
                self.dense(k)
            else:
                self.gen(k)
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        d = Dense(self.path("B2"), self.device)
        for name in FUSION:
            self.fusion(name, d)
        del d
        for a, b in PAIRS:
            sc.contrast(a + "_minus_" + b, [a], [b])
        sc.contrast("primary", [f"GB_{s}" for s in SEEDS], [f"G0_{s}" for s in SEEDS])
        with (sc.root / "private.partial").open("wb") as f:
            np.savez_compressed(f, **sc.raw)
        (sc.root / "private.partial").replace(sc.root / "private.npz")
        write(sc.root / "metrics.json", sc.report)
        write(
            sc.root / "complete.json", {p.name: file_hash(p) for p in sc.root.iterdir() if p.is_file()}
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--unlock-final-test", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = p.parse_args()
    path = a.inputs / "test_preregistration.json"
    manifest = json.loads(path.read_text(encoding="utf8"))
    sha = file_hash(path)
    validate(a.inputs, manifest)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(42)
    final = a.unlock_final_test
    if final:
        if a.device != "cuda" or not torch.cuda.is_bf16_supported():
            raise ValueError("expected BF16 CUDA")
        files = manifest.get("source_files", {})
        if "src/recsys_gr/eval/blind.py" not in files or any(
            file_hash(Path(__file__).resolve().parents[3] / k) != h for k, h in files.items()
        ):
            raise ValueError("unregistered code")
        approval = json.loads((a.inputs / "approval.json").read_text(encoding="utf8"))
        claim(a.inputs, sha, approval)
    a.out.mkdir(parents=True, exist_ok=False)
    sc = Scorecard(a.out, final, 0 if final else 32, CONTRACT["cuts"])
    if final and any(sc.report[k] != CONTRACT[k] for k in ("requests", "covered", "targets")):
        raise ValueError("changed cohort")
    Run(a.inputs, manifest, sc, a.device).execute(sha)


if __name__ == "__main__":
    main()
