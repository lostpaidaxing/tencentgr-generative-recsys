"""Aggregate aligned request results and paired user-block uncertainty."""

import argparse
import json
from pathlib import Path

import numpy as np

from recsys_gr.data.common import arr

from .metrics import paired_bootstrap, retrieval


def summarize(data, pred, root):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    pop = arr("counts")[2, arr("catalog")[: data.n]]
    users = data.a["uid"]
    rates = {}
    hits = {}
    union = float(data.union.mean())
    for name, slots in pred.items():
        m, hits[name] = retrieval(slots, data.y, data.lengths, pop)
        if np.any(hits[name] & ~data.union):
            raise ValueError("hit outside natural union")
        m["capture"] = m["full_hr50"] / union if union else None
        rates[name] = m
    out = {
        "split": data.split,
        "n": data.n,
        "requests": len(users),
        "union_hr200": union,
        "binding": data.binding,
        "metrics": rates,
    }
    np.savez_compressed(root / "hits.npz", uid=users, end=data.q[:, 1], **hits)
    write(root, out, users, hits, "Dense")
    return out


def interaction(users, hits):
    """Average over matched seeds first, then resample users in the 2x2 contrast."""
    keys = {
        (g, s, m): f"B/g{g}-{s}-{m}/model"
        for g in (0, 3)
        for s in (42, 123, 2026)
        for m in ("ce-eq", "prefix")
    }
    if not all(name in hits for name in keys.values()):
        return None
    gain = {}
    for g in (0, 3):
        gain[g] = np.stack(
            [
                np.asarray(hits[keys[g, s, "prefix"]], float) - hits[keys[g, s, "ce-eq"]]
                for s in (42, 123, 2026)
            ]
        )
    by_seed = (gain[3] - gain[0]).mean(axis=1)
    return {
        **paired_bootstrap(users, gain[3].mean(0), gain[0].mean(0)),
        "seeds": [42, 123, 2026],
        "per_seed": by_seed.tolist(),
        "seed_sd": float(by_seed.std(ddof=1)),
    }


def write(root, out, users, hits, base):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    rates = out["metrics"]
    lines = [
        f"# {out['split']} 召回与融合评测",
        "",
        f"候选库 {out['n']:,}，请求 {len(users):,}。变化量相对 {base}，单位为百分点。区间按用户配对重采样 1,000 次。",
        "",
    ]
    if "union_hr200" in out:
        lines.extend(
            [f"双路并集 HR@200 为 {out['union_hr200']:.4%}。捕获率分母为并集命中的请求数。", ""]
        )
    hard = "B/g3-42-hard/model"
    prefix = "B/g3-42-prefix/model"
    if hard in hits and prefix in hits:
        rates[hard]["same_hits_as_prefix"] = bool(np.array_equal(hits[hard], hits[prefix]))
        rates[hard]["diagnostic_only"] = True
        lines.extend(["D1 同秒困难曝光没有合法替代项，hard 行仅用于与 Prefix 做一致性核验。", ""])
    lines += [
        "| 方法 | 覆盖 | HR@50 | 库内 HR@50 | Recall@50 | NDCG@10 | 捕获率 | Δ HR [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in rates.items():
        if not abs(m["full_hr50"] - m["coverage"] * m["in_catalog_hr50"]) < 1e-6:
            raise ValueError("decomposition")
        if not np.isclose(m["full_hr50"], hits[name].mean(), rtol=0, atol=1e-10):
            raise ValueError("hit vector and report disagree")
        fmt = "—"
        if name != base:
            ci = paired_bootstrap(users, hits[name], hits[base])
            m["vs_" + base] = ci
            lo, hi = ci["ci95"]
            fmt = f"{100 * ci['delta']:+.3f} [{100 * lo:+.3f}, {100 * hi:+.3f}]"
        capture = "—" if m.get("capture") is None else f"{m['capture']:.2%}"
        row = " | ".join(
            f"{m[k]:.4%}" for k in ("coverage", "full_hr50", "in_catalog_hr50", "recall50", "ndcg10")
        )
        lines.append(f"| {name} | {row} | {capture} | {fmt} |")
    if "din" in hits and "RRF" in hits:
        out["din_minus_rrf"] = paired_bootstrap(users, hits["din"], hits["RRF"])
    effect = interaction(users, hits)
    if effect:
        out["dpo_interaction"] = effect
        lo, hi = effect["ci95"]
        lines.extend(
            [
                "",
                "## 30 分钟短观察探索",
                "",
                (
                    f"G3 与 G0 的 Prefix-DPO 相对等步 CE 增益之差为 {effect['delta'] * 100:+.3f} 个百分点，"
                    f"95% 区间 [{100 * lo:+.3f}, {100 * hi:+.3f}]。"
                    f"先按请求平均三个种子再重采样用户，种子间标准差为 {100 * effect['seed_sd']:.3f} 个百分点。"
                ),
            ]
        )
    (root / "suite.json").write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf8")
    (root / "suite.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


def aggregate(paths, dest):
    metrics, hits = {}, {}
    key = None
    for path in paths:
        report = json.loads((path / "suite.json").read_text(encoding="utf8"))
        context = report["split"], report["n"], report["binding"]["catalog_hash"]
        with np.load(path / "hits.npz", allow_pickle=False) as z:
            if key is None:
                users, end, key = z["uid"], z["end"], context
            if (
                key != context
                or not np.array_equal(z["uid"], users)
                or not np.array_equal(z["end"], end)
            ):
                raise ValueError("unaligned experiments")
            for k, v in report["metrics"].items():
                name = path.parent.name + "/" + path.name + "/" + k
                if name in hits:
                    raise ValueError("duplicate experiment id")
                metrics[name] = v
                hits[name] = z[k]
    write(
        dest,
        {"split": key[0], "n": key[1], "requests": len(users), "metrics": metrics},
        users,
        hits,
        next(iter(hits)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("runs", nargs="+", type=Path)
    args = p.parse_args()
    aggregate(args.runs, args.dest)
