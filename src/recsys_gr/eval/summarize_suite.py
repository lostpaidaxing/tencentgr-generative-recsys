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
    if "phase2" in data.binding:
        exclusive = hits["Gen"] & ~hits["Dense"]
        out["gen_exclusive"] = int(exclusive.sum())
        out["paired_fusion"] = {
            name: {
                "exclusive_retained": int((exclusive & h).sum()),
                "vs_dense": clustered_delta(users, data.q[:, 1], h, hits["Dense"]),
            }
            for name, h in hits.items()
            if name not in ("Dense", "Gen")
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


def clustered_delta(
    users,
    end,
    treatment,
    control,
    *,
    denominator=None,
    control_denominator=None,
    control_users=None,
    control_end=None,
    draws=10000,
    seed=42,
):
    """Paired request numerators [seed, row] or [row]; denominators default to 1.

    Identical user sufficient statistics are exchangeable. Multinomial sampling
    over their multiplicities is exactly user resampling with replacement.
    """
    users, end = map(np.asarray, (users, end))
    if (
        users.ndim != 1
        or not len(users)
        or end.shape != users.shape
        or draws <= 0
        or len(np.unique(np.stack((users, end), 1), axis=0)) != len(users)
        or (control_users is None) != (control_end is None)
        or (
            control_users is not None
            and (not np.array_equal(users, control_users) or not np.array_equal(end, control_end))
        )
    ):
        raise ValueError("unaligned uid/end")
    a, b = (np.atleast_2d(np.asarray(x, float)) for x in (treatment, control))
    if a.shape != b.shape or a.ndim != 2 or not len(a) or a.shape[1] != len(users):
        raise ValueError("paired [seed, request] numerator arrays required")

    def denom(d):
        x = np.broadcast_to(1.0 if d is None else np.asarray(d, float), a.shape)
        if (x < 0).any() or (x.sum(1) <= 0).any():
            raise ValueError("empty denominator")
        return x

    da = denom(denominator)
    db = da if control_denominator is None else denom(control_denominator)
    for x, d in ((a, da), (b, db)):
        if not np.isfinite(x).all() or not np.isfinite(d).all() or ((d == 0) & (x != 0)).any():
            raise ValueError("invalid ratio")
    ids, inv = np.unique(users, return_inverse=True)
    simple = np.array_equal(da, db) and (da == da[0]).all()
    stats = np.stack([(a - b).mean(0), da[0]]) if simple else np.concatenate([a, da, b, db])
    totals = np.stack([np.bincount(inv, x) for x in stats], 1)
    unique, count = np.unique(totals, axis=0, return_counts=True)
    rng = np.random.default_rng(seed)
    values = []
    block = max(1, min(512, 1_000_000 // len(unique)))
    for i in range(0, draws, block):
        n = min(block, draws - i)
        if len(unique) < 4096:
            weights = rng.multinomial(len(ids), count / len(ids), size=n)
            z = weights @ unique
        else:
            picks = rng.integers(len(ids), size=(n, len(ids)))
            z = np.stack([x[picks].sum(1) for x in totals.T], 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            if simple:
                d = z[:, 0] / z[:, 1]
            else:
                x, dx, y, dy = np.split(z, 4, axis=1)
                d = (x / dx - y / dy).mean(1)
        values.extend(d[np.isfinite(d)])
    if not values:
        raise ValueError("no defined bootstrap replicate")
    ra, rb = a.sum(1) / da.sum(1), b.sum(1) / db.sum(1)
    diff = ra - rb
    return {
        "users": len(ids),
        "requests": len(users),
        "seed": seed,
        "draws": draws,
        "undefined_draws": draws - len(values),
        "treatment": ra.tolist(),
        "control": rb.tolist(),
        "delta": float(diff.mean()),
        "per_seed": diff.tolist(),
        "seed_sd": float(diff.std(ddof=1)) if len(diff) > 1 else None,
        "gains": (a * db > b * da).sum(1).tolist(),
        "losses": (a * db < b * da).sum(1).tolist(),
        "ci95": np.quantile(values, [0.025, 0.975]).tolist(),
    }


def compare_runs(treatment, control, **options):
    """Enforce uid/end alignment across every seed and arm before combining rows."""
    if not treatment or len(treatment) != len(control):
        raise ValueError("missing seed")
    first = treatment[0]
    for rows in (treatment, control):
        if len({x["seed"] for x in rows}) != len(rows):
            raise ValueError("duplicate seed")
        for a, b in zip(rows, treatment, strict=True):
            if a["seed"] != b["seed"] or any(not np.array_equal(a[k], first[k]) for k in ("uid", "end")):
                raise ValueError("seed or request mismatch")

    def columns(rows):
        return [x["value"] for x in rows], [x.get("den", np.ones(len(first["uid"]))) for x in rows]

    a, da = columns(treatment)
    b, db = columns(control)
    return {
        "seeds": [r["seed"] for r in treatment],
        **clustered_delta(
            first["uid"], first["end"], a, b, denominator=da, control_denominator=db, **options
        ),
    }


def verifier_contrasts(roots, draws=10000):
    """Combine matched seed directories without treating seeds as new requests."""
    from recsys_gr.ranker.cache import digest

    arms = {k: [] for k in ("Vb", "V0", "joint")}
    protocol = None
    for root in map(Path, roots):
        report = json.loads((root / "verification.json").read_text("utf8"))
        meta = report["source"]
        key = {
            k: meta[k]
            for k in (
                "cuts",
                "protocol",
                "pool",
                "limit_n",
                "amp",
                "sid",
                "catalog",
                "trie",
                "development",
            )
        }
        key["cohorts"] = [
            {field: meta[k][field] for field in ("request_hash", "uid_hash", "req_idx_hash", "ts_hash")}
            for k in ("va", "vb")
        ]
        if protocol is not None and key != protocol:
            raise ValueError("cohort, feature or protocol mismatch")
        protocol = key
        for name, records in arms.items():
            with np.load(root / f"{name}.npz", allow_pickle=False) as f:
                row = {k: f[k] for k in f.files}
            row["seed"] = int(row["seed"])
            if (
                str(row["split"]) != "vb"
                or not np.array_equal(row["req_idx"], row["end"])
                or any(digest(row[k]) != meta["vb"][k + "_hash"] for k in ("uid", "req_idx", "ts"))
            ):
                raise ValueError("changed V-B request identity")
            if row["seed"] != meta["seed"] or not np.isclose(
                row["value"].mean(), report["metrics"][name]["full_hr50"], rtol=0, atol=1e-12
            ):
                raise ValueError("report/seed mismatch")
            records.append(row)

    def contrast(control, metric):
        def values(name):
            return [
                {**r, "value": r[metric], "den": r[metric + "_den"]} if metric != "value" else r
                for r in arms[name]
            ]

        if metric != "value" and any(not r[metric + "_den"].sum() for r in arms[control]):
            return None
        return compare_runs(values("Vb"), values(control), draws=draws)

    comparisons = {
        name: {k: contrast(name, k) for k in ("value", "head", "mid")} for name in ("V0", "joint")
    }
    primary = comparisons["V0"]
    evidence = {}
    if (
        primary["head"] is not None
        and protocol["protocol"] == "temporal"
        and protocol["pool"] == "Cfull"
        and protocol["limit_n"] is None
    ):
        evidence = {
            "vb_v0": {**primary["value"], "head_low": primary["head"]["ci95"][0]},
            "vb_joint": comparisons["joint"]["value"]["delta"],
            "temporal_delta": primary["value"]["delta"],
        }
    return {
        "protocol": protocol,
        "vb_seen": True,
        "single_seed": len(arms["Vb"]) == 1,
        "contrasts": comparisons,
        "evidence": evidence,
    }
