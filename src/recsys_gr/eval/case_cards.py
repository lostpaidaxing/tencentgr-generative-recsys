"""Only show cases witnessed on replay. No synthetic hits."""

from pathlib import Path

import numpy as np


def cards(data, pred, root):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    out = [
        "# 真实请求回放",
        "",
        f"窗口 {data.split}，候选库 {data.n:,}，样本 {len(data.q):,}。名次从 1 开始，— 表示未返回。",
        "",
    ]

    def rank(x):
        hit = (x[:, :, None] == data.gold[:, None, :]).any(2)
        return np.where(hit.any(1), hit.argmax(1) + 1, 0)

    a, b = rank(data.a["slots"]), rank(data.b["slots"])
    h = rank(pred["din"]) if "din" in pred else np.zeros_like(a)
    r = rank(pred["RRF"])
    ah = (a > 0) & (a <= 50)
    bh = (b > 0) & (b <= 50)
    # Prefer a promoted target. A promoted non-target is still a real ranking
    # example, and is explicitly labelled as such.
    promoted = {}
    if "din" in pred:
        for start in range(0, len(h), 512):
            sl = slice(start, start + 512)
            x = pred["din"][sl]

            def ranks(route, x=x, sl=sl):
                eq = x[:, :, None] == route["slots"][sl, None, :]
                return np.where(eq.any(2), eq.argmax(2) + 1, 0)

            da, gb = ranks(data.a), ranks(data.b)
            mask = (x >= 0) & (np.arange(1, x.shape[1] + 1) < np.minimum(da, gb))
            for i, j in zip(*np.where(mask), strict=True):
                idx = start + i
                hit = x[i, j] in data.gold[idx]
                if idx not in promoted or hit:
                    promoted[idx] = (hit, x[i, j], da[i, j], gb[i, j], j + 1)
    promote = np.zeros_like(ah)
    if promoted:
        promote[list(promoted)] = True
    categories = [
        ("仅生成路命中", bh & ~ah),
        ("仅向量路命中", ah & ~bh),
        ("双路共同候选进入精排前 50 且名次高于两条单路", promote),
        ("所有目标均在库外", (data.gold < 0).all(1)),
        ("模拟精排超时，回退 RRF", (h != r) if (h != r).any() else data.union),
    ]
    if "din" not in pred:
        out.extend(["本轮只评估单路和 RRF，未训练 DIN，跳过精排提升与超时案例。", ""])
        categories = [categories[0], categories[1], categories[3]]
    for title, mask in categories:
        out.extend([f"## {title}", "", f"符合条件的请求数为 {mask.sum():,}。", ""])
        if not mask.any():
            out.extend(["当前样本未观察到该情形。", ""])
            continue
        i = np.flatnonzero(mask)[0]
        if mask is promote:
            i = max(promoted, key=lambda k: promoted[k][0])
            hit, slot, rd, rg, rh = promoted[i]
            status = "属于本次真实点击" if hit else "未被点击，仅展示名次变化"
            out.extend(
                [
                    f"共召槽位 {slot} 在向量路排第 {rd}，生成路排第 {rg}，DIN 排第 {rh}。该广告{status}。下表列出真实目标的名次。",
                    "",
                ]
            )
        out.extend(
            [
                f"请求 end={int(data.q[i, 1])}，目标槽位 {data.gold[i][data.gold[i] >= 0].tolist()}，原始目标数 {data.lengths[i]}。",
                "",
                "| 向量路 | 生成路 | RRF | DIN |",
                "|---:|---:|---:|---:|",
                "| " + " | ".join(str(x[i]) if x[i] else "—" for x in (a, b, r, h)) + " |",
                "",
            ]
        )
    (root / "cases.md").write_text("\n".join(out), encoding="utf8")
