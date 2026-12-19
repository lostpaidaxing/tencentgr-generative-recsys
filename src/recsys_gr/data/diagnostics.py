"""Charts, missing-only leaf sizes, and strictly censored SID support."""

import numpy as np

from .common import REPORT, SPLITS, arr, check, read, report
from .preferences import common_pairs


def chart(drift, span):
    """Standalone SVG for Markdown. Each marker represents a wall-clock bin."""
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 510" role="img" aria-labelledby="title desc">',
        '<title id="title">冻结候选库的时效性</title>',
        '<desc id="desc">按距 T1 的时间等分十段，曲线为两库请求覆盖及新目标比例。下方列出各段请求量。</desc>',
        '<rect width="960" height="510" rx="15" fill="#f7fafc"/>',
        '<g font-family="Microsoft YaHei, sans-serif" fill="#163047" font-size="14">',
        '<text x="42" y="43" font-size="23" font-weight="bold">冻结候选库覆盖率随时间变化</text>',
        f'<text x="42" y="72">V-B 与 Test · 距 T1 共 {span / 86400:.2f} 天 · 等时分成十段 · 覆盖率分母保留库外请求</text>',
    ]
    for i in range(0, 101, 20):
        y = 390 - 2.5 * i
        lines.append(
            f'<path d="M80 {y} H930" stroke="#d7e1e9"/><text x="68" y="{y + 4}" text-anchor="end">{i}%</text>'
        )
    for j, (color, label) in enumerate(
        [
            ("#1958b2", "20 万库请求覆盖率"),
            ("#007866", "50 万库请求覆盖率"),
            ("#ad4813", "训练未见目标占比"),
        ]
    ):
        x = 85 + j * 280
        lines.append(
            f'<path d="M{x} 105 h28" stroke="{color}" stroke-width="4"/><text x="{x + 38}" y="110">{label}</text>'
        )
        last, px, py = -2, 0, 0
        for row in drift:
            i, rate = row[0], row[j + 2]
            x, y = 120 + 84 * i, 390 - 250 * rate
            if last == i - 1:
                lines.append(
                    f'<path d="M{px} {py} L{x} {y}" stroke="{color}" stroke-width="3" fill="none"/>'
                )
            lines.append(
                f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"><title>第 {i + 1} 段 · {label} {rate:.2%}</title></circle>'
            )
            last, px, py = i, x, y
    lines.append('<text x="30" y="416">时段</text><text x="23" y="444">请求数</text>')
    for i, num, *_ in drift:
        x = 120 + 84 * i
        lines.append(
            f'<g text-anchor="middle"><text x="{x}" y="416">{i + 1}</text><text x="{x}" y="444">{num:,}</text></g>'
        )
    lines.append(
        '<text x="42" y="482" fill="#465c70">末段样本量较小。新目标占比按点击物品数计算，与请求覆盖率分母不同。</text></g></svg>'
    )
    return "\n".join(lines)


def diagnostics():
    info = read("events")
    drift = read("samples")["drift"]
    span = info["time"][-1] - info["cuts"][0] + 1
    (REPORT / "coverage.svg").write_text(chart(drift, span), encoding="utf8")
    out = {}
    for n in (200000, 500000):
        rows = arr(f"pairs_p95_{n}")
        spec = read("pairs_p95")[str(n)]
        sids = [arr(f"pilot_{tag}_sid_{n}") for tag in ("g0", "g3")]
        ok, levels = common_pairs(rows, arr("hist_row"), arr("rank"), *sids)
        check(np.array_equal(levels[ok, 0] == 1, levels[ok, 1] == 1), "P95 first code changed")
        missing = ~arr("has_text")[arr("catalog")[:n]]
        result = {"missing": int(missing.sum()), "missing_fraction": float(missing.mean())}
        for tag, sid in zip(("g0", "g3"), sids):
            codes = sid.astype("i4") @ np.array([65536, 256, 1], "i4")
            _, ix, counts = np.unique(codes, return_inverse=True, return_counts=True)
            result[tag] = {
                "largest_missing_only": int(np.bincount(ix[missing]).max(initial=0)),
                "largest_touching_missing": int(counts[ix[missing]].max(initial=0)),
            }
        for w in (0, 2, 3):
            subset = rows[:, 4] == w
            summary = {}
            for k, kind in enumerate(("same", "prior")):
                mask = subset & (rows[:, 5] == k)
                check(mask.sum() == spec[SPLITS[w]][kind][7], "strict counts")
                summary[kind] = {
                    "kept": int(mask.sum()),
                    "common": int((mask & ok).sum()),
                    "fine": int((mask & ok & (levels[:, 0] > 1)).sum()),
                }
            result[SPLITS[w]] = summary
        out[str(n)] = result
    report("diagnostics", out)


if __name__ == "__main__":
    diagnostics()
