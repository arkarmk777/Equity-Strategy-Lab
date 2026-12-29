"""Rebuild both README figures from the aggregate tables without market data."""

import csv
from pathlib import Path

from .strategies import BREAKOUT, INVERSE, ORIGINAL


def render(folder):
    with (folder / "scorecard.csv").open(encoding="utf-8") as file:
        values = {
            (r["strategy"], r["period"]): float(r["sharpe"])
            for r in csv.DictReader(file)
        }
    rows = [
        (BREAKOUT, "Breakout + momentum"),
        (ORIGINAL, "Original PC1"),
        (INVERSE, "Inverse PC1"),
        ("Equal weight", "Equal weight"),
        ("SPY", "Risk-scaled SPY"),
    ]
    series = [("research", "#2454a6"), ("later", "#08796c")]
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="492" viewBox="0 0 960 492" role="img" aria-labelledby="title desc">',
        '<title id="title">Annualized Sharpe ratios after trading costs</title>',
        '<desc id="desc">Breakout leads these five selected portfolios in both periods. The revised inverse PC1 allocation was chosen after reviewing later results.</desc>',
        '<rect width="960" height="492" fill="#f7f9fc" rx="16"/>',
        '<g font-family="Arial, sans-serif" fill="#152945">',
        '<text x="30" y="44" font-size="25" font-weight="700">Selected portfolios · Net Sharpe</text>',
    ]
    for i, label in enumerate(["2017–2024", "2025–Nov 2026"]):
        x = 565 + 160 * i
        parts.append(
            f'<rect x="{x}" y="30" width="16" height="16" fill="{series[i][1]}" rx="3"/>'
        )
        parts.append(f'<text x="{x + 24}" y="44" font-size="17">{label}</text>')
    for i in range(5):
        x = 262 + i * 145
        parts.append(f'<path d="M{x} 90V422" stroke="#d4deea"/>')
        parts.append(
            f'<text x="{x}" y="81" font-size="15" fill="#536680" text-anchor="middle">{i / 2:.1f}</text>'
        )
    for i, (key, label) in enumerate(rows):
        y = 103 + i * 67
        parts.append(
            f'<text x="30" y="{y + 26}" font-size="18" font-weight="600">{label}</text>'
        )
        for j, (period, color) in enumerate(series):
            value = values[key, period]
            width = 290 * value
            top = y + j * 23
            parts.append(
                f'<rect x="262" y="{top}" width="{width:.2f}" height="17" rx="3" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{272 + width:.2f}" y="{top + 15}" font-size="16" font-weight="600" fill="{color}">{value:.2f}</text>'
            )
    parts.extend(
        [
            '<path d="M30 438H930" stroke="#ccd8e6"/>',
            '<text x="30" y="469" font-size="17" fill="#435875">Inverse PC1 was selected after reviewing the later period. All five portfolios use the same risk limits.</text>',
            "</g></svg>",
        ]
    )
    (folder / "comparison.svg").write_text("\n".join(parts) + "\n", encoding="utf-8")


def render_costs(folder):
    """Draw the base-case cost sweep with the numerical break-even point."""

    def baseline(filename):
        with (folder / filename).open(encoding="utf-8") as source:
            return [
                row
                for row in csv.DictReader(source)
                if row["period"] == "research"
                and row["turnover_model"] == "target"
                and row["lag_sessions"] == "0"
            ]

    rows = baseline("execution.csv")
    cutoff = float(baseline("crossover.csv")[0]["equal_sharpe_bps"])

    def x(cost):
        return 85 + 12.8 * cost

    def y(sharpe):
        return 356 - 350 * (sharpe - 0.9)

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="448" viewBox="0 0 960 448" role="img" aria-labelledby="title desc">',
        '<title id="title">Trading costs and annualized Sharpe, 2017–2024</title>',
        f'<desc id="desc">Weekly breakout and equal weighting have the same estimated Sharpe at {cutoff:.1f} basis points per dollar traded.</desc>',
        '<rect width="960" height="448" rx="16" fill="#f6f8fc"/>',
        '<g font-family="Arial, sans-serif" fill="#152945">',
        '<text x="30" y="43" font-size="26" font-weight="700">What does higher turnover cost?</text>',
        '<text x="30" y="74" font-size="17" fill="#475c76">Annualized Sharpe  ·  2017–2024  ·  Signal-close execution</text>',
    ]
    for tick in (1, 1.1, 1.2, 1.3, 1.4, 1.5):
        v = y(tick)
        parts.extend(
            [
                f'<path d="M85 {v:.1f}H725" stroke="#d5dfea"/>',
                f'<text x="65" y="{v + 5:.1f}" font-size="16" fill="#475c76" text-anchor="end">{tick:.1f}</text>',
            ]
        )
    parts.extend(
        [
            f'<path d="M{x(cutoff):.1f} 125V356" stroke="#627690" stroke-width="1.8" stroke-dasharray="5 5"/>',
            f'<text x="{x(cutoff):.1f}" y="113" font-weight="600" font-size="17" text-anchor="middle">{cutoff:.1f} bps crossover</text>',
            '<path d="M85 356H725" stroke="#879bb0"/>',
        ]
    )
    for i in (0, 10, 20, 25, 30, 40, 50):
        parts.append(
            f'<text x="{x(i):.1f}" y="382" font-size="16" fill="#475c76" text-anchor="middle">{i}</text>'
        )
    for key, label, color in [
        (BREAKOUT, "Weekly breakout", "#2354aa"),
        ("Equal weight", "Equal weight", "#08796c"),
    ]:
        points = sorted(
            (float(r["cost_bps"]), float(r["sharpe"]))
            for r in rows
            if r["strategy"] == key
        )
        coords = " ".join(f"{x(c):.1f},{y(s):.1f}" for c, s in points)
        parts.append(
            f'<polyline points="{coords}" stroke="{color}" stroke-width="4" fill="none"/>'
        )
        for c, s in points:
            parts.append(
                f'<circle cx="{x(c):.1f}" cy="{y(s):.1f}" r="6" stroke="white" stroke-width="2" fill="{color}"/>'
            )
        last = points[-1][1]
        parts.append(
            f'<text x="744" y="{y(last) + 6:.1f}" fill="{color}" font-weight="600" font-size="18">{label}  {last:.2f}</text>'
        )
    parts.extend(
        [
            '<text x="405" y="422" font-size="18" text-anchor="middle">Cost per dollar traded (basis points)</text>',
            "</g></svg>",
        ]
    )
    (folder / "costs.svg").write_text("\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    render(Path("results"))
    render_costs(Path("results"))
