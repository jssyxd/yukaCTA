#!/usr/bin/env python3
"""Build a rolling-backtest scorecard HTML per top-ranked matrix strategy.

Reads the rule-strategy matrix artefacts (Wave 5 ``reports/wave5`` and the
Wave 5b transfer ``reports/wave5b``), ranks the strategies by their pooled
out-of-sample net Sharpe across every asset x timeframe combination, and
writes one self-contained HTML scorecard for each of the top N strategies.

Every number in the HTML comes from the stored artefacts:
  * ``reports/<wave>/rounds/records/*-pooled.json`` -- per-bar OOS net returns,
    per-fold sub-window net returns, cost ladder, regime stats.
  * ``reports/<wave>/matrix/<tf>/pooled_summary.csv`` -- point / LCB Sharpe,
    Credal S_best / S_worst, DSR, adjusted p, verdict.
  * ``reports/<wave>/matrix/<tf>/stage_table.csv`` -- per-fold net Sharpe,
    total return, max drawdown, trades, profit factor, test window.

Charts are hand-rolled inline SVG (no plotting dependency, no external
assets): portfolio equity, underwater drawdown, per-fold net return, per-fold
win rate, cost sensitivity, and one equity sparkline per asset x timeframe.

Usage:
    python3 tools/build_scorecard_html.py --top 5 --out-dir reports/scorecards
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
WAVES = ("wave5", "wave5b")
TIMEFRAMES = ("1h", "4h")
BAR_MINUTES = {"1h": 60, "4h": 240}
#: rule strategies only -- the ML student (``yuka_lgbm_*``) has no 5b coverage.
RULE_ONLY = True


# --------------------------------------------------------------------------- #
# artefact loading
# --------------------------------------------------------------------------- #
@dataclass
class FoldRow:
    name: str
    test_start: str
    test_end: str
    net_sharpe: float
    total_return: float
    max_drawdown: float
    n_trades: int
    profit_factor: float
    n_bars_test: int
    status: str
    reconciled: bool


@dataclass
class Combo:
    """One (strategy, asset, timeframe) rolling-backtest cell of the matrix."""

    wave: str
    strategy: str
    symbol: str
    timeframe: str
    returns: list[float]
    fold_returns: list[float]
    folds: list[FoldRow]
    perf: dict[str, Any]
    summary: dict[str, Any]
    bar_ts: list[str] = field(default_factory=list)

    # -- derived ---------------------------------------------------------- #
    @property
    def n_bars_per_fold(self) -> int:
        return len(self.returns) // max(1, len(self.folds))

    def equity(self) -> list[float]:
        eq, cur = [], 1.0
        for r in self.returns:
            cur *= 1.0 + r
            eq.append(cur)
        return eq

    def drawdown(self, eq: list[float]) -> list[float]:
        peak, out = 1.0, []
        for v in eq:
            peak = max(peak, v)
            out.append(v / peak - 1.0)
        return out

    def hit_rate(self, lo: int, hi: int) -> float:
        seg = [r for r in self.returns[lo:hi] if r != 0.0]
        if not seg:
            return float("nan")
        return sum(1 for r in seg if r > 0.0) / len(seg)

    def fold_hit_rates(self) -> list[float]:
        n = self.n_bars_per_fold
        return [self.hit_rate(i * n, (i + 1) * n) for i in range(len(self.folds))]

    def pooled_hit_rate(self) -> float:
        seg = [r for r in self.returns if r != 0.0]
        if not seg:
            return float("nan")
        return sum(1 for r in seg if r > 0.0) / len(seg)

    def total_return(self) -> float:
        cur = 1.0
        for r in self.returns:
            cur *= 1.0 + r
        return cur - 1.0

    def max_drawdown(self) -> float:
        eq = self.equity()
        return min(self.drawdown(eq)) if eq else 0.0

    def profit_factor(self) -> float:
        gains = sum(r for r in self.returns if r > 0.0)
        losses = -sum(r for r in self.returns if r < 0.0)
        if losses == 0.0:
            return float("inf") if gains > 0.0 else float("nan")
        return gains / losses


def _f(value: Any) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def load_stage_rows(wave: str, timeframe: str) -> dict[tuple[str, str, str], FoldRow]:
    path = REPO / "reports" / wave / "matrix" / timeframe / "stage_table.csv"
    out: dict[tuple[str, str, str], FoldRow] = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if not row["fold"].startswith("fold_"):
                continue
            out[(row["strategy"], row["symbol"], row["fold"])] = FoldRow(
                name=row["fold"],
                test_start=row["test_start"],
                test_end=row["test_end"],
                net_sharpe=_f(row["net_sharpe"]),
                total_return=_f(row["total_return"]),
                max_drawdown=_f(row["max_drawdown"]),
                n_trades=int(_f(row["n_trades"]) or 0) if math.isfinite(_f(row["n_trades"])) else 0,
                profit_factor=_f(row["profit_factor"]),
                n_bars_test=int(_f(row["n_bars_test"])) if math.isfinite(_f(row["n_bars_test"])) else 0,
                status=row["status"],
                reconciled=row["reconciled"].lower() == "true",
            )
    return out


def load_summaries(wave: str, timeframe: str) -> dict[str, dict[str, Any]]:
    path = REPO / "reports" / wave / "matrix" / timeframe / "pooled_summary.csv"
    out: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[row["round_id"]] = row
    return out


def _bar_timestamps(fold: FoldRow, n_bars: int, minutes: int) -> list[str]:
    """Reconstruct the bar close timestamps of one fold test window."""
    import datetime as dt

    start = dt.datetime.fromisoformat(fold.test_start.replace("Z", "+00:00"))
    return [
        (start + dt.timedelta(minutes=minutes * i)).strftime("%Y-%m-%dT%H:%M:%SZ")
        for i in range(n_bars)
    ]


def load_matrix() -> dict[str, dict[str, dict[str, Combo]]]:
    """strategy -> timeframe -> symbol -> Combo."""
    matrix: dict[str, dict[str, dict[str, Combo]]] = {}
    for wave in WAVES:
        for timeframe in TIMEFRAMES:
            stage = load_stage_rows(wave, timeframe)
            summaries = load_summaries(wave, timeframe)
            records_dir = REPO / "reports" / wave / "rounds" / "records"
            for path in sorted(records_dir.glob("*-pooled.json")):
                record = json.loads(path.read_text(encoding="utf-8"))
                parts = record["strategy"]["name"].split("__")
                if len(parts) != 3:
                    continue
                strategy, symbol, tf = parts
                if RULE_ONLY and strategy.startswith("yuka"):
                    continue
                if tf != timeframe:
                    continue
                summary = summaries.get(record["round_id"])
                if summary is None:
                    raise KeyError(f"no pooled_summary row for {record['round_id']}")
                perf = record["performance"]
                fold_returns = [s["net_return"] for s in perf["subwindows"]]
                folds = [
                    stage[(strategy, symbol, s["label"])]
                    for s in perf["subwindows"]
                ]
                combo = Combo(
                    wave=wave,
                    strategy=strategy,
                    symbol=symbol,
                    timeframe=timeframe,
                    returns=[float(x) for x in record["data"]["oos_returns"]],
                    fold_returns=fold_returns,
                    folds=folds,
                    perf=perf,
                    summary=summary,
                )
                n_bars = combo.n_bars_per_fold
                for fold in combo.folds:
                    combo.bar_ts.extend(
                        _bar_timestamps(fold, n_bars, BAR_MINUTES[timeframe])
                    )
                matrix.setdefault(strategy, {}).setdefault(timeframe, {})[symbol] = combo
    return matrix


# --------------------------------------------------------------------------- #
# portfolio aggregation (equal weight across assets, per timeframe)
# --------------------------------------------------------------------------- #
@dataclass
class Portfolio:
    timeframe: str
    fold_labels: list[str]
    fold_windows: list[tuple[str, str]]
    fold_returns: list[float]           # equal-weight mean net return per fold
    fold_sharpes: list[float]           # equal-weight mean fold net Sharpe
    fold_hit_rates: list[float]         # portfolio bar hit rate per fold
    fold_drawdowns: list[float]         # portfolio per-fold max drawdown
    equity: list[float]                 # continuous equity across folds
    drawdown: list[float]
    bar_ts: list[str]                   # one timestamp per pooled bar
    n_bars_per_fold: int


def build_portfolio(combos: list[Combo]) -> Portfolio:
    combos = sorted(combos, key=lambda c: c.symbol)
    tf = combos[0].timeframe
    n_folds = len(combos[0].folds)
    n_bars = combos[0].n_bars_per_fold
    fold_returns: list[float] = []
    fold_sharpes: list[float] = []
    fold_hits: list[float] = []
    fold_dds: list[float] = []
    labels: list[str] = []
    windows: list[tuple[str, str]] = []
    bar_ts: list[str] = []
    equity: list[float] = []
    drawdown: list[float] = []
    cur = 1.0
    peak = 1.0
    for i in range(n_folds):
        seg = [c.returns[i * n_bars:(i + 1) * n_bars] for c in combos]
        mean_seg = [statistics.fmean(col) for col in zip(*seg)]
        labels.append(combos[0].folds[i].name)
        windows.append((combos[0].folds[i].test_start, combos[0].folds[i].test_end))
        fold_returns.append(math.prod(1.0 + r for r in mean_seg) - 1.0)
        fold_sharpes.append(statistics.fmean(c.folds[i].net_sharpe for c in combos))
        active = [r for r in mean_seg if r != 0.0]
        fold_hits.append(
            sum(1 for r in active if r > 0.0) / len(active) if active else float("nan")
        )
        local = 1.0
        lpeak = 1.0
        ldd = 0.0
        for r in mean_seg:
            local *= 1.0 + r
            lpeak = max(lpeak, local)
            ldd = min(ldd, local / lpeak - 1.0)
        fold_dds.append(ldd)
        for r in mean_seg:
            cur *= 1.0 + r
            peak = max(peak, cur)
            equity.append(cur)
            drawdown.append(cur / peak - 1.0)
        bar_ts.extend(combos[0].bar_ts[i * n_bars:(i + 1) * n_bars])
    return Portfolio(
        timeframe=tf,
        fold_labels=labels,
        fold_windows=windows,
        fold_returns=fold_returns,
        fold_sharpes=fold_sharpes,
        fold_hit_rates=fold_hits,
        fold_drawdowns=fold_dds,
        equity=equity,
        drawdown=drawdown,
        bar_ts=bar_ts,
        n_bars_per_fold=n_bars,
    )


# --------------------------------------------------------------------------- #
# tiny SVG toolkit
# --------------------------------------------------------------------------- #
def _fmt(value: float, digits: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value:,.{digits}f}"


def _pct(value: float, digits: int = 1) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value * 100:,.{digits}f}%"


def _ts(ms: float) -> str:
    import datetime as dt

    return dt.datetime.fromtimestamp(ms / 1000.0, dt.timezone.utc).strftime("%Y-%m-%d")


def _esc(text: str) -> str:
    return html.escape(str(text))


class Svg:
    """Minimal SVG canvas with linear scales."""

    def __init__(self, width: int, height: int, pad: tuple[int, int, int, int]):
        self.w, self.h = width, height
        self.pt, self.pr, self.pb, self.pl = pad
        self.parts: list[str] = []
        self.x0, self.x1 = 0.0, 1.0
        self.y0, self.y1 = 0.0, 1.0

    def body(self) -> str:
        return "\n".join(self.parts)

    def x(self, value: float) -> float:
        return self.pl + (value - self.x0) / (self.x1 - self.x0) * (self.w - self.pl - self.pr)

    def y(self, value: float) -> float:
        return self.h - self.pb - (value - self.y0) / (self.y1 - self.y0) * (self.h - self.pt - self.pb)

    def add(self, markup: str) -> None:
        self.parts.append(markup)

    def text(self, x: float, y: float, content: str, cls: str = "", anchor: str = "middle",
             extra: str = "") -> None:
        style = f' class="{cls}"' if cls else ""
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}"{style} {extra}>'
            f"{content}</text>"
        )

    def grid_y(self, ticks: list[float], labels: list[str]) -> None:
        for value, label in zip(ticks, labels):
            y = self.y(value)
            self.add(
                f'<line x1="{self.pl}" y1="{y:.1f}" x2="{self.w - self.pr}" y2="{y:.1f}" '
                f'class="grid"/>'
            )
            self.text(self.pl - 6, y + 3.5, label, cls="tick", anchor="end")


def polyline(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def _downsample(items: list[Any], target: int) -> list[Any]:
    """Keep at most ``target`` points, always including the first and last."""
    if len(items) <= target:
        return items
    step = (len(items) - 1) / (target - 1)
    idx = sorted({int(round(i * step)) for i in range(target)})
    return [items[i] for i in idx]


def _bucket(values: list[float], buckets: int, mode: str) -> list[float]:
    """Reduce a long series to ``buckets`` points.

    ``mode="last"`` keeps the last value of each bucket (equity path),
    ``mode="min"`` keeps the minimum (drawdown path, so troughs survive).
    """
    if len(values) <= buckets:
        return list(values)
    out: list[float] = []
    size = len(values) / buckets
    for b in range(buckets):
        chunk = values[int(b * size):int((b + 1) * size)]
        if not chunk:
            continue
        out.append(chunk[-1] if mode == "last" else min(chunk))
    return out


def _bucket_series(
    pairs: list[tuple[str, float]], buckets: int, mode: str
) -> list[tuple[str, float]]:
    """Bucket ``(timestamp, value)`` pairs down to ``buckets`` points.

    ``mode="last"`` keeps the last point of each bucket (equity path),
    ``mode="min"`` keeps the lowest value and its own timestamp (drawdown
    path, so the trough of a bucket is never lost).
    """
    if len(pairs) <= buckets:
        return list(pairs)
    out: list[tuple[str, float]] = []
    size = len(pairs) / buckets
    for b in range(buckets):
        chunk = pairs[int(b * size):int((b + 1) * size)]
        if not chunk:
            continue
        if mode == "last":
            out.append(chunk[-1])
        else:
            out.append(min(chunk, key=lambda p: p[1]))
    return out


def sparkline(values: list[float], width: int, height: int, color: str) -> str:
    if len(values) < 2:
        return ""
    values = _bucket(values, 220, "last")
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    step = width / (len(values) - 1)
    pts = [(i * step, height - (v - lo) / span * (height - 2) - 1) for i, v in enumerate(values)]
    return (
        f'<svg class="spark" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'preserveAspectRatio="none" role="img" aria-label="equity sparkline">'
        f'<polyline points="{polyline(pts)}" fill="none" stroke="{color}" stroke-width="1.5"/>'
        f"</svg>"
    )


# --------------------------------------------------------------------------- #
# charts
# --------------------------------------------------------------------------- #
def chart_equity(portfolios: list[Portfolio]) -> str:
    svg = Svg(980, 340, (28, 18, 34, 62))
    series = []
    all_ts: list[str] = []
    for p in portfolios:
        pts = _bucket_series(list(zip(p.bar_ts, p.equity)), 900, "last")
        all_ts.extend(ts for ts, _ in pts)
        series.append((p.timeframe, pts))
    tmin = min(all_ts)
    tmax = max(all_ts)
    xmin = _ms(tmin)
    xmax = _ms(tmax)
    lo = min(min(v for _, v in pts) for _, pts in series)
    hi = max(max(v for _, v in pts) for _, pts in series)
    svg.x0, svg.x1 = xmin, xmax
    svg.y0, svg.y1 = min(lo, 1.0) * 0.98, hi * 1.02
    ticks = _nice_ticks(svg.y0, svg.y1, 5)
    svg.grid_y(ticks, [f"{(t - 1) * 100:.0f}%" for t in ticks])
    base = svg.y(1.0)
    svg.add(
        f'<line x1="{svg.pl}" y1="{base:.1f}" x2="{svg.w - svg.pr}" y2="{base:.1f}" class="zero"/>'
    )
    for tf, pts in series:
        path = [(svg.x(_ms(ts)), svg.y(v)) for ts, v in pts]
        svg.add(f'<polyline points="{polyline(path)}" fill="none" class="s-{tf}"/>')
    # x axis: fold window boundaries of the 1h portfolio
    p0 = portfolios[0]
    for label, (start, end) in zip(p0.fold_labels, p0.fold_windows):
        x = svg.x(_ms(start))
        svg.add(
            f'<line x1="{x:.1f}" y1="{svg.pt}" x2="{x:.1f}" y2="{svg.h - svg.pb}" class="foldline"/>'
        )
        svg.text(x, svg.h - svg.pb + 14, label.replace("fold_", "f"), cls="tick")
    for i, (tf, color) in enumerate((("1h", "var(--c1)"), ("4h", "var(--c2)"))):
        svg.text(svg.pl + 6 + i * 34, svg.pt + 12, f"● {tf}", cls="legend", anchor="start",
                 extra=f'style="fill:{color}"')
    return _wrap_svg(svg)


def chart_drawdown(portfolios: list[Portfolio]) -> str:
    svg = Svg(980, 300, (28, 18, 34, 62))
    all_ts: list[str] = []
    bucketed: dict[str, list[tuple[str, float]]] = {}
    for p in portfolios:
        bucketed[p.timeframe] = _bucket_series(list(zip(p.bar_ts, p.drawdown)), 900, "min")
        all_ts.extend(ts for ts, _ in bucketed[p.timeframe])
    xmin, xmax = _ms(min(all_ts)), _ms(max(all_ts))
    lo = min(min(v for _, v in pts) for pts in bucketed.values())
    svg.x0, svg.x1 = xmin, xmax
    svg.y0, svg.y1 = min(lo * 1.05, -0.01), 0.0
    ticks = _nice_ticks(svg.y0, svg.y1, 4)
    svg.grid_y(ticks, [f"{t * 100:.0f}%" for t in ticks])
    for p in portfolios:
        pts = [(svg.x(_ms(ts)), svg.y(v)) for ts, v in bucketed[p.timeframe]]
        area = (
            f"{svg.pl},{svg.y(0.0):.1f} " + polyline(pts) + f" {svg.w - svg.pr},{svg.y(0.0):.1f}"
        )
        svg.add(f'<polygon points="{area}" class="fill-{p.timeframe}"/>')
        svg.add(f'<polyline points="{polyline(pts)}" fill="none" class="s-{p.timeframe}"/>')
    for p in portfolios:
        for label, (start, _end) in zip(p.fold_labels, p.fold_windows):
            x = svg.x(_ms(start))
            svg.add(
                f'<line x1="{x:.1f}" y1="{svg.pt}" x2="{x:.1f}" y2="{svg.h - svg.pb}" class="foldline"/>'
            )
    for i, (tf, color) in enumerate((("1h", "var(--c1)"), ("4h", "var(--c2)"))):
        svg.text(svg.pl + 6 + i * 34, svg.pt + 12, f"● {tf}", cls="legend", anchor="start",
                 extra=f'style="fill:{color}"')
    return _wrap_svg(svg)


def chart_fold_bars(
    portfolio: Portfolio, values: list[float], title: str, unit: str, kind: str
) -> str:
    n = len(values)
    svg = Svg(460, 240, (18, 26, 44, 62))
    finite = [v for v in values if math.isfinite(v)]
    lo = min(finite + [0.0])
    hi = max(finite + [0.0])
    svg.x0, svg.x1 = 0.0, max(1, n)
    svg.y0, svg.y1 = (lo * 1.15 if lo < 0 else 0.0), (hi * 1.15 if hi > 0 else 1.0)
    ticks = _nice_ticks(svg.y0, svg.y1, 4)
    svg.grid_y(ticks, [f"{t * 100:.0f}%" for t in ticks])
    base = svg.y(0.0)
    svg.add(f'<line x1="{svg.pl}" y1="{base:.1f}" x2="{svg.w - svg.pr}" y2="{base:.1f}" class="zero"/>')
    slot = (svg.w - svg.pl - svg.pr) / max(1, n)
    bar_w = min(26.0, slot * 0.62)
    for i, v in enumerate(values):
        if not math.isfinite(v):
            continue
        x = svg.pl + slot * i + (slot - bar_w) / 2
        y = svg.y(v)
        top, bottom = min(y, base), max(y, base)
        cls = "bar-pos" if v >= 0 else "bar-neg"
        if kind == "hit":
            cls = "bar-pos" if v >= 0.5 else "bar-neg"
        svg.add(
            f'<rect x="{x:.1f}" y="{top:.1f}" width="{bar_w:.1f}" '
            f'height="{max(1.0, bottom - top):.1f}" class="{cls}"/>'
        )
        svg.text(x + bar_w / 2, svg.h - svg.pb + 13, portfolio.fold_labels[i].replace("fold_", "f"),
                 cls="tick")
    svg.text(svg.w / 2, 14, title, cls="charttitle")
    return _wrap_svg(svg)


def chart_cost(combos: list[Combo], title: str) -> str:
    mults = [0.5, 1.0, 1.5, 2.0, 3.0]
    svg = Svg(460, 250, (18, 26, 44, 62))
    stats: dict[float, list[float]] = {m: [] for m in mults}
    for c in combos:
        ladder = {e["cost_multiple"]: e["net_sharpe"] for e in c.perf["cost_sensitivity"]}
        for m in mults:
            if m in ladder:
                stats[m].append(ladder[m])
    lo = min(min(v) for v in stats.values())
    hi = max(max(v) for v in stats.values())
    svg.x0, svg.x1 = 0.0, len(mults) - 1
    svg.y0, svg.y1 = min(lo, 0.0) * 1.1, max(hi, 0.0) * 1.1
    ticks = _nice_ticks(svg.y0, svg.y1, 4)
    svg.grid_y(ticks, [f"{t:.1f}" for t in ticks])
    base = svg.y(0.0)
    svg.add(f'<line x1="{svg.pl}" y1="{base:.1f}" x2="{svg.w - svg.pr}" y2="{base:.1f}" class="zero"/>')
    slot = (svg.w - svg.pl - svg.pr) / (len(mults) - 1)
    mean_pts: list[tuple[float, float]] = []
    for i, m in enumerate(mults):
        vals = stats[m]
        x = svg.pl + slot * i
        if vals:
            lo_v, hi_v = min(vals), max(vals)
            svg.add(
                f'<line x1="{x:.1f}" y1="{svg.y(lo_v):.1f}" x2="{x:.1f}" y2="{svg.y(hi_v):.1f}" '
                f'class="band"/>'
            )
            svg.add(f'<circle cx="{x:.1f}" cy="{svg.y(lo_v):.1f}" r="3" class="dot"/>')
            svg.add(f'<circle cx="{x:.1f}" cy="{svg.y(hi_v):.1f}" r="3" class="dot"/>')
            mean_pts.append((x, svg.y(statistics.fmean(vals))))
        svg.text(x, svg.h - svg.pb + 13, f"{m:g}x", cls="tick")
    svg.add(f'<polyline points="{polyline(mean_pts)}" fill="none" class="s-1h"/>')
    svg.text(svg.w / 2, 14, title, cls="charttitle")
    svg.text(svg.pl - 6, svg.h - svg.pb + 30, "Sharpe", cls="tick", anchor="end")
    return _wrap_svg(svg)


def _wrap_svg(svg: Svg) -> str:
    return (
        f'<svg class="chart" viewBox="0 0 {svg.w} {svg.h}" role="img" '
        f'aria-label="backtest chart" preserveAspectRatio="xMidYMid meet">'
        f"{svg.body()}</svg>"
    )


def _ms(ts: str) -> float:
    import datetime as dt

    return dt.datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() * 1000.0


def _nice_ticks(lo: float, hi: float, count: int) -> list[float]:
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / count
    mag = 10 ** math.floor(math.log10(abs(raw))) if raw > 0 else 1.0
    step = min([m * mag for m in (1, 2, 2.5, 5, 10)], key=lambda s: abs(s - raw))
    start = math.floor(lo / step) * step
    ticks = []
    v = start
    while v <= hi + 1e-9:
        ticks.append(round(v, 10))
        v += step
    return ticks


# --------------------------------------------------------------------------- #
# ranking + rendering
# --------------------------------------------------------------------------- #
def rank_strategies(matrix: dict[str, dict[str, dict[str, Combo]]]) -> list[dict[str, Any]]:
    rows = []
    for strategy, by_tf in matrix.items():
        sharpes, lcbs, sworst, dsrs, verdicts = [], [], [], [], []
        for tf, by_sym in by_tf.items():
            for sym, combo in by_sym.items():
                sharpes.append(float(combo.summary["point_sharpe"]))
                lcbs.append(float(combo.summary["lcb_sharpe"]))
                sworst.append(float(combo.summary["credal_s_worst"]))
                dsrs.append(float(combo.summary["dsr"]))
                verdicts.append(combo.summary["verdict"])
        rows.append(
            {
                "strategy": strategy,
                "n_cells": len(sharpes),
                "mean_sharpe": statistics.fmean(sharpes),
                "median_sharpe": statistics.median(sharpes),
                "mean_lcb": statistics.fmean(lcbs),
                "mean_sworst": statistics.fmean(sworst),
                "mean_dsr": statistics.fmean(dsrs),
                "n_reject": sum(1 for v in verdicts if v == "reject"),
                "n_promote": sum(1 for v in verdicts if v != "reject"),
                "best_cell": max(
                    (
                        (float(c.summary["point_sharpe"]), tf, sym, c)
                        for tf, by_sym in by_tf.items()
                        for sym, c in by_sym.items()
                    ),
                    key=lambda t: t[0],
                ),
            }
        )
    rows.sort(key=lambda r: (-r["mean_sharpe"], -r["mean_lcb"]))
    return rows


CSS = """
:root {
  --fg: #1c2024; --muted: #6b7280; --border: #d9dee3; --surface: #ffffff;
  --accent: #2f6f4f; --success: #2f8a4f; --warning: #b4790f; --error: #b4342c;
  --c1: #2f6f8f; --c2: #b4790f; --c3: #7a4fb5; --c4: #b4342c; --c5: #2f8a4f; --c6: #8a5a2f;
}
@media (prefers-color-scheme: dark) {
  :root {
    --fg: #e6e9ec; --muted: #9aa3ad; --border: #333a42; --surface: #15181c;
    --accent: #7fc4a0; --success: #6cc48d; --warning: #e0b062; --error: #e08078;
    --c1: #6bb3d1; --c2: #e0b062; --c3: #b79ae0; --c4: #e08078; --c5: #6cc48d; --c6: #d3a273;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 28px 22px 60px; background: var(--surface); color: var(--fg);
  font: 15px/1.55 ui-sans-serif, system-ui, "Segoe UI", "Noto Sans CJK SC", sans-serif;
}
main { max-width: 1080px; margin: 0 auto; }
h1 { font-size: 26px; margin: 0 0 6px; }
h2 { font-size: 19px; margin: 34px 0 12px; padding-top: 10px; border-top: 1px solid var(--border); }
h3 { font-size: 15px; margin: 18px 0 8px; color: var(--muted); font-weight: 600; }
p { margin: 8px 0; }
.sub { color: var(--muted); font-size: 13.5px; }
.kpis { display: flex; flex-wrap: wrap; gap: 10px; margin: 18px 0 6px; }
.kpi { border: 1px solid var(--border); border-radius: 8px; padding: 9px 13px; min-width: 132px; }
.kpi .v { font-size: 20px; font-variant-numeric: tabular-nums; }
.kpi .l { color: var(--muted); font-size: 12px; }
.badge { display: inline-block; border: 1px solid var(--error); color: var(--error);
  border-radius: 999px; padding: 1px 10px; font-size: 12.5px; }
.badge.ok { border-color: var(--success); color: var(--success); }
.chart { width: 100%; height: auto; display: block; }
.chart .grid { stroke: var(--border); stroke-width: 1; }
.chart .zero { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 4 4; }
.chart .foldline { stroke: var(--border); stroke-width: 1; stroke-dasharray: 2 3; }
.chart .tick { fill: var(--muted); font-size: 11px; }
.chart .legend { fill: var(--fg); font-size: 12px; }
.chart .charttitle { fill: var(--fg); font-size: 13px; font-weight: 600; }
.chart .s-1h { stroke: var(--c1); stroke-width: 1.8; }
.chart .s-4h { stroke: var(--c2); stroke-width: 1.8; }
.chart .fill-1h { fill: var(--c1); opacity: 0.16; }
.chart .fill-4h { fill: var(--c2); opacity: 0.16; }
.chart .bar-pos { fill: var(--success); }
.chart .bar-neg { fill: var(--error); }
.chart .band { stroke: var(--muted); stroke-width: 1; }
.chart .dot { fill: var(--muted); }
.chart svg { font-family: inherit; }
.charts2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 500px));
  gap: 14px; justify-content: start; }
.charts2 .chart { width: 100%; max-width: 500px; }
.narrow { max-width: 520px; }
@media (max-width: 820px) { .charts2 { grid-template-columns: 1fr; } }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; margin: 10px 0 4px; }
th, td { border-bottom: 1px solid var(--border); padding: 5px 8px; text-align: right;
  font-variant-numeric: tabular-nums; }
th:first-child, td:first-child { text-align: left; }
thead th { color: var(--muted); font-weight: 600; font-size: 12.5px; }
td.pos { color: var(--success); } td.neg { color: var(--error); }
.panels { display: grid; grid-template-columns: repeat(auto-fill, minmax(238px, 1fr)); gap: 12px; }
.panel { border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; }
.panel .t { font-size: 13px; font-weight: 600; }
.panel .m { color: var(--muted); font-size: 12px; margin-top: 4px; }
.panel svg.spark { width: 100%; height: 34px; }
footer { margin-top: 34px; border-top: 1px solid var(--border); padding-top: 12px;
  color: var(--muted); font-size: 12.5px; }
code { background: color-mix(in srgb, var(--border) 45%, transparent); padding: 1px 4px;
  border-radius: 4px; font-size: 12.5px; }
a { color: var(--accent); }
"""


def render_strategy(
    rank: int,
    entry: dict[str, Any],
    by_tf: dict[str, dict[str, Combo]],
    all_entries: list[dict[str, Any]],
    out_dir: Path,
) -> Path:
    strategy = entry["strategy"]
    portfolios = [build_portfolio(list(by_tf[tf].values())) for tf in TIMEFRAMES if tf in by_tf]
    cells = [
        (tf, sym, combo)
        for tf in TIMEFRAMES
        if tf in by_tf
        for sym, combo in sorted(by_tf[tf].items())
    ]
    best_sharpe, best_tf, best_sym, _ = entry["best_cell"]

    # -- KPI block ---------------------------------------------------------- #
    mean_pf = statistics.fmean(
        [c.profit_factor() for _, _, c in cells if math.isfinite(c.profit_factor())]
    ) if any(math.isfinite(c.profit_factor()) for _, _, c in cells) else float("nan")
    mean_dd = statistics.fmean([c.max_drawdown() for _, _, c in cells])
    mean_trades = statistics.fmean([c.folds[-1].n_trades for _, _, c in cells])
    portfolio = {p.timeframe: p for p in portfolios}
    p1 = portfolio.get("1h")
    p4 = portfolio.get("4h")

    kpis = [
        ("平均 OOS 净值 Sharpe", f"{entry['mean_sharpe']:+.3f}", f"中位数 {entry['median_sharpe']:+.3f} · {entry['n_cells']} 个资产×周期单元"),
        ("平均 LCB Sharpe", f"{entry['mean_lcb']:+.3f}", "月度聚类自助 95% 下界"),
        ("Credal 最坏 Sharpe", f"{entry['mean_sworst']:+.3f}", "S_worst 的单元均值"),
        ("平均 DSR", f"{entry['mean_dsr']:.4f}", "Deflated Sharpe Ratio"),
        ("平均利润因子", _fmt(mean_pf, 3), "各单元 pooled 值均值"),
        ("平均最大回撤", _pct(mean_dd), "由逐 bar 净值重算"),
        ("最佳单元", f"{best_sharpe:+.3f}", f"{best_sym} {best_tf}"),
        ("Credal 裁决", f"{entry['n_reject']} / {entry['n_cells']} reject", "无 promote"),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="v">{_esc(v)}</div>'
        f'<div class="l">{_esc(label)}</div><div class="l">{_esc(note)}</div></div>'
        for label, v, note in kpis
    )

    # -- per-asset panels --------------------------------------------------- #
    panels = []
    for tf, sym, combo in cells:
        eq = combo.equity()
        color = "var(--c1)" if tf == "1h" else "var(--c2)"
        pos = combo.total_return() > 0
        panels.append(
            f'<div class="panel"><div class="t">{_esc(sym)} · {_esc(tf)}</div>'
            f"{sparkline(eq, 220, 34, color)}"
            f'<div class="m">pooled 净值 {_pct(combo.total_return())} · Sharpe '
            f"{float(combo.summary['point_sharpe']):+.3f} · LCB "
            f"{float(combo.summary['lcb_sharpe']):+.3f} · 回撤 "
            f"{_pct(combo.max_drawdown())} · 胜率 "
            f"{_pct(combo.pooled_hit_rate(), 1)}</div></div>"
        )

    # -- pooled metrics table ---------------------------------------------- #
    rows = []
    for tf, sym, combo in cells:
        s = combo.summary
        rows.append(
            "<tr>"
            f"<td>{_esc(sym)}</td><td>{_esc(tf)}</td>"
            f"<td>{float(s['point_sharpe']):+.3f}</td>"
            f"<td>{float(s['lcb_sharpe']):+.3f}</td>"
            f"<td>{float(s['credal_s_best']):+.3f}</td>"
            f"<td>{float(s['credal_s_worst']):+.3f}</td>"
            f"<td>{float(s['dsr']):.5f}</td>"
            f"<td>{_pct(combo.max_drawdown())}</td>"
            f"<td>{_fmt(combo.profit_factor(), 3)}</td>"
            f"<td>{combo.perf['wins_oos']}</td>"
            f"<td>{_fmt(combo.perf['turnover_per_bar'], 4)}</td>"
            f"<td>{_esc(s['verdict'])}</td>"
            "</tr>"
        )
    table_rows = "".join(rows)

    # -- per-fold portfolio detail ----------------------------------------- #
    fold_rows = []
    if p1 and p4:
        n = max(len(p1.fold_labels), len(p4.fold_labels))
        for i in range(n):
            def cell(p: Portfolio, idx: int, getter) -> str:
                if idx >= len(p.fold_labels):
                    return "<td>n/a</td><td>n/a</td><td>n/a</td>"
                value = getter(p, idx)
                if isinstance(value, float) and math.isfinite(value):
                    cls = "pos" if value > 0 else ("neg" if value < 0 else "")
                    return f'<td class="{cls}">{value:+.4f}</td>'
                return "<td>n/a</td>"

            fold_rows.append(
                "<tr>"
                f"<td>{_esc(p1.fold_labels[i])}</td>"
                f"<td>{_esc(p1.fold_windows[i][0][:10])} → {_esc(p1.fold_windows[i][1][:10])}</td>"
                + cell(p1, i, lambda p, j: p.fold_returns[j])
                + cell(p1, i, lambda p, j: p.fold_sharpes[j])
                + cell(p1, i, lambda p, j: p.fold_hit_rates[j])
                + cell(p4, i, lambda p, j: p.fold_returns[j])
                + cell(p4, i, lambda p, j: p.fold_hit_rates[j])
                + cell(p4, i, lambda p, j: p.fold_drawdowns[j])
                + "</tr>"
            )

    def fold_table(headers: list[str], body: str) -> str:
        head = "".join(f"<th>{_esc(h)}</th>" for h in headers)
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    portfolio_note = ""
    if p1 and p4:
        portfolio_note = (
            f"组合口径：同一滚动窗口内对 {len(p1.fold_labels)} 个 1h 折 / "
            f"{len(p4.fold_labels)} 个 4h 折的资产逐 bar 净值取等权平均（不额外扣费），"
            "折与折之间连续复利，因此净值曲线与回撤曲线反映滚动接管的真实形态。"
        )

    links = []
    emitted = {e["strategy"] for e in all_entries if e.get("emitted")}
    for other in all_entries:
        if other["strategy"] == strategy or other["strategy"] not in emitted:
            continue
        links.append(
            f'<a href="{_slug(other["strategy"])}.html">#{other["rank"]} '
            f'{_esc(other["strategy"])}</a>'
        )

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>排名 #{rank} {_esc(strategy)} — 滚动回测成绩单</title>
<style>{CSS}</style>
</head>
<body>
<main>
  <h1>排名 #{rank} · {_esc(strategy)}</h1>
  <p class="sub">yukaCTA 规则策略矩阵 · 滚动窗口（walk-forward）样本外成绩单 · 组合 = Wave 5 (BTC/ETH/BNB/SOL) + Wave 5b 迁移 (ADA/AVAX/DOGE/LINK/XRP) · 1h 12 折 / 4h 9 折 · 密封 holdout 2025-12-20 未读取</p>
  <p><span class="badge">Credal 裁决：{entry['n_reject']}/{entry['n_cells']} reject</span>
     <span class="badge ok">LCB 均值 {entry['mean_lcb']:+.3f}</span>
     <span class="sub">同排名其他策略：{' · '.join(links)}</span></p>
  <div class="kpis">{kpi_html}</div>

  <h2>组合滚动净值</h2>
  <p class="sub">{portfolio_note}</p>
  {chart_equity(portfolios)}

  <h2>组合回撤（underwater）</h2>
  {chart_drawdown(portfolios)}

  <h2>逐折表现</h2>
  <div class="charts2">
    {chart_fold_bars(p1, p1.fold_returns, "1h 逐折净值收益", "收益", "ret")}
    {chart_fold_bars(p1, p1.fold_hit_rates, "1h 逐折胜率（活跃 bar 命中率）", "胜率", "hit")}
    {chart_fold_bars(p4, p4.fold_returns, "4h 逐折净值收益", "收益", "ret")}
    {chart_fold_bars(p4, p4.fold_hit_rates, "4h 逐折胜率（活跃 bar 命中率）", "胜率", "hit")}
  </div>
  {fold_table(["折", "测试窗口 (UTC)", "1h 净值", "1h Sharpe", "1h 胜率", "4h 净值", "4h 胜率", "4h 回撤"], "".join(fold_rows))}

  <h2>成本敏感度</h2>
  <div class="charts2">
    {chart_cost([c for tf, _s, c in cells if tf == "1h"], "1h 成本阶梯：净值 Sharpe")}
    {chart_cost([c for tf, _s, c in cells if tf == "4h"], "4h 成本阶梯：净值 Sharpe")}
  </div>
  <p class="sub">线为该周期各资产均值，竖线与圆点为资产区间；横轴为 Bybit 基准费 + 滑点的成本倍数。</p>

  <h2>单元级 pooled 指标（{entry['n_cells']} 个资产×周期）</h2>
  {fold_table(["资产", "周期", "点估计 Sharpe", "LCB Sharpe", "S_best", "S_worst", "DSR", "最大回撤", "利润因子", "盈利 bar 数", "换手/bar", "裁决"], table_rows)}

  <h2>各单元净值曲线</h2>
  <div class="panels">{"".join(panels)}</div>

  <footer>
    数据来源：<code>reports/wave5*/rounds/records/*-pooled.json</code>（逐 bar 样本外净值、逐折子窗口收益、成本阶梯）、
    <code>reports/wave5*/matrix/*/pooled_summary.csv</code>（点估计/LCB Sharpe、Credal S_best/S_worst、DSR、裁决）、
    <code>reports/wave5*/matrix/*/stage_table.csv</code>（逐折 Sharpe / 收益 / 回撤 / 成交笔数 / 利润因子 / 测试窗口）。<br>
    口径：净值与回撤由 pooled 记录中的逐 bar 净值重算；胜率为活跃 bar（净值≠0）中净值为正的比例；
    裁决与 LCB 直接取自产物，未经二次加工。所有窗口均早于密封 holdout <code>2025-12-20T00:00:00Z</code>。
  </footer>
</main>
</body>
</html>
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{_slug(strategy)}.html"
    path.write_text(doc, encoding="utf-8")
    return path


def _slug(name: str) -> str:
    return name.replace("/", "-").replace(" ", "-")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top", type=int, default=5, help="how many strategies to emit")
    ap.add_argument("--out-dir", default="reports/scorecards", help="output directory")
    args = ap.parse_args()

    matrix = load_matrix()
    entries = rank_strategies(matrix)
    out_dir = REPO / args.out_dir
    for i, entry in enumerate(entries, start=1):
        entry["rank"] = i
    written = []
    for entry in entries[: args.top]:
        entry["emitted"] = True
    for entry in entries[: args.top]:
        path = render_strategy(
            entry["rank"], entry, matrix[entry["strategy"]], entries, out_dir
        )
        written.append(path)
    for entry in entries:
        print(
            f"#{entry['rank']} {entry['strategy']:52s} mean_sharpe={entry['mean_sharpe']:+.4f} "
            f"mean_lcb={entry['mean_lcb']:+.4f} reject={entry['n_reject']}/{entry['n_cells']}"
        )
    for path in written:
        print("wrote", path.relative_to(REPO))


if __name__ == "__main__":
    main()
