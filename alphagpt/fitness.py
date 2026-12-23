"""AlphaGPT fitness adapter for the yukaCTA crypto project.

What this module does
---------------------
It takes an AlphaGPT expression (prefix notation, e.g.
``ADD(DELAY1(f0), NEG(f3))``), evaluates it over our **ported yukaCTA feature
layer** (F0..F59) on **our crypto 60-minute bars**, turns the resulting
factor into a long/short position, runs it through **our own validation
harness** (``src/yuka/backtest.py``) with realistic costs, and returns a
scalar fitness plus a metrics dict.

Design decisions (documented in ``docs/07_alphagpt.md``)

* **Data wiring = option (ii).**  The ported feature layer is injected as
  AlphaGPT's base feature set.  AlphaGPT's native features (``RET``,
  ``LIQ_SCORE``, ``PRESSURE``, ``FOMO``, ``DEV``, ``LOG_VOL``) are Solana
  memecoin specific and depend on a PostgreSQL liquidity/FDV schema we do
  not have; on top of that, mining over raw OHLCV would throw away the
  feature prior that the whole project is built on.
* **Fitness = net Sharpe on the train window.**  Costs are charged on
  turnover: ``fee_bps`` (5 bps, taker) + ``slippage_bps`` (2 bps) per side,
  i.e. 7 bps per unit of traded notional, 14 bps round trip.  These are the
  same defaults the project's harness uses, so numbers are comparable with
  ``docs/10_round1_crypto.md``.
* **Three windows.**  train (60 %) is the optimisation target, valid (20 %)
  selects the incumbent, test (20 %) is a pure hold-out that is reported
  once at the end.  Purge/embargo gaps of 24 bars separate them so no label
  window straddles a boundary.
* **Look-ahead.**  Every operator we expose is causal.  AlphaGPT's ``JUMP``
  is *not*: it z-scores the whole sample, which is a look-ahead.  ``JUMP``
  is therefore excluded from the proposable operator set (see
  :data:`EXCLUDED_OPS`).

Public API
----------
``CryptoFitness(config)``  — build once, evaluate many.
``CryptoFitness.evaluate(expr) -> Evaluation``
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from . import dsl

__all__ = [
    "Evaluation",
    "CryptoFitness",
    "EXCLUDED_OPS",
    "DEFAULT_CONFIG",
    "load_config",
]

#: Operators that are not offered to the proposer, with the reason.
#: ``JUMP`` computes ``relu(zscore_over_the_whole_sample(x) - 3)``; the
#: whole-sample mean/std is a look-ahead, so a factor that uses it looks
#: better in-sample than it can possibly be out-of-sample.
EXCLUDED_OPS: dict[str, str] = {
    "JUMP": "whole-sample z-score (look-ahead); excluded from the proposable set",
}

#: Bars per year for 60-minute crypto bars (365 * 24).
PERIODS_PER_YEAR_1H = 365 * 24

DEFAULT_CONFIG: dict[str, Any] = {
    "symbol": "BTCUSDT",
    "timeframe": "1h",
    "data_dir": None,
    "split": {
        "train_ratio": 0.60,
        "valid_ratio": 0.20,
        "test_ratio": 0.20,
        "purge_bars": 24,
        "embargo_bars": 24,
    },
    "costs": {
        "fee_bps": 5.0,
        "slippage_bps": 2.0,
    },
    "signal": {
        "z_window": 96,
        "deadband": 0.5,
        "min_periods": 96,
        "hysteresis": True,
        "smooth_window": 4,
    },
    "fitness": {
        "min_sign_flips": 30,
        "max_turnover_per_bar": 0.50,
    },
    "max_nodes": 12,
}


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the mining configuration and merge it over :data:`DEFAULT_CONFIG`."""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))  # deep copy
    if path is None:
        path = Path(__file__).resolve().parent / "config" / "alphagpt.json"
    p = Path(path)
    if p.exists():
        user = json.loads(p.read_text(encoding="utf-8"))
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


# ---------------------------------------------------------------------------
# result container
# ---------------------------------------------------------------------------
@dataclass
class Evaluation:
    """Result of scoring one candidate expression."""

    expression: str
    tokens: list[int] = field(default_factory=list)
    ok: bool = False
    error: str | None = None
    #: scalar fitness on the **train** window (net of costs)
    fitness: float = float("-inf")
    #: metrics on the train window (the optimisation target)
    metrics: dict[str, Any] = field(default_factory=dict)
    #: metrics on the valid window (used to pick the incumbent)
    metrics_valid: dict[str, Any] = field(default_factory=dict)
    #: metrics on the test hold-out (reported once, at the end of the run)
    metrics_test: dict[str, Any] = field(default_factory=dict)
    n_nodes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "expression": self.expression,
            "tokens": list(self.tokens),
            "ok": self.ok,
            "error": self.error,
            "fitness": None if not math.isfinite(self.fitness) else float(self.fitness),
            "metrics": self.metrics,
            "metrics_valid": self.metrics_valid,
            "metrics_test": self.metrics_test,
            "n_nodes": self.n_nodes,
        }


# ---------------------------------------------------------------------------
# the adapter
# ---------------------------------------------------------------------------
class CryptoFitness:
    """Score AlphaGPT expressions against our crypto data with our harness."""

    def __init__(self, config: Mapping[str, Any] | None = None, repo_root: Path | None = None):
        self.cfg: dict[str, Any] = json.loads(json.dumps(DEFAULT_CONFIG))
        if config:
            for k, v in config.items():
                if isinstance(v, dict) and isinstance(self.cfg.get(k), dict):
                    self.cfg[k].update(v)
                else:
                    self.cfg[k] = v
        self.repo_root = Path(repo_root) if repo_root else _find_repo_root()
        self.symbol: str = self.cfg["symbol"]
        self._bt = _import_backtest()
        self._bt_metrics = _import_metrics()
        self.bars: pd.DataFrame = self._load_bars()
        self.feature_frame: pd.DataFrame = self._compute_features()
        self.feat_matrix: np.ndarray = self._build_matrix()
        self.windows: dict[str, slice] = self._make_windows()
        self._fwd_ret: np.ndarray = self._forward_returns()

    # -- data ------------------------------------------------------------
    def _load_bars(self) -> pd.DataFrame:
        data_dir = self.cfg.get("data_dir") or os.environ.get("YUKA_DATA_DIR")
        loader = _import_data_loader()
        if loader is not None:
            bars = loader(self.symbol, self.cfg.get("timeframe", "1h"), data_dir=data_dir)
        else:
            root = Path(data_dir) if data_dir else (self.repo_root / "data")
            path = root / self.symbol / f"{self.cfg.get('timeframe', '1h')}.parquet"
            if not path.exists():
                raise FileNotFoundError(
                    f"no bars at {path}; run tools/fetch_crypto.py or set YUKA_DATA_DIR"
                )
            bars = pd.read_parquet(path)
            idx = pd.DatetimeIndex(bars.index)
            bars.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
            # drop the still-forming bar (its close time is in the future), the
            # same rule ``yuka.data.load_bars`` applies on the primary path
            bars = bars[bars.index <= pd.Timestamp.now(tz="UTC")]
        bars = bars.sort_index()
        for col in ("open", "high", "low", "close", "volume"):
            if col not in bars.columns:
                raise ValueError(f"bars missing required column {col!r}")
        return bars

    def _compute_features(self) -> pd.DataFrame:
        """F0..F59 via the ported feature layer (or the built-in fallback)."""
        feats = _import_feature_layer()
        if feats is not None:
            frame = feats(self.bars)
        else:
            frame = _fallback_features(self.bars)
        cols = [f"f{i}" for i in range(60)]
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise ValueError(f"feature frame is missing {len(missing)} columns, e.g. {missing[:5]}")
        return frame.loc[:, cols].astype(np.float64)

    def _build_matrix(self) -> np.ndarray:
        """``(n_series, n_features, n_time)`` — the layout AlphaGPT's VM wants.

        Upstream builds the tensor with ``torch.stack([...], dim=1)`` over
        ``(n_series, n_time)`` panels, so the **feature axis is axis 1** and
        the VM's ``feat_tensor[:, token, :]`` selects feature ``token`` for
        every series.  Our frame is ``(T, 60)`` and becomes ``(1, 60, T)``.
        """
        values = self.feature_frame.to_numpy(dtype=np.float64)  # (T, 60)
        return np.ascontiguousarray(values.T[None, :, :])  # (1, 60, T)

    def _make_windows(self) -> dict[str, slice]:
        n = len(self.bars)
        sp = self.cfg["split"]
        tr = float(sp["train_ratio"])
        va = float(sp["valid_ratio"])
        purge = int(sp["purge_bars"])
        embargo = int(sp["embargo_bars"])
        s1 = int(n * tr)
        s2 = int(n * (tr + va))
        return {
            "train": slice(0, max(0, s1 - purge)),
            "valid": slice(min(n, s1 + embargo), max(0, s2 - embargo)),
            "test": slice(min(n, s2 + embargo), n),
        }

    def _forward_returns(self) -> np.ndarray:
        """Close-to-close return of bar t+1 (the label for a factor at bar t)."""
        close = self.bars["close"].to_numpy(dtype=np.float64)
        out = np.zeros(len(close), dtype=np.float64)
        out[:-1] = close[1:] / np.maximum(close[:-1], 1e-12) - 1.0
        return out

    # -- evaluation ------------------------------------------------------
    def evaluate(self, expression: str | Sequence[int]) -> Evaluation:
        """Score one expression.  Never raises for a bad expression."""
        if isinstance(expression, str):
            text = expression.strip()
            try:
                tokens = dsl.parse(text, dsl.FEATURE_NAMES)
            except dsl.DslError as exc:
                return Evaluation(expression=text, ok=False, error=f"parse error: {exc}")
        else:
            tokens = [int(t) for t in expression]
            try:
                text = dsl.render(tokens, dsl.FEATURE_NAMES)
            except dsl.DslError as exc:
                return Evaluation(expression=str(expression), ok=False, error=f"render error: {exc}")

        if len(tokens) > int(self.cfg["max_nodes"]):
            return Evaluation(
                expression=text, tokens=tokens, ok=False,
                error=f"too many nodes ({len(tokens)} > {self.cfg['max_nodes']})",
                n_nodes=len(tokens),
            )
        used = {dsl.OP_NAMES[t - len(dsl.FEATURE_NAMES)] for t in tokens
                if t >= len(dsl.FEATURE_NAMES)}
        blocked = sorted(used & set(EXCLUDED_OPS))
        if blocked:
            return Evaluation(
                expression=text, tokens=tokens, ok=False,
                error="operator(s) not allowed: " + ", ".join(
                    f"{b} ({EXCLUDED_OPS[b]})" for b in blocked
                ),
                n_nodes=len(tokens),
            )

        out: dict[str, Evaluation] = {}
        for name in ("train", "valid", "test"):
            factor = self._factor(tokens, self.windows[name])
            if factor is None:
                return Evaluation(
                    expression=text, tokens=tokens, ok=False,
                    error=f"invalid expression on the {name} window",
                    n_nodes=len(tokens),
                )
            side = self._factor_to_side(factor, self.windows[name])
            metrics = self._backtest(name, side)
            metrics["ic"] = self._ic(factor, name)
            out[name] = Evaluation(expression=text, tokens=tokens, ok=True,
                                   n_nodes=len(tokens), metrics=metrics)

        train = out["train"].metrics
        valid = out["valid"].metrics
        test = out["test"].metrics
        fitness = self._fitness_from(train)
        return Evaluation(
            expression=text,
            tokens=tokens,
            ok=True,
            fitness=fitness,
            metrics=train,
            metrics_valid=valid,
            metrics_test=test,
            n_nodes=len(tokens),
        )

    def factor_values(self, expression: str) -> pd.Series | None:
        """The raw factor values of an expression over the **whole** bar range.
        Used to export the mined factors (for the RD-Agent factor loop, which
        expects one column of factor values per instrument).
        """
        try:
            tokens = dsl.parse(expression, dsl.FEATURE_NAMES)
        except dsl.DslError:
            return None
        full = self._factor(tokens, slice(0, len(self.bars)))
        if full is None:
            return None
        return pd.Series(full, index=self.bars.index, name=expression)
    def _factor(self, tokens: Sequence[int], window: slice) -> np.ndarray | None:
        """Evaluate the expression on one window; returns a ``(T,)`` array."""
        feat = self.feat_matrix[:, :, window]
        # (n_features, n_series, n_time) -> numpy evaluator expects the same
        res = dsl.evaluate(tokens, feat)
        if res is None:
            return None
        return np.asarray(res[0], dtype=np.float64)  # first (only) series

    def _factor_to_side(self, factor: np.ndarray, window: slice) -> np.ndarray:
        """Causal z-score of the factor -> {-1, 0, +1} side series.

        The z-score uses a **rolling** window, never the whole sample, so no
        information from the future leaks into the position.

        With ``hysteresis`` on (the default) the side is a state machine:
        the position goes long when ``z >= deadband``, short when
        ``z <= -deadband``, and otherwise *keeps its current side*.  That
        removes the churn of a bare sign rule -- with the bare rule a factor
        with a +2.3 gross Sharpe still loses money to fees, because it flips
        roughly 13 % of the book every hour.  The hysteresis band is the
        classic no-trade band.
        """
        cfg = self.cfg["signal"]
        w = int(cfg["z_window"])
        mp = int(cfg.get("min_periods", w))
        deadband = float(cfg["deadband"])
        hysteresis = bool(cfg.get("hysteresis", True))
        smooth = int(cfg.get("smooth_window", 1))
        s = pd.Series(factor)
        if smooth > 1:
            # Causal smoothing of the factor before it is thresholded.  It
            # removes the bar-to-bar noise that a bare sign rule trades on
            # (and therefore pays for): on BTCUSDT 1h, smoothing SIGN(f4) over
            # 4 bars moves its net Sharpe from -1.26 to +0.58.
            s = s.rolling(smooth, min_periods=smooth).mean()
        mean = s.rolling(w, min_periods=mp).mean()
        std = s.rolling(w, min_periods=mp).std(ddof=0)
        z = (s - mean) / (std.replace(0.0, np.nan))
        z = z.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
        if not hysteresis:
            side = np.where(z >= deadband, 1.0, np.where(z <= -deadband, -1.0, 0.0))
            return side
        out = np.zeros(len(z), dtype=np.float64)
        state = 0.0
        for i, zz in enumerate(z):
            if zz >= deadband:
                state = 1.0
            elif zz <= -deadband:
                state = -1.0
            out[i] = state
        return out

    def _backtest(self, window_name: str, side: np.ndarray) -> dict[str, Any]:
        """Run our harness on one window and normalise the output metrics."""
        w = self.windows[window_name]
        bars = self.bars.iloc[w]
        signal = pd.DataFrame({"side": side}, index=bars.index)
        cfg = self.cfg["costs"]
        fee = float(cfg["fee_bps"])
        slip = float(cfg["slippage_bps"])
        if self._bt is not None:
            res = self._bt(bars, signal, fee_bps=fee, slippage_bps=slip)
            metrics = dict(res["metrics"])
            gross = dict(res.get("metrics_gross", {}))
            n_trades = int(res.get("n_trades", 0))
            turnover = float(metrics.get("avg_turnover", float("nan")))
            returns_net = res["returns_net"]
        else:
            metrics, gross, n_trades, turnover, returns_net = self._simple_backtest(
                bars, side, fee, slip
            )
        out = {
            "sharpe": _f(metrics.get("sharpe")),
            "gross_sharpe": _f(gross.get("sharpe")),
            "max_drawdown": _f(metrics.get("max_drawdown")),
            "turnover": _f(turnover),
            "n_trades": int(n_trades),
            "n_sign_flips": int(_sign_flips(side)),
            "ic": _f(metrics.get("ic")),
            "total_return": _f(metrics.get("total_return")),
            "ann_vol": _f(metrics.get("ann_vol")),
            "sortino": _f(metrics.get("sortino")),
            "calmar": _f(metrics.get("calmar")),
            "hit_rate": _f(metrics.get("hit_rate")),
            "profit_factor": _f(metrics.get("profit_factor")),
            "exposure": _f(metrics.get("exposure")),
            "n_bars": int(metrics.get("n_bars", len(bars))),
            "fee_bps": fee,
            "slippage_bps": slip,
        }
        return out

    def _simple_backtest(
        self, bars: pd.DataFrame, side: np.ndarray, fee_bps: float, slippage_bps: float
    ) -> tuple[dict, dict, int, float, pd.Series]:
        """Self-contained fallback used only when ``src/yuka/backtest.py`` is
        not importable.  Positions formed at the close of bar t earn the
        close-to-close return of bar t+1 (same convention as the harness)."""
        close = bars["close"].to_numpy(dtype=np.float64)
        n = len(close)
        ret = np.zeros(n, dtype=np.float64)
        ret[:-1] = close[1:] / np.maximum(close[:-1], 1e-12) - 1.0
        pos = np.zeros(n, dtype=np.float64)
        pos[:-1] = side[:-1]  # signal at t -> return of t+1
        prev = np.concatenate([[0.0], pos[:-1]])
        turnover = np.abs(pos - prev)
        cost_rate = (fee_bps + slippage_bps) / 1e4
        gross = pos * ret
        net = gross - turnover * cost_rate
        rets = pd.Series(net, index=bars.index)
        equity = (1.0 + rets).cumprod()
        std = float(rets.std(ddof=0))
        sharpe = float(rets.mean() / std * math.sqrt(PERIODS_PER_YEAR_1H)) if std > 0 else 0.0
        dd = equity / equity.cummax() - 1.0
        n_trades = int((np.abs(np.diff(pos)) > 0).sum())
        metrics = {
            "sharpe": sharpe,
            "max_drawdown": float(dd.min()),
            "avg_turnover": float(turnover.mean()),
            "total_return": float(equity.iloc[-1] - 1.0) if n else 0.0,
            "ann_vol": float(rets.std(ddof=0) * math.sqrt(PERIODS_PER_YEAR_1H)),
            "n_bars": n,
        }
        return metrics, dict(metrics), n_trades, metrics["avg_turnover"], rets

    def _ic(self, factor: np.ndarray, window_name: str) -> float:
        """Rank information coefficient of the *factor* against forward returns.
        We use the raw factor (not the thresholded side) so the IC measures
        the factor's monotone predictive power rather than the trading rule's.
        The label is the close-to-close return of the *next* bar, so the IC is
        a forward-looking diagnostic — it is never used to build a position.
        """
        w = self.windows[window_name]
        fwd = self._fwd_ret[w]
        f = np.asarray(factor, dtype=np.float64)
        if len(f) != len(fwd) or len(f) < 30:
            return float("nan")
        mask = np.isfinite(f) & np.isfinite(fwd)
        if mask.sum() < 30:
            return float("nan")
        a = pd.Series(f[mask]).rank()
        b = pd.Series(fwd[mask]).rank()
        if a.std() == 0 or b.std() == 0:
            return float("nan")
        return float(a.corr(b))

    def _fitness_from(self, metrics: Mapping[str, Any]) -> float:
        """Scalar fitness: net Sharpe on the train window, with hard filters.

        The filters encode the project's "cost illusion" guardrail: a factor
        that trades too often or too little is not a strategy.
        """
        lim = self.cfg["fitness"]
        sharpe = metrics.get("sharpe")
        if sharpe is None or not math.isfinite(float(sharpe)):
            return float("-inf")
        sharpe = float(sharpe)
        n_flips = int(metrics.get("n_sign_flips", 0))
        turnover = metrics.get("turnover")
        turnover = float(turnover) if turnover is not None and math.isfinite(float(turnover)) else 0.0
        if n_flips < int(lim.get("min_sign_flips", lim.get("min_trades", 0))):
            return -1000.0 + sharpe
        if turnover > float(lim["max_turnover_per_bar"]):
            return -1000.0 + sharpe
        return sharpe


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _sign_flips(side: np.ndarray) -> int:
    """Number of direction changes of the position series.

    The harness' ``n_trades`` counts every bar with non-zero turnover, which
    with volatility targeting is almost every bar -- useless as a measure of
    how often a factor actually changes its mind.  This is the honest count.
    """
    s = np.asarray(side, dtype=np.float64)
    nz = s[s != 0.0]
    if len(nz) < 2:
        return 0
    return int((np.sign(nz[1:]) != np.sign(nz[:-1])).sum())


def _f(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def _find_repo_root() -> Path:
    """Walk up from this file until ``src/yuka`` shows up."""
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "src" / "yuka").is_dir():
            return parent
    return Path.cwd()


def _import_data_loader():
    """``src.yuka.data.load_bars`` if importable, else ``None``."""
    root = _find_repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        from src.yuka.data import load_bars  # type: ignore

        return load_bars
    except Exception:
        return None


def _import_feature_layer():
    """``src.yuka.features.compute_features`` if importable, else ``None``."""
    root = _find_repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        from src.yuka.features import compute_features  # type: ignore

        return compute_features
    except Exception:
        return None


def _import_backtest():
    try:
        from src.yuka.backtest import run_backtest  # type: ignore

        return run_backtest
    except Exception:
        return None


def _import_metrics():
    try:
        from src.yuka.metrics import compute_metrics  # type: ignore

        return compute_metrics
    except Exception:
        return None


def _fallback_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Minimal stand-in for the ported feature layer.

    Only used when ``src/yuka/features.py`` cannot be imported (e.g. the
    AlphaGPT branch is checked out on its own).  It reproduces f0..f31 with
    the same semantics as the port and leaves f32..f59 as NaN, because those
    need the daily-aggregation machinery that only the port implements.
    """
    o = bars["open"].to_numpy(dtype=np.float64)
    h = bars["high"].to_numpy(dtype=np.float64)
    lo = bars["low"].to_numpy(dtype=np.float64)
    c = bars["close"].to_numpy(dtype=np.float64)
    v = bars["volume"].to_numpy(dtype=np.float64)
    oi = bars["oi"].to_numpy(dtype=np.float64) if "oi" in bars.columns else np.full(len(c), np.nan)
    n = len(c)
    out = pd.DataFrame(index=bars.index)

    def ma(x, k):
        return pd.Series(x).rolling(k, min_periods=k).mean().to_numpy()

    def ref(x, k):
        r = np.empty_like(x)
        r[:k] = np.nan
        r[k:] = x[:-k]
        return r

    prev_c = ref(c, 1)
    tr = np.maximum(h - lo, np.maximum(np.abs(h - prev_c), np.abs(lo - prev_c)))
    tr = np.nan_to_num(tr, nan=0.0)
    atr14 = ma(tr, 14)
    with np.errstate(divide="ignore", invalid="ignore"):
        atr14 = np.where(np.isfinite(atr14) & (atr14 > 0), atr14, np.nan)
    guard = np.where(np.isfinite(atr14), atr14, np.nan)

    def scaled(x):
        return np.trunc(np.clip(x, -20.0, 20.0) * 10000.0)

    for i, k in enumerate((1, 2, 4, 8, 16, 32, 64)):
        out[f"f{i}"] = scaled((c - ref(c, k)) / (guard * k if k > 1 else guard))
    for i, k in zip((7, 8, 9), (4, 16, 64)):
        out[f"f{i}"] = scaled((ma(c, k) - c) / guard)
    for i, k in zip((10, 11, 12), (4, 16, 64)):
        ll = pd.Series(lo).rolling(k, min_periods=1).min().to_numpy()
        hh = pd.Series(h).rolling(k, min_periods=1).max().to_numpy()
        out[f"f{i}"] = scaled((c - ll) / (hh - ll))
    out["f13"] = scaled((ma(c, 8) - ma(c, 32)) / guard)
    roc1 = c - prev_c
    out["f14"] = scaled((roc1 - ma(roc1, 4)) / guard)
    out["f15"] = scaled((c - ref(c, 16)) / pd.Series(np.abs(roc1)).rolling(16, min_periods=16).sum().to_numpy())
    out["f16"] = scaled(ma(tr, 4) / ma(tr, 32))
    out["f17"] = scaled((atr14 / c) * 100.0)
    out["f18"] = scaled((h - lo) / guard)
    out["f19"] = scaled((c - o) / guard)
    out["f20"] = scaled((h - np.maximum(c, o)) / guard)
    out["f21"] = scaled((np.minimum(c, o) - lo) / guard)
    out["f22"] = scaled((o - prev_c) / guard)
    rel_vol = v / ref(ma(v, 20), 1)
    out["f23"] = scaled(rel_vol)
    out["f24"] = scaled(ma(v, 4) / ma(v, 32))
    pressure = (((c - lo) - (h - c)) / (h - lo)) * v
    for i, k in zip((25, 26), (4, 16)):
        out[f"f{i}"] = scaled(
            pd.Series(pressure).rolling(k, min_periods=1).sum().to_numpy()
            / pd.Series(v).rolling(k, min_periods=1).sum().to_numpy()
        )
    out["f27"] = scaled((roc1 / guard) * rel_vol)
    out["f28"] = oi / ref(oi, 4) - 1.0
    out["f29"] = oi / ref(oi, 16) - 1.0
    out["f30"] = pd.Series(c / prev_c - 1.0).rolling(16, min_periods=16).std(ddof=0).to_numpy()
    out["f31"] = v / oi
    for i in range(32, 60):
        out[f"f{i}"] = np.nan
    return out
