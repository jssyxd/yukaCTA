"""Feature layer of the yukaCTA model, ported from the TongDaXin (TDX) formula
``yukaCTA.txt`` to Python for crypto instruments.

Public API (contract — other workers depend on this):

    compute_features(bars: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame

``bars`` is indexed by a UTC ``DatetimeIndex``, one row per CLOSED 60-minute
bar.  Required columns: ``open, high, low, close, volume``.  Optional columns:
``oi`` (open interest), ``funding`` (funding rate; accepted but unused — no
F0..F59 feature references it).  The returned frame has the same index and
columns ``f0..f59`` (float64, NaN allowed) plus auxiliary columns ``pid``,
``fyear``, ``fmon``, ``tday``, ``ready`` (bool).

The module also exposes the TDX operator semantics it is built on (``ref``,
``ma``, ``roll_sum``, ``std``, ``hhv``, ``llv``, ``tdx_max``, ``tdx_min``,
``valuewhen``, ``barslast``, ``barscount``, ``intpart``, ``tdx_mod``,
``tdx_floor``) so tests can pin them down.

TDX-semantics decisions (full rationale in ``docs/02_features.md``):

* ``REF(X,N)``   — value of X exactly N closed bars ago (shift).
* ``MA(X,N)``    — mean of the most recent N **non-null** values of X; NaN
  until N valid values exist.  NA values are skipped (the lookback extends
  over them) and the window requires N valid points.  NOT pandas
  ``rolling(N).mean()`` default (which needs all N *bars* valid and averages
  only the valid ones in-place).
* ``SUM(X,N)``   — sum of the valid values among the last N bars (NaN skipped),
  partial windows allowed.
* ``STD(X,N)``   — **sample** standard deviation (divisor N-1) of the most
  recent N non-null values of X, same validity rule as MA.  The source itself
  hand-writes PSTD5/PSTD20 as ``(sumsq - sum^2/n)/(n-1)``, i.e. sample std,
  so STD is implemented as sample std for consistency.
* ``HHV/LLV``    — rolling max/min over the last N bars, NaN skipped,
  partial windows allowed.
* ``MAX/MIN``    — elementwise; NaN **propagates** (numpy ``maximum``/
  ``minimum``).  Rationale: the API contract allows NaN for f0..f59 and the
  parsed trees carry a learned ``null_branch`` for every feature, which is
  only meaningful if NaN actually reaches the trees; also matches the
  trainer's NaN-based missing-value handling.  The TDX source wraps several
  ``MAX`` uses in explicit ``ISNULL`` guards, which suggests TDX's own
  MAX/MIN may skip NULLs; the alternative only changes the first ~64 warm-up
  bars, which the READY gate (80 bars) never publishes.
* ``INTPART(X)`` — truncate toward zero.
* ``VALUEWHEN(COND,X)`` — value of X at the most recent bar where COND was
  true (current bar included); NaN if COND never true so far.
* ``BARSLAST(COND)`` — number of bars since COND was last true (0 when true on
  the current bar); NaN if never true.
* ``BARSCOUNT(X)`` — bars from the first non-null value of X through the
  current bar, inclusive (first valid bar counts 1).
* ``IFELSE`` / ``ISNULL`` — implemented inline where used.

Scaling (requirement 2): F0..F27 are
``IFELSE(HR>=0, INTPART(HR*10000+0.5), -INTPART(-HR*10000+0.5))`` with
``HR = MAX(-20, MIN(20, expr))`` — a symmetric round-half-away-from-zero to a
1e-4 grid, truncated.  F28..F59 are checked individually against the source
and are NOT scaled: F28..F55 are raw floats, F56 is the integer product id,
F57 is integer days, F58/F59 are raw sin/cos values (exact source literals).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "compute_features",
    "DEFAULT_CFG",
    "ref",
    "ma",
    "roll_sum",
    "std",
    "hhv",
    "llv",
    "tdx_max",
    "tdx_min",
    "valuewhen",
    "barslast",
    "barscount",
    "intpart",
    "tdx_mod",
    "tdx_floor",
]

# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------

DEFAULT_CFG: dict = {
    # F56 / PID strategy: "fixed" = constant `pid_value` per symbol,
    # "marginalize" = F56 left NaN and the evaluator collapses every F56
    # branch (see trees.evaluate_trees).
    "pid_mode": "fixed",
    "pid_value": 0,
    # READY gate: BARSCOUNT(C) >= ready_min_bars (TDX source uses 80).
    "ready_min_bars": 80,
    # F58/F59 month-of-year seasonality (UTC calendar month).
    "seasonal": True,
    # F57 (days-to-delivery) analogue for crypto:
    #   "month_end"   -> days to the last day of the current UTC month (0..30)
    #   "month_start" -> days to the first day of the NEXT UTC month (1..31);
    #                    this mirrors the original countdown, which reaches 0
    #                    on the first day of the delivery month
    #   "quarter_end" -> days to the last day of the current UTC quarter
    #   "funding"     -> fractional days to the next 8h funding boundary (0..1]
    #   "fixed"       -> constant `f57_value`
    "f57_mode": "month_end",
    "f57_value": 0.0,
}


def _merge_cfg(cfg: dict | None) -> dict:
    out = dict(DEFAULT_CFG)
    if cfg:
        unknown = set(cfg) - set(DEFAULT_CFG)
        if unknown:
            raise ValueError(f"unknown cfg keys: {sorted(unknown)}")
        out.update(cfg)
    if out["pid_mode"] not in ("fixed", "marginalize"):
        raise ValueError("pid_mode must be 'fixed' or 'marginalize'")
    if out["f57_mode"] not in ("month_end", "month_start", "quarter_end", "funding", "fixed"):
        raise ValueError(
            "f57_mode must be month_end|month_start|quarter_end|funding|fixed"
        )
    if int(out["ready_min_bars"]) < 1:
        raise ValueError("ready_min_bars must be >= 1")
    return out


# --------------------------------------------------------------------------
# TDX operator semantics (numpy)
# --------------------------------------------------------------------------


def ref(x, n: int) -> np.ndarray:
    """REF(X,N): value of X N bars ago; NaN for the first N bars."""
    x = np.asarray(x, dtype=np.float64)
    if n < 0:
        raise ValueError("REF offset must be >= 0")
    if n == 0:
        return x.copy()
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if x.size > n:
        out[n:] = x[:-n]
    return out


def _ffill(x: np.ndarray) -> np.ndarray:
    """Forward-fill NaNs (NaN before the first value stays NaN)."""
    s = pd.Series(x, dtype="float64")
    return s.ffill().to_numpy(dtype=np.float64)


def _last_n_valid(x: np.ndarray, n: int, ddof: int = 0) -> np.ndarray:
    """Mean/var over the most recent n non-null values of x.

    NaN values are skipped (the lookback extends over them) and n valid
    values are required — see the module docstring for the MA/STD rule.
    Returns mean when ddof == 0 or std when ddof >= 1 (divisor n-ddof).
    """
    x = np.asarray(x, dtype=np.float64)
    if n < 1:
        raise ValueError("window must be >= 1")
    valid_idx = np.flatnonzero(~np.isnan(x))
    out_v = np.full(valid_idx.size, np.nan, dtype=np.float64)
    if valid_idx.size >= n:
        xv = x[valid_idx]
        cs = np.concatenate(([0.0], np.cumsum(xv)))
        if ddof == 0:
            sums = cs[n:] - cs[:-n]
            out_v[n - 1 :] = sums / n
        else:
            css = np.concatenate(([0.0], np.cumsum(xv * xv)))
            sums = cs[n:] - cs[:-n]
            sumsq = css[n:] - css[:-n]
            var = (sumsq - sums * sums / n) / (n - ddof)
            out_v[n - 1 :] = np.sqrt(np.maximum(var, 0.0))
    out = np.full(x.shape, np.nan, dtype=np.float64)
    out[valid_idx] = out_v
    # MA/STD at a bar whose own X is NULL = statistic of the last n non-null
    # values at or before that bar.
    return _ffill(out)


def ma(x, n: int) -> np.ndarray:
    """MA(X,N): mean of the most recent N non-null values (needs N valid)."""
    return _last_n_valid(x, n, ddof=0)


def std(x, n: int) -> np.ndarray:
    """STD(X,N): sample standard deviation (divisor N-1) of the last N
    non-null values (needs N valid)."""
    return _last_n_valid(x, n, ddof=1)


def roll_sum(x, n: int) -> np.ndarray:
    """SUM(X,N): sum of the valid values among the last N bars.

    NaN values are skipped (contribute nothing); partial windows at the start
    of the series are allowed; NaN only when the window holds no valid value.
    """
    x = np.asarray(x, dtype=np.float64)
    if n < 1:
        raise ValueError("window must be >= 1")
    return (
        pd.Series(x, dtype="float64").rolling(n, min_periods=1).sum().to_numpy(dtype=np.float64)
    )


def hhv(x, n: int) -> np.ndarray:
    """HHV(X,N): max over the last N bars, NaN skipped, partial windows OK."""
    x = np.asarray(x, dtype=np.float64)
    return (
        pd.Series(x, dtype="float64").rolling(n, min_periods=1).max().to_numpy(dtype=np.float64)
    )


def llv(x, n: int) -> np.ndarray:
    """LLV(X,N): min over the last N bars, NaN skipped, partial windows OK."""
    x = np.asarray(x, dtype=np.float64)
    return (
        pd.Series(x, dtype="float64").rolling(n, min_periods=1).min().to_numpy(dtype=np.float64)
    )


def tdx_max(a, b) -> np.ndarray:
    """MAX(A,B) elementwise; NaN propagates (see module docstring)."""
    return np.maximum(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))


def tdx_min(a, b) -> np.ndarray:
    """MIN(A,B) elementwise; NaN propagates (see module docstring)."""
    return np.minimum(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))


def valuewhen(cond, x) -> np.ndarray:
    """VALUEWHEN(COND,X): X at the most recent bar where COND was true
    (current bar included); NaN where COND has never been true."""
    cond = np.asarray(cond)
    x = np.asarray(x, dtype=np.float64)
    pos = np.arange(cond.size, dtype=np.int64)
    last_true = np.maximum.accumulate(np.where(cond, pos, -1))
    out = np.full(cond.size, np.nan, dtype=np.float64)
    ok = last_true >= 0
    out[ok] = x[last_true[ok]]
    return out


def barslast(cond) -> np.ndarray:
    """BARSLAST(COND): bars since COND was last true (0 on a true bar);
    NaN where COND has never been true."""
    cond = np.asarray(cond, dtype=bool)
    pos = np.arange(cond.size, dtype=np.float64)
    last = _ffill(np.where(cond, pos, np.nan))
    return pos - last


def barscount(x) -> np.ndarray:
    """BARSCOUNT(X): bars from the first non-null X through the current bar,
    inclusive.  NaN before the first valid value."""
    x = np.asarray(x, dtype=np.float64)
    valid = np.flatnonzero(~np.isnan(x))
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if valid.size:
        first = valid[0]
        out[first:] = np.arange(1, x.size - first + 1, dtype=np.float64)
    return out


def intpart(x) -> np.ndarray:
    """INTPART(X): truncate toward zero."""
    return np.trunc(np.asarray(x, dtype=np.float64))


def tdx_mod(x, m) -> np.ndarray:
    """MOD(X,M): X - FLOOR(X/M)*M (TDX-style, always non-negative for m>0)."""
    x = np.asarray(x, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    return x - np.floor(x / m) * m


def tdx_floor(x) -> np.ndarray:
    """FLOOR(X): largest integer <= X."""
    return np.floor(np.asarray(x, dtype=np.float64))


# --------------------------------------------------------------------------
# input handling
# --------------------------------------------------------------------------

_REQUIRED = ("open", "high", "low", "close", "volume")
_OPTIONAL = ("oi", "funding")


def _extract(bars: pd.DataFrame):
    if not isinstance(bars.index, pd.DatetimeIndex):
        raise TypeError("bars must be indexed by a DatetimeIndex")
    if not bars.index.is_monotonic_increasing:
        raise ValueError("bars index must be sorted ascending")
    if bars.index.has_duplicates:
        raise ValueError("bars index must not contain duplicates")
    missing = [c for c in _REQUIRED if c not in bars.columns]
    if missing:
        raise ValueError(f"bars is missing required columns: {missing}")
    n = len(bars)
    arrays = {c: bars[c].to_numpy(dtype=np.float64, copy=True) for c in _REQUIRED}
    for c in _OPTIONAL:
        if c in bars.columns:
            arrays[c] = bars[c].to_numpy(dtype=np.float64, copy=True)
        else:
            arrays[c] = np.full(n, np.nan, dtype=np.float64)
    return arrays


def _daily_frame(arrays: dict, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Aggregate the 60-min bars into UTC calendar-day rows.

    One row per UTC day present in the data: open=first, high=max, low=min,
    close=last, volume=sum, oi=last non-null.  Days are the 'trading days' of
    the TDX daily series: DCk/DIk/DVk roll over *rows* of this frame.
    """
    day = index.tz_convert("UTC").normalize() if index.tz is not None else index.normalize()
    frame = pd.DataFrame(
        {
            "open": arrays["open"],
            "high": arrays["high"],
            "low": arrays["low"],
            "close": arrays["close"],
            "volume": arrays["volume"],
            "oi": arrays["oi"],
        },
        index=index,
    )
    daily = frame.groupby(day, sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        oi=("oi", "last"),
    )
    return daily, day


def _shift_daily(values: np.ndarray, day_row: np.ndarray, k: int) -> np.ndarray:
    """DCk-like alignment: value of the daily row (j-1-k) for a bar whose
    day sits at daily row j.  DCk = close of the day (k+1) days before the
    current day (row-wise over the days present in the data)."""
    src = day_row - 1 - k
    out = np.full(day_row.shape, np.nan, dtype=np.float64)
    ok = src >= 0
    out[ok] = values[src[ok]]
    return out


# --------------------------------------------------------------------------
# feature computation
# --------------------------------------------------------------------------

# momentum_1..64: divisor = MA(TR,14) * sqrt(k), with the exact literals of
# the TDX source (parsed to float64 exactly as TDX would).
_MOMENTUM = (
    (1, "1"),
    (2, "1.41421356237309515"),
    (4, "2"),
    (8, "2.82842712474619029"),
    (16, "4"),
    (32, "5.65685424949238058"),
    (64, "8"),
)

# F58/F59 month-of-year seasonal dummies: the exact float literals of the
# TDX source (= sin/cos of 2*pi*m/12 for delivery month m).  Using the
# literals bit-for-bit avoids any libm rounding difference.
_SEASONAL_SIN = {
    1: 0.49999999999999994,
    2: 0.8660254037844386,
    3: 1.0,
    4: 0.8660254037844387,
    5: 0.49999999999999994,
    6: 0.00000000000000012246467991473532,
    7: -0.4999999999999997,
    8: -0.8660254037844385,
    9: -1.0,
    10: -0.8660254037844386,
    11: -0.5000000000000004,
    12: -0.00000000000000024492935982947064,
}
_SEASONAL_COS = {
    1: 0.8660254037844387,
    2: 0.5000000000000001,
    3: 0.00000000000000006123233995736766,
    4: -0.4999999999999998,
    5: -0.8660254037844387,
    6: -1.0,
    7: -0.8660254037844388,
    8: -0.5000000000000004,
    9: -0.00000000000000018369701987210297,
    10: 0.5000000000000001,
    11: 0.8660254037844384,
    12: 1.0,
}


def _scaled(hr: np.ndarray) -> np.ndarray:
    """F0..F27 scaling: HR clipped to [-20,20], then signed INTPART(x*1e4+0.5).

    INTPART truncates toward zero; the sign flip makes this symmetric
    round-half-away-from-zero on a 1e-4 grid.  NaN propagates.
    """
    hr = tdx_min(20.0, hr)
    hr = tdx_max(-20.0, hr)
    return np.where(
        hr >= 0.0,
        intpart(hr * 10000.0 + 0.5),
        -intpart(-hr * 10000.0 + 0.5),
    )


def _guard(x: np.ndarray, floor: float = 0.00000001) -> np.ndarray:
    """TDX ``MAX(x, 0.00000001)`` denominator guard (NaN propagating)."""
    return tdx_max(x, floor)


def compute_features(bars: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Compute F0..F59 for a series of closed 60-minute bars.

    See the module docstring for the contract and the semantic decisions.
    ``cfg`` is optional and only needed to override the defaults in
    ``DEFAULT_CFG`` (pid_mode / pid_value / ready_min_bars / seasonal /
    f57_mode / f57_value).
    """
    cfg = _merge_cfg(cfg)
    arrays = _extract(bars)
    index = bars.index
    n = len(index)
    o, h, l = arrays["open"], arrays["high"], arrays["low"]
    c, v, oi = arrays["close"], arrays["volume"], arrays["oi"]

    f: dict[str, np.ndarray] = {}

    # ---- 60-minute-bar features F0..F27 (INTPART scaled x10000) -----------
    prev_c = ref(c, 1)
    # TR := MAX((H-L), MAX(ABS(H-REF(C,1)), ABS(L-REF(C,1))))
    tr = tdx_max(h - l, tdx_max(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr14 = ma(tr, 14)

    # F0..F6 momentum_{1,2,4,8,16,32,64}
    for i, (k, mult) in enumerate(_MOMENTUM):
        hr = (c - ref(c, k)) / _guard(atr14 * float(mult))
        f[f"f{i}"] = _scaled(hr)

    # F7..F9 mean_reversion_{4,16,64}
    for i, k in zip(range(7, 10), (4, 16, 64)):
        hr = (ma(c, k) - c) / _guard(atr14)
        f[f"f{i}"] = _scaled(hr)

    # F10..F12 channel_{4,16,64}
    for i, k in zip(range(10, 13), (4, 16, 64)):
        low_k, high_k = llv(l, k), hhv(h, k)
        hr = (c - low_k) / _guard(high_k - low_k)
        f[f"f{i}"] = _scaled(hr)

    # F13 trend_fast_slow
    f["f13"] = _scaled((ma(c, 8) - ma(c, 32)) / _guard(atr14))

    # F14 acceleration_4
    roc1 = c - prev_c
    f["f14"] = _scaled((roc1 - ma(roc1, 4)) / _guard(atr14))

    # F15 efficiency_16
    f["f15"] = _scaled((c - ref(c, 16)) / _guard(roll_sum(np.abs(roc1), 16)))

    # F16 atr_ratio
    f["f16"] = _scaled(ma(tr, 4) / _guard(ma(tr, 32)))

    # F17 atr_percent
    f["f17"] = _scaled((atr14 / _guard(c)) * 100.0)

    # F18 range_atr
    f["f18"] = _scaled((h - l) / _guard(atr14))

    # F19 body_atr
    f["f19"] = _scaled((c - o) / _guard(atr14))

    # F20 upper_wick / F21 lower_wick
    f["f20"] = _scaled((h - tdx_max(c, o)) / _guard(atr14))
    f["f21"] = _scaled((tdx_min(c, o) - l) / _guard(atr14))

    # F22 gap_atr
    f["f22"] = _scaled((o - prev_c) / _guard(atr14))

    # F23 relative_volume
    rel_vol = v / _guard(ref(ma(v, 20), 1))
    f["f23"] = _scaled(rel_vol)

    # F24 volume_trend
    f["f24"] = _scaled(ma(v, 4) / _guard(ma(v, 32)))

    # F25 volume_pressure_4 / F26 volume_pressure_16
    pressure = (((c - l) - (h - c)) / _guard(h - l)) * v
    f["f25"] = _scaled(roll_sum(pressure, 4) / _guard(roll_sum(v, 4)))
    f["f26"] = _scaled(roll_sum(pressure, 16) / _guard(roll_sum(v, 16)))

    # F27 volume_impulse
    f["f27"] = _scaled((roc1 / _guard(atr14)) * rel_vol)

    # ---- cross-day daily series -----------------------------------------
    daily, day = _daily_frame(arrays, index)
    day_row = (
        pd.Series(np.arange(len(daily), dtype=np.float64), index=daily.index)
        .reindex(day)
        .to_numpy(dtype=np.float64)
    ).astype(np.int64)

    dc = {k: _shift_daily(daily["close"].to_numpy(dtype=np.float64), day_row, k) for k in range(121)}
    di = {k: _shift_daily(daily["oi"].to_numpy(dtype=np.float64), day_row, k) for k in range(6)}
    dv = {k: _shift_daily(daily["volume"].to_numpy(dtype=np.float64), day_row, k) for k in range(20)}

    # CVOL := SUM(VOL, BARSLAST(ND)+1) — today's cumulative volume.
    cvol = (
        pd.Series(v, index=index).groupby(day, sort=False).cumsum().to_numpy(dtype=np.float64)
    )

    # CR / DRk daily returns (see docs: DCk = close of the day k+1 before).
    cr = c / dc[0] - 1.0
    dr = {k: dc[k] / dc[k + 1] - 1.0 for k in range(20)}

    # PSUM5/PSTD5/PSUM20/PSTD20 over the last 5/20 *completed* days.
    psum5 = sum(dr[k] for k in range(5))
    ss5 = sum(dr[k] * dr[k] for k in range(5))
    pstd5 = np.where(np.isnan(psum5), np.nan, np.sqrt(np.maximum((ss5 - psum5 * psum5 / 5.0) / 4.0, 0.0)))
    psum20 = sum(dr[k] for k in range(20))
    ss20 = sum(dr[k] * dr[k] for k in range(20))
    pstd20 = np.where(
        np.isnan(psum20), np.nan, np.sqrt(np.maximum((ss20 - psum20 * psum20 / 20.0) / 19.0, 0.0))
    )

    # QSUM5/QSTD5/QSUM20/QSTD20 include the current partial day (CR).
    q_obs5 = [cr] + [dr[k] for k in range(4)]
    qsum5 = sum(q_obs5)
    qss5 = sum(x * x for x in q_obs5)
    qstd5 = np.where(np.isnan(qsum5), np.nan, np.sqrt(np.maximum((qss5 - qsum5 * qsum5 / 5.0) / 4.0, 0.0)))
    q_obs20 = [cr] + [dr[k] for k in range(19)]
    qsum20 = sum(q_obs20)
    qss20 = sum(x * x for x in q_obs20)
    qstd20 = np.where(
        np.isnan(qsum20), np.nan, np.sqrt(np.maximum((qss20 - qsum20 * qsum20 / 20.0) / 19.0, 0.0))
    )

    # PV/QV floored at 0.001 (NULL propagates through the guard).
    pv = np.where(np.isnan(pstd20), np.nan, np.maximum(pstd20, 0.001))
    qv = np.where(np.isnan(qstd20), np.nan, np.maximum(qstd20, 0.001))

    # ---- F28..F55 (unscaled raw values) ---------------------------------
    f["f28"] = oi / _guard(ref(oi, 4), floor=1.0) - 1.0
    f["f29"] = oi / _guard(ref(oi, 16), floor=1.0) - 1.0
    f["f30"] = std(c / prev_c - 1.0, 16)
    f["f31"] = v / _guard(oi, floor=1.0)

    # prev_mom* / partial_mom* (vol-normalised, clipped to [-20,20], unscaled)
    for (i_prev, i_part, k) in (
        (32, 33, 3),
        (34, 35, 5),
        (36, 37, 20),
        (38, 39, 60),
        (40, 41, 120),
    ):
        denom_p = pv * np.sqrt(float(k))
        denom_q = qv * np.sqrt(float(k))
        f[f"f{i_prev}"] = np.where(
            np.isnan(dc[k]) | np.isnan(pv),
            np.nan,
            np.clip((dc[0] / dc[k] - 1.0) / denom_p, -20.0, 20.0),
        )
        f[f"f{i_part}"] = np.where(
            np.isnan(dc[k - 1]) | np.isnan(qv),
            np.nan,
            np.clip((c / dc[k - 1] - 1.0) / denom_q, -20.0, 20.0),
        )

    # prev_eff* / partial_eff* (efficiency ratios on the daily close chain)
    def _abs_path(vals: list[np.ndarray]) -> np.ndarray:
        total = np.zeros(n, dtype=np.float64)
        for a, b in zip(vals[:-1], vals[1:]):
            total = total + np.abs(a - b)
        return total

    def _eff(num: np.ndarray, vals: list[np.ndarray], i: str) -> None:
        path = _abs_path(vals)
        f[i] = np.where(np.isnan(path), np.nan, (num) / tdx_max(path, 0.0001))

    _eff(dc[0] - dc[5], [dc[k] for k in range(6)], "f42")  # prev_eff5
    _eff(c - dc[4], [c] + [dc[k] for k in range(5)], "f43")  # partial_eff5
    _eff(dc[0] - dc[20], [dc[k] for k in range(21)], "f44")  # prev_eff20
    _eff(c - dc[19], [c] + [dc[k] for k in range(20)], "f45")  # partial_eff20

    # F46..F49
    f["f46"] = pv
    f["f47"] = qv
    f["f48"] = pstd5 / pv
    f["f49"] = qstd5 / qv

    # F50/F51 open-interest changes (NaN when oi is unavailable)
    f["f50"] = np.where(np.isnan(di[5]), np.nan, di[0] / _guard(di[5], floor=1.0) - 1.0)
    f["f51"] = np.where(np.isnan(di[4]), np.nan, oi / _guard(di[4], floor=1.0) - 1.0)

    # F52/F53 volume ratios
    dv_sum20 = sum(dv[k] for k in range(20))
    f["f52"] = np.where(
        np.isnan(dv_sum20),
        np.nan,
        dv[0] / _guard(dv_sum20 / 20.0, floor=1.0),
    )
    dv_sum19 = sum(dv[k] for k in range(19))
    qvol_sum = cvol + dv_sum19
    f["f53"] = np.where(
        np.isnan(qvol_sum),
        np.nan,
        cvol / _guard(qvol_sum / 20.0, floor=1.0),
    )

    # F54/F55 close-channel positions
    dc20 = np.stack([dc[k] for k in range(20)])  # (20, n)
    path20 = np.abs(np.diff(dc20, axis=0)).sum(axis=0)
    f["f54"] = np.where(
        np.isnan(path20),
        np.nan,
        (dc[0] - np.minimum.reduce(dc20))
        / _guard(np.maximum.reduce(dc20) - np.minimum.reduce(dc20), floor=0.0001),
    )
    stack20 = np.stack([c] + [dc[k] for k in range(19)])  # (20, n)
    path_q = np.abs(np.diff(stack20, axis=0)).sum(axis=0)
    f["f55"] = np.where(
        np.isnan(path_q),
        np.nan,
        (c - np.minimum.reduce(stack20))
        / _guard(np.maximum.reduce(stack20) - np.minimum.reduce(stack20), floor=0.0001),
    )

    # ---- F56..F59 (product id / delivery days / seasonality) -------------
    if cfg["pid_mode"] == "fixed":
        pid = np.full(n, float(cfg["pid_value"]), dtype=np.float64)
    else:  # marginalize: F56 left NaN, evaluator collapses F56 branches
        pid = np.full(n, np.nan, dtype=np.float64)

    # calendar fields (UTC)
    ts = index.tz_convert("UTC") if index.tz is not None else index
    fyear = ts.year.to_numpy(dtype=np.int64)
    fmon = ts.month.to_numpy(dtype=np.int64)
    tday = ts.day.to_numpy(dtype=np.int64)

    f["f56"] = pid
    f["f57"] = _f57(ts, cfg)

    if cfg["seasonal"]:
        sin_tab = np.array([_SEASONAL_SIN[m] for m in range(1, 13)], dtype=np.float64)
        cos_tab = np.array([_SEASONAL_COS[m] for m in range(1, 13)], dtype=np.float64)
        f["f58"] = sin_tab[fmon - 1]
        f["f59"] = cos_tab[fmon - 1]
    else:
        f["f58"] = np.full(n, np.nan, dtype=np.float64)
        f["f59"] = np.full(n, np.nan, dtype=np.float64)

    # ---- assemble --------------------------------------------------------
    out = pd.DataFrame(index=index)
    for i in range(60):
        col = f"f{i}"
        out[col] = np.asarray(f[col], dtype=np.float64)
    out["pid"] = pid
    out["fyear"] = fyear
    out["fmon"] = fmon
    out["tday"] = tday

    barscount_c = barscount(c)
    pid_ok = pid >= 0.0 if cfg["pid_mode"] == "fixed" else np.ones(n, dtype=bool)
    ready = (
        (barscount_c >= float(cfg["ready_min_bars"]))
        & (fyear >= 2000)
        & (fmon >= 1)
        & (fmon <= 12)
        & pid_ok
    )
    out["ready"] = np.asarray(ready, dtype=bool)
    return out


def _f57(ts: pd.DatetimeIndex, cfg: dict) -> np.ndarray:
    """F57 (BDAYS-ADAYS, days to delivery) analogue for crypto.

    Original: integer days from the bar's date to day 1 of the dominant
    contract's delivery month.  Crypto choices (cfg['f57_mode']):

    * "month_end"   — days from the bar's UTC date to the last day of the
      current UTC month (0..30).  Default: a perpetual has no delivery, and
      the monthly boundary is the universal low-frequency phase marker; the
      countdown reaches 0 at the boundary like the original.
    * "quarter_end" — days to the last day of the current UTC quarter
      (dominant contracts deliver on quarterly cycles for many products).
    * "funding"     — fractional days (0..1] to the next 8h funding boundary
      (00:00/08:00/16:00 UTC), the crypto cash-flow analogue of a delivery
      date.
    * "fixed"       — constant cfg['f57_value'].
    """
    mode = cfg["f57_mode"]
    if mode == "fixed":
        return np.full(len(ts), float(cfg["f57_value"]), dtype=np.float64)

    day = ts.normalize()
    if mode == "month_end":
        month_end = day + pd.offsets.MonthEnd(0)
        return (month_end - day).total_seconds().to_numpy(dtype=np.float64) / 86400.0
    if mode == "month_start":
        next_start = day + pd.offsets.MonthBegin(1)
        return (next_start - day).total_seconds().to_numpy(dtype=np.float64) / 86400.0
    if mode == "quarter_end":
        quarter_end = day + pd.offsets.QuarterEnd(0)
        return (quarter_end - day).total_seconds().to_numpy(dtype=np.float64) / 86400.0
    # funding: hours since 00:00 UTC mod 8h -> time left to next boundary
    secs = ts.hour.to_numpy(dtype=np.float64) * 3600.0
    secs += ts.minute.to_numpy(dtype=np.float64) * 60.0 + ts.second.to_numpy(dtype=np.float64)
    to_next = 28800.0 - np.mod(secs, 28800.0)
    return to_next / 86400.0
