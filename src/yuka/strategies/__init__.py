"""Causal ports of the Wave 3 TradingView open-source strategies.

Registry keys are the ``strategies/tradingview`` slugs.  Every implemented
module exposes pure causal ``compute_signals(bars, params=None)`` and an
explicit execution state machine ``run(bars, params=None)``.  Signal frames
contain numeric/boolean features only; no symbol identifier is emitted.
"""

from __future__ import annotations

import pandas as pd

from . import (
    bitcoin_momentum,
    btc_mean_reversion,
    btc_volume_breakout,
    market_regime,
    smart_trend,
    stair_reversal,
)

__all__ = [
    "REGISTRY",
    "get_strategy",
    "list_strategies",
    "compute_signals",
    "run_strategy",
    "feature_frame",
]

REGISTRY = {
    bitcoin_momentum.SLUG: {
        "slug": bitcoin_momentum.SLUG,
        "title": "Bitcoin Momentum Strategy",
        "author": "ZenAndTheArtOfTrading",
        "url": "https://www.tradingview.com/script/Tce7SnL7-Bitcoin-Momentum-Strategy/",
        "source_sha256": bitcoin_momentum.SOURCE_SHA256,
        "native_timeframe": bitcoin_momentum.NATIVE_TIMEFRAME,
        "status": "fetched",
        "module": bitcoin_momentum,
    },
    btc_volume_breakout.SLUG: {
        "slug": btc_volume_breakout.SLUG,
        "title": "BTC 4h Volume Breakout Momentum [ATR Trail]",
        "author": "Algonney",
        "url": "https://www.tradingview.com/script/bdncbD5T-BTC-4h-Volume-Breakout-Momentum-ATR-Trail/",
        "source_sha256": btc_volume_breakout.SOURCE_SHA256,
        "native_timeframe": btc_volume_breakout.NATIVE_TIMEFRAME,
        "status": "fetched",
        "module": btc_volume_breakout,
    },
    btc_mean_reversion.SLUG: {
        "slug": btc_mean_reversion.SLUG,
        "title": "BTC Mean Reversion - RSI + Bollinger",
        "author": "connorgeary150",
        "url": "https://www.tradingview.com/script/95JBkzXV-BTC-Mean-Reversion-RSI-Bollinger/",
        "source_sha256": btc_mean_reversion.SOURCE_SHA256,
        "native_timeframe": btc_mean_reversion.NATIVE_TIMEFRAME,
        "status": "fetched",
        "module": btc_mean_reversion,
    },
    market_regime.SLUG: {
        "slug": market_regime.SLUG,
        "title": "Market Regime Transition Map Strategy [BOSWaves/PineIndicators]",
        "author": "PineIndicators",
        "url": "https://www.tradingview.com/script/sC964a3T-Market-Regime-Transition-Map-Strategy-BOSWaves-PineIndicators/",
        "source_sha256": market_regime.SOURCE_SHA256,
        "native_timeframe": market_regime.NATIVE_TIMEFRAME,
        "status": "fetched",
        "module": market_regime,
    },
    smart_trend.SLUG: {
        "slug": smart_trend.SLUG,
        "title": "Smart Trend Candles Strategy [tradewsamet X PineIndicators]",
        "author": "PineIndicators",
        "url": "https://www.tradingview.com/script/30IluTI7-Smart-Trend-Candles-Strategy-tradewsamet-X-PineIndicators/",
        "source_sha256": smart_trend.SOURCE_SHA256,
        "native_timeframe": smart_trend.NATIVE_TIMEFRAME,
        "status": "fetched",
        "module": smart_trend,
    },
    stair_reversal.SLUG: {
        "slug": stair_reversal.SLUG,
        "title": "Stair Reversal Ladder Strategy [BullByte X PineIndicators]",
        "author": "PineIndicators",
        "url": "https://www.tradingview.com/script/iyNAS66o-Stair-Reversal-Ladder-Strategy-BullByte-X-PineIndicators/",
        "source_sha256": stair_reversal.SOURCE_SHA256,
        "native_timeframe": stair_reversal.NATIVE_TIMEFRAME,
        "status": "fetched",
        "module": stair_reversal,
    },
    "ag-btc-momentum-48-h1-v2": {
        "slug": "ag-btc-momentum-48-h1-v2",
        "title": "AG | BTC Momentum-48 | H1 | v2",
        "author": "TheGoldenCircle",
        "url": "https://in.tradingview.com/script/tzuBDghI-AG-BTC-Momentum-48-H1-v2/",
        "source_sha256": None,
        "native_timeframe": "1h",
        "status": "unavailable",
        "module": None,
    },
    "crypto-momentum-rotation-strategy": {
        "slug": "crypto-momentum-rotation-strategy",
        "title": "Crypto Momentum Rotation Strategy",
        "author": "TradingClue",
        "url": "https://www.tradingview.com/script/lqVKZssy-Crypto-Momentum-Rotation-Strategy/",
        "source_sha256": None,
        "native_timeframe": "chart",
        "status": "unavailable",
        "module": None,
    },
    "btc-volatility-aligned-momentum-engine": {
        "slug": "btc-volatility-aligned-momentum-engine",
        "title": "BTC Volatility Aligned Momentum Engine",
        "author": "exlux",
        "url": "https://www.tradingview.com/script/K0LVfw5K-BTC-Volatility-Aligned-Momentum-Engine/",
        "source_sha256": None,
        "native_timeframe": "1D",
        "status": "unavailable",
        "module": None,
    },
}


def list_strategies(status: str | None = None) -> list[str]:
    return [
        slug
        for slug, meta in REGISTRY.items()
        if status is None or meta["status"] == status
    ]


def get_strategy(slug: str) -> dict:
    if slug not in REGISTRY:
        raise KeyError(f"unknown strategy slug: {slug}")
    meta = REGISTRY[slug]
    if meta["module"] is None:
        raise ValueError(f"strategy source unavailable: {slug}")
    return meta


def compute_signals(
    slug: str, bars: pd.DataFrame, params: dict | None = None
) -> pd.DataFrame:
    meta = get_strategy(slug)
    return meta["module"].compute_signals(bars, params)


def run_strategy(
    slug: str, bars: pd.DataFrame, params: dict | None = None
) -> pd.DataFrame:
    meta = get_strategy(slug)
    return meta["module"].run(bars, params)


def feature_frame(
    bars: pd.DataFrame, slugs: list[str] | None = None, params: dict | None = None
) -> pd.DataFrame:
    """Concatenate prefixed pure signal features for implemented strategies.

    The 4h volume-breakout strategy is emitted as 4h-close-aligned columns on
    the input index: continuous fields forward-filled from completed 4h closes
    and event fields true only at the 4h close row.  No symbol ID is added.
    """
    if not isinstance(bars.index, pd.DatetimeIndex) or bars.index.tz is None:
        raise ValueError("bars must have a tz-aware DatetimeIndex")
    slugs = slugs or list_strategies(status="fetched")
    frames = {}
    for slug in slugs:
        meta = get_strategy(slug)
        if slug == btc_volume_breakout.SLUG:
            frame = btc_volume_breakout.run_on_1h(bars, params)
            drop = {"open", "high", "low", "close", "volume"}
            frame = frame.drop(columns=[c for c in frame.columns if c in drop])
        else:
            frame = meta["module"].compute_signals(bars, params)
        prefix = slug
        for col in frame.columns:
            frames[f"{prefix}__{col}"] = frame[col].to_numpy()
    return pd.DataFrame(frames, index=bars.index)
