# Bitcoin Momentum Strategy (ZenAndTheArtOfTrading)

- Source: `strategies/tradingview/bitcoin-momentum-strategy-zenandtheartoftrading/`
- License/header: Mozilla Public License 2.0 (2026-12-22 fetch).
- Native timeframe: chart; uses weekly EMA(20) and ATR(5).
- Defaults: `ema_length=20`, `atr_length=5`, `trail_lookback=7`, `trail_mult=0.2`.
- Pure signals (`compute_signals`): ATR(5), EMA(20), weekly EMA(20) aligned
  with lookahead off (last completed weekly close only), bullish/caution flags,
  swing-high/ATR trailing reference. No symbol ID feature.
- State machine (`run`): long-only next-open entry/exit, ratcheting ATR trailing
  stop, caution condition tightens risk; `PositionState` records position/stop.
- Causal/repaint check: weekly values only visible after weekly close; tests in
  `src/yuka/test_strategies.py` verify prefix invariance and signal timestamps.
- Port file: `src/yuka/strategies/bitcoin_momentum.py`.
