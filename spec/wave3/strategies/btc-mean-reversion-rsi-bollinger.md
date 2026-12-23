# BTC Mean Reversion - RSI + Bollinger (connorgeary150)

- Source: `strategies/tradingview/btc-mean-reversion-rsi-bollinger/`
- License: open source per user screen; source header has no restrictive terms.
- Native timeframe: chart.
- Defaults: `rsi_len=14`, `bb_len=20`, `bb_mult=2.0`, `use_shorts=True`,
  `time_filter=True` (24/7 Bybit perpetual makes session filter a no-op).
- Pure signals: RSI(14), SMA(20) +/- 2 population-std Bollinger bands,
  crossovers for entries/exits.
- State machine: market orders at bar close fill at next open; long/short
  optional. No symbol ID.
- Tests: long/short transitions and prefix invariance in
  `src/yuka/test_strategies.py`.
- Port file: `src/yuka/strategies/btc_mean_reversion.py`.
