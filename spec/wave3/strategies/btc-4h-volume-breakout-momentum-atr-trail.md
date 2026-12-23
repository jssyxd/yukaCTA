# BTC 4h Volume Breakout Momentum [ATR Trail] (Algonney)

- Source: `strategies/tradingview/btc-4h-volume-breakout-momentum-atr-trail/`
- License: TradingView public script; no license header in source.
- Native timeframe: 4h; daily EMA(200) filter.
- Defaults: `atr_len=24`, `big_mult=1.5`, `vol_len=24`, `vol_mult=2.0`,
  `stop_mult=2.0`, `trail_mult=3.0`, `ema_len_d=200`, `risk_pct=2.5`,
  `max_lev=5.0`, long+short enabled.
- Pure signals: ATR(24), volume SMA(24), breakout candle body relative to ATR,
  daily EMA(200) risk-off filter.
- State machine: next-open fill, ATR trailing stop, long/short; 4h values are
  visible only at/after the 4h close. `run_on_1h` aligns 4h state to 1h bars
  with mid-bucket rows retaining the previous completed 4h value.
- Tests: gap-through stop, next-open entry, 4h/1h visibility in
  `src/yuka/test_strategies.py`.
- Port file: `src/yuka/strategies/btc_volume_breakout.py`.
