# Stair Reversal Ladder Strategy (PineIndicators / BullByte)

- Source: `strategies/tradingview/stair-reversal-ladder-strategy/`
- License/header: Mozilla Public License 2.0.
- Native timeframe: chart.
- Defaults: `look_bars=20`, `atr_len=14`, `rung_atr=0.75`, `pace_rungs=2`,
  `tire_mult=2.0`, `tire_min=3`, `fresh_mult=1.25`, `idle_bars=40`,
  `max_rungs=30`, `stop_atr=3.0`, `mode=Managed`.
- Pure signals: prior N-bar breakout starts equal-ATR ladder; first rungs set
  pace; slow rung marks TIRING; close back through last completed rung after
  tiring is TURN; fixed 3 ATR stop.
- State machine: next-open new-ladder entries/exits, ladder state and stop
  tracked explicitly; tests cover TURN transition and no-lookahead prefix.
- Port file: `src/yuka/strategies/stair_reversal.py`.
