# Market Regime Transition Map Strategy (PineIndicators / BOSWaves)

- Source: `strategies/tradingview/market-regime-transition-map-strategy/`
- License/header: Mozilla Public License 2.0.
- Native timeframe: chart.
- Defaults: `fast_len=12`, `slow_len=34`, `eff_len=14`, `atr_len=14`,
  `hist_len=200`, thresholds `x_eff=62`, `x_gap=60`, `x_vol=45`,
  `c_vol=28`, `c_eff=45`, `b_vol=72`, `b_eff=42`, `flat_gap=0.10`,
  `stop_atr=3.0`, `trail_atr=4.0`, `mode=Managed`.
- Pure signals: six-regime map from volatility rank, path-efficiency rank,
  EMA-gap rank; expansion-start up/down signals.
- State machine: regime-exit/stop, long-only default, 3 ATR stop and optional
  4 ATR trail; `PositionState` explicit.
- Tests: long lifecycle and no-lookahead prefix in
  `src/yuka/test_strategies.py`.
- Port file: `src/yuka/strategies/market_regime.py`.
