# Smart Trend Candles Strategy (PineIndicators / tradewsamet)

- Source: `strategies/tradingview/smart-trend-candles-strategy/`
- License/header: Mozilla Public License 2.0.
- Native timeframe: chart.
- Defaults: `mode=Managed`, `sens_opt=Balanced`, `mem_mult=1.2`,
  `mem_decay=0.85`, `min_stop=0.5`, `risk_pct=1.0`, `trend_len=200`;
  sensitivity presets Fast/Balanced/Smooth/Swing.
- Pure signals: mirrored trend engine; trend flips when close moves a
  volatility-scaled distance from the extreme, distance adapts to largest
  pullback with memory decay; ATR invalidation line.
- State machine: next-open flip entries/exits, fixed stop at flip-bar
  invalidation; `PositionState`; long-only/default direction per Pine.
- No lookahead: prefix invariance tested on synthetic flip fixture.
- Port file: `src/yuka/strategies/smart_trend.py`.
