# TradingView strategy harvest

Updated: 2026-12-22 UTC. Fetcher: `tools/fetch_tradingview.py`.
Each strategy has its own folder under `strategies/tradingview/<slug>/` with `meta.json` and, when the public Pine source is accessible, exactly one `<slug>.pine` file.

| # | Folder | Title | Source status | Notes |
|---|---|---|---|---|
| 1 | `bitcoin-momentum-strategy-zenandtheartoftrading/` | Bitcoin Momentum Strategy | fetched, 78 lines | MPL-2.0 header; HTF EMA + ATR ratchet trailing stop |
| 2 | `btc-4h-volume-breakout-momentum-atr-trail/` | BTC 4h Volume Breakout Momentum [ATR Trail] | fetched, 209 lines | open access; volume breakout + ATR trail |
| 3 | `smart-trend-candles-strategy/` | Smart Trend Candles Strategy | fetched, 492 lines | MPL-2.0 header; ATR-adaptive trend flip |
| 4 | `stair-reversal-ladder-strategy/` | Stair Reversal Ladder Strategy | fetched, 521 lines | MPL-2.0 header; ATR ladder reversal |
| 5 | `btc-mean-reversion-rsi-bollinger/` | BTC Mean Reversion - RSI + Bollinger | fetched, 55 lines | open source; RSI + BB baseline |
| 6 | `market-regime-transition-map-strategy/` | Market Regime Transition Map Strategy | fetched, 470 lines | MPL-2.0 header; path efficiency + ATR + regime |
| 7 | `ag-btc-momentum-48-h1-v2/` | AG \| BTC Momentum-48 \| H1 \| v2 | unavailable | `has_access=false`, `access=2`; Pine Facade HTTP 401 |
| 8 | `crypto-momentum-rotation-strategy/` | Crypto Momentum Rotation Strategy | unavailable | `has_access=false`, `access=3`; paid `script_terms`; HTTP 401 |
| 9 | `btc-volatility-aligned-momentum-engine/` | BTC Volatility Aligned Momentum Engine | unavailable | `has_access=false`, `access=2`; HTTP 401 |

The three unavailable scripts are public pages but paywalled/invite-protected source. The fetcher does not bypass access control; `meta.json` records the URL, author, description, script id, and failure evidence. The user-supplied candidate #2 matches the already-fetched `btc-4h-volume-breakout-momentum-atr-trail` folder, so it is not duplicated. License/redistribution restrictions apply; do not commit source where the license forbids it.

Re-run all or selected slugs:

```bash
python tools/fetch_tradingview.py
python tools/fetch_tradingview.py --slugs smart-trend-candles-strategy stair-reversal-ladder-strategy
```
