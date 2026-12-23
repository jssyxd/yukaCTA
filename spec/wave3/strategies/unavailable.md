# Unavailable TradingView sources

These three candidates returned `status=unavailable` from `tools/fetch_tradingview.py`
on 2026-12-22. Pages are public but Pine source access is protected
(`has_access=false`; Pine Facade HTTP 401). No code was guessed or fetched.

- `ag-btc-momentum-48-h1-v2`: `has_access=false`, access=2, 401.
- `crypto-momentum-rotation-strategy`: `has_access=false`, access=3,
  paid `script_terms`, 401.
- `btc-volatility-aligned-momentum-engine`: `has_access=false`, access=2, 401.

Evidence: `strategies/tradingview/index.json` and each folder's `meta.json`.
