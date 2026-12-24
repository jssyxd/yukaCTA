# Field guide — Wave 5 data / Nautilus (2026-12-24)

- Holdout start `2025-12-20T00:00:00Z` = **1766188800000 ms**. Do not confuse
  with `1734652800000` (that is 2024-12-20). The governed bar-open timestamp
  must be `< 1766188800000`; the last pre-holdout 1h/4h/1d bar closes exactly
  at the boundary, so a bar-close half-open slice ending at holdout start
  excludes that final pre-holdout boundary bar.
- The working interpreter with pandas/pyarrow/nautilus is
  `/home/da/.local/bin/python`; the `python` shim intercepts and has no pandas.
  The yuka venv path mentioned in older notes no longer exists.
- Bybit public REST requests from this host take ~2 s each. Fetching 9 symbols
  × 3 timeframes is ~20 min serially; funding/OI pagination is ~200 pages per
  symbol for 1h OI. Parallelize across symbols (4–9 workers) and cache aux
  parquet files; a single-symbol OI loop can burn >30 min.
- `data/_raw/bybit_*` contains post-holdout rows; filter them with
  `pyarrow.parquet.read_table(path, filters=[(ts_col, "<", holdout_ms)])` so
  post-holdout rows are never materialized into memory.
- Bybit's native **historical 4h/1d klines before 2022-01-01** disagree with
  its own 1h bars: several dozen bars have close/minor OHLC mismatches and a
  handful have large volume mismatches (BTC max 27×, LINK max 3×). Verified
  live against the API — not a pagination bug. From 2022-01-01 onward OHLC is
  exact and volume matches to ~2e-16. Contract gates post-2022 exactness and
  records pre-2022 audited exceptions.
- `data/_raw` Bybit SOLUSDT funding/OI starts 2021-06-29 while SOLUSDT linear
  klines start 2021-10-15; the governed loader intersects on bar timestamps so
  this is harmless, but don't infer listing dates from aux files.
- cryptohftdata `bybit/<date>/<hour>/<SYM>_{trades,orderbook}.parquet` are
  zstd-compressed parquet (not plain). The `.venv` lacks `zstandard`; use the
  system `/usr/bin/zstd -d` or `pyarrow` after decompression. `orderbook` is
  incremental level updates with **no snapshot** and ~6M rows/hour; replay from
  an empty book gives reliable spread/top-of-book but only approximate depth.
- Wave 5 Nautilus timing/visibility/boundary MTM and share-ledger parity pass
  on BTCUSDT and XRPUSDT for 1h and 4h (net-return/Sharpe/turnover diffs 0.0).
  No boundary-MTM bug was found in `src/yuka/nautilus/ledger.py`.
