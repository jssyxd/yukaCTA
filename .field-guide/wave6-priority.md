# Field guide — Wave 6 priority matrix (2026-12-24)

Worker `w6-priority`. Durable learnings; append-only, dated. Research only:
nothing promoted, sealed holdout `2025-12-20T00:00:00Z` never read.

- **Wave 5 fold files are timestamp contracts, not bar-index contracts for the
  Wave 5 governed lake.** `reports/wave5/folds_1h.json` and `folds_4h.json`
  describe tests on `data/wave5/governed` (which starts 2020-03-25 and has
  50,294 pre-holdout 1h bars for BTCUSDT), while the fold `*_start/_end`
  indices were produced on the older 35,019-bar lake. Always index by the
  fold's `*_ts` timestamps (and verify `test_end_ts < 2025-12-20T00:00:00Z`);
  the timestamps are identical across the two lakes and keep results
  comparable with Wave 5/5b.
- **Compute the strategy signal on the full pre-holdout history, then slice
  validation/test.** `smart_trend_candles` has `WARM = 210` bars, longer than
  a 4h validation window (180 bars); computing the signal inside the window
  would silently zero out most or all of it. `run_wave6_priority.py` caches
  each `(symbol, timeframe, strategy, candidate)` position series on the full
  history and reindexes it to each window.
- **`sizing="vol_target"` inside `run_slice` warms up on the sliced window.**
  `realised_volatility` uses `min_periods = max(4, vol_window // 4)`, so with
  the default 720-bar window a 1h fold is flat for its first 180 bars and a 4h
  fold for its first 180 bars. Wave 6 therefore pre-registered
  timeframe-matched `vol_window` values: 720 bars on 1h and 180 bars on 4h
  (about 7.5 days of warm-up in both cases).
- **Vol-target sizing changes Sharpe through exposure timing, not just
  scaling.** With `max_leverage=1.0` and `target_vol=0.10`, the leverage cap
  binds in low-vol regimes and the position is cut in high-vol regimes, so
  point Sharpe is not scale-invariant. In Wave 6 it cut 9-asset mean max
  drawdown roughly 6-10x in every family (e.g. `market_regime_1h` -0.2385 ->
  -0.0353) but did not uniformly improve point Sharpe (`market_regime_1h`
  0.8242 -> 0.7390; `smart_trend_1h` 0.8120 -> 0.7111; `smart_trend_4h`
  0.5626 -> 0.5722). Report both `full` and `vol_target`; do not present the
  overlay as free improvement.
- **Validation-only selection helped 1h and failed on 4h.** With the same
  4-candidate grid per strategy (`market_regime`: default / fast 8-24 / slow
  16-48 / x_loose; `smart_trend`: Balanced / Fast / Smooth / Swing), Wave 6
  improved `market_regime_1h` mean point Sharpe 0.7539 -> 0.8242 and
  `smart_trend_1h` 0.4708 -> 0.8120 (9/9 positive, 4/9 positive LCB on
  `full`), while `market_regime_4h` fell 0.6656 -> 0.5186 and
  `smart_trend_4h` 0.6133 -> 0.5626. The 4h validation windows are only 180
  bars (28 monthly clusters pooled), and selection was spread across all four
  candidates; validation-only selection is not a fix for a weak 4h sample.
- **A `vol_target` fold has many more Nautilus trades than `full`.** The target
  fraction changes every bar as realised vol moves, so the adapter rebalances
  small quantities continuously: `smart_trend_1h` BTCUSDT pooled trades went
  from 434 (`full`) to 7,710 (`vol_target`). Reconciliation still passed on
  every slice; do not compare raw `n_trades` across sizing variants as if
  turnover were identical.
- **Zero-trade folds are real and are not errors.** 27 of 756 fold rows (all
  `market_regime_4h`) had `n_trades = 0`, `max_drawdown = 0`, `profit_factor`
  undefined (blank CSV cell) and remained `status=ok`, `reconciled=true`.
  Keep them in the pooled sample; do not silently drop flat windows.
- **New ledger, full search size.** Prior ledger rows were 1,796 (`w2-btc` 348,
  `wave3_4h` 36, `wave4_4h` 28, `wave5_matrix` 644, `wave5_rdagent` 50,
  `wave5b_matrix` 690). `tools/run_wave6_priority.py` starts
  `spec/trials/wave6_priority.jsonl` with `round_id=wave6-priority` and counts
  validation-candidate rows (1,512), test-fold rows (756) and pooled rows (72)
  as trials: 4,136 total at finish. All 72 Credal verdicts are `reject`.
- **Nautilus reconciliation flakiness is still present; retry and record.**
  Wave 5's field guide noted the unseeded fill model. The runner retries a
  failed slice once (`MAX_RECON_ATTEMPTS=2`) and records `recon_attempts`; on
  this run all 756 slices reconciled on the first attempt (0 error rows), so
  no retry was needed.
- **Shell redirect hygiene repeated:** create `reports/wave6/priority/` before
  redirecting logs into it (`tee`/`>` fail before Python starts if the parent
  directory does not exist), and wait on the actual Python PID with an
  anchored `pgrep` instead of a `pgrep -f` pattern that matches the wrapper
  shell.
