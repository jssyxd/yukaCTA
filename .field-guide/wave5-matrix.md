# Field guide — Wave 5 rolling matrix (2026-12-24)

Worker `w5-matrix`. Durable learnings; append-only, dated.

- **The `nautilus_trader` fill model is unseeded, so a backtest is not
  bit-reproducible across processes.** `nautilus_trader/backtest/models/fill.pyx`
  calls `random.seed()` (OS entropy) when `random_seed is None`, and
  `make_probability_book` then branches on `random.random() < 0.5` to decide
  "fill at best price" vs the next book level. Our adapter
  (`src/yuka/nautilus/strategy.py`) never sets `random_seed`, so the fill
  price (and sometimes the trade count) varies between runs of the *same*
  slice. Symptom: the reconciliation against the share ledger
  (`full_strategy.diffs.n_trades_abs`) occasionally shows 1–2 extra trades and
  `sharpe_abs` ~0.05 in an otherwise clean slice. Wave 5 hit this on 25 of 336
  1h slices in one run and on 0 in the next, with a targeted 3×12-fold re-run
  reproducing zero failures. Fix for a future wave: pass a fixed
  `random_seed` to the venue config, or relax `RECON_TOLERANCE["n_trades_abs"]`
  and compare fills instead of counts. Until then, treat a single-slice
  reconciliation failure as *flaky* and re-run it before believing it.
- **A pooled number that equals one fold's number is a bug, not a result.**
  The first draft of `tools/run_wave5_matrix.py` printed an ML pooled Sharpe
  identical to fold 0's Sharpe (`2.186859` for `yuka_lgbm_4h` BTCUSDT): the
  pooled return list had only the first fold in it. The rewritten runner pools
  all folds (`n_bars_oos = 9 x 360 = 3,240` for 4h) and the honest value is
  **-0.99**. Verify `data.n_bars_oos` and `len(performance.subwindows)` in
  every round record before quoting a pooled Sharpe.
- **Credal's `n_trials` must be the *running total* of the ledger, not the
  prior round's number.** Wave 4 ended at 457. Wave 5 added 644 rows
  (every strategy x symbol x fold plus pooled rows) and the pooled records
  must declare ~1,101, otherwise the deflated Sharpe is flattered. The runner
  now counts ledger rows at record time (`_total_trials()`).
- **The `tools/rolling_splits.py` schedule leaves the tail of the sample
  unused.** Its rolling rule ("next train ends at the previous test end")
  with 1h train 4320 / val 720 / test 1440 produces 12 folds that stop around
  2024-06 and never reach 2025-12. Wave 5 adds a *stride*: the train end
  advances by a fixed stride so the last test window ends at the last
  pre-holdout bar. The stride is kept larger than `gap + val + gap + test`
  so test windows never overlap and no fold trains on data that a previous
  fold published as OOS test.
- **The Wave 5 4h dataset parquet is byte-identical to the Wave 4 one**
  (sha256 `d1867e380c72aa59aefa603073d6fdb411461849840392ceeef7af254d4c09ca`).
  Same features, same symbols, same pre-holdout cut. Wave 5 changed the
  *fold schedule*, not the features — a useful consistency check, and a
  reminder that a "new dataset" label can hide a reused artifact.
- **The two governed lakes agree bit-for-bit on the overlap, but only one of
  them can be backtested.** `data/wave5/governed` (worker `w5-data`) has
  10 symbols and starts 2020-03-25 (50,294 pre-holdout 1h bars for BTCUSDT);
  the lake the Nautilus adapter reads has 4 symbols from 2021-12-21. The
  35,020 overlapping 1h bars match to 0.0 absolute difference on
  open/high/low/close/volume, so the data is not in conflict — but
  `src/yuka/nautilus/bars.py` hard-codes the old lake path, and that file is
  outside the matrix worker's ownership. Adding symbols or the extra 1.6
  years to the matrix requires repointing that loader first.
- **The lake contains rows *after* the holdout end.** The holdout window is
  `[2025-12-20, 2026-12-20]`, but the old lake runs to 2026-12-22. Any future
  wave that filters on `holdout_end` instead of `holdout_start` will read two
  days of post-holdout bars; the wave-5 builders cut at `holdout_start`
  only, which is the stricter and correct rule.
- **Full-size LightGBM signals blow up the compounding account on SOLUSDT.**
  `equity must stay positive (compounding account)` on 1h fold 4 and 4h folds
  1 and 3 of `yuka_lgbm`/SOLUSDT: the student model's near-continuous position
  flips plus taker costs compound the account below zero inside a single
  fold. This is a real result about the signal, not a harness bug; the slice
  is recorded as an error and the pooled candidate uses the surviving folds.
- **Kaggle CLI works here with the file token.** `env -u KAGGLE_API_TOKEN
  kaggle ...` makes `~/.kaggle/access_token` effective; `kaggle datasets
  create` + `kaggle kernels push` + `kaggle kernels status` +
  `kaggle kernels output` ran clean for both timeframes, and the private
  kernels finished in minutes. No quota or network blocker; no local
  fallback was needed. Note `kaggle datasets list -m "<text>"` is not a valid
  flag combination in kaggle 2.2.4 — use `kaggle datasets files <id>` to
  prove a private dataset exists.
- **Monthly-cluster bootstrap needs the per-bar timestamps, not just the
  returns.** `run_slice` returns the return vector; the timestamps come from
  the fold's `wrangle_frame` index. With 1h (12 folds x 1,440 bars) the
  pooled sample covers 35 calendar months and 4h covers 28 — both above the
  6-cluster floor, so the LCBs are not underpowered. Below 6 clusters the
  module flags `underpowered` instead of pretending to be a bound.
