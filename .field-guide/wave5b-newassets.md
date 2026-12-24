# Field guide — Wave 5b: rule strategies on five new governed assets (2026-12-24)

Worker `w5b-newassets`. Durable learnings; append-only, dated.

- **`tools/run_wave5_matrix.py` cannot be pointed at a new ledger from the CLI.**
  `ROUND_ID` and `LEDGER` are module constants (`wave5-matrix`,
  `spec/trials/wave5_matrix.jsonl`); `--out-dir` and `--records-dir` only redirect
  the matrix outputs and the round records. Any wave that must not touch the
  previous wave's ledger has to run a patched copy of the runner. Patch used
  here: `ROUND_ID`, `LEDGER`, and `PRIOR_N_TRIALS` (see
  `reports/wave5b/commands.log` for the exact diff).
- **A fresh ledger silently understates the Credal search size.** `_total_trials()`
  is `PRIOR_N_TRIALS + rows in LEDGER`. Start a new ledger with the old prior and
  the deflation is flattered by however many trials the previous wave already
  ran. Wave 5b therefore set `PRIOR_N_TRIALS = 457 + 644 = 1101`, and the round
  records show `n_trials` climbing 1,113 -> 1,790. Total search size after this
  round: 1,791.
- **The five "new" assets are not new data problems, they are new cost problems.**
  On 4h the cost ladder is almost flat (smart-trend / XRPUSDT: +1.15 at 0.5x to
  +0.97 at 3x) because 4h turnover is ~0.02/bar; on 1h the same strategy family
  decays from +0.17 to -1.92 across the ladder. Compare ladder slopes, not point
  Sharpes, when transferring a 1h result to 4h or the reverse.
- **Transfer failure looks like a strategy that was strong on four assets and is
  negative on five.** `btc-4h-volume-breakout-momentum-atr-trail` went from a
  +1.222 mean net Sharpe (4/4 positive) on BTC/ETH/BNB/SOL to -0.278 (1/5
  positive, mean *gross* -0.162) on XRP/DOGE/ADA/LINK/AVAX. The gross-negative
  sign is the tell: it is not a cost problem.
- **Zero-trade folds are silent dilution, not errors.** 14 of 60 1h slices and 9
  of 45 4h slices for `bitcoin-momentum-strategy-zenandtheartoftrading` have
  `n_trades = 0` and `profit_factor = nan`; the slice still reports `status: ok`
  and `reconciled: true`. Count `n_trades == 0` per strategy before believing a
  pooled Sharpe for a sparse signal.
- **One 4h fold carries the pooled number.** `fold_03` (test window ending in
  early 2024) returns +257.8 % / +218.8 % / +190.3 % on AVAXUSDT for three
  different strategies with fold Sharpes near 7. Any 4h pooled point Sharpe in
  this wave is partly that single window; the monthly-cluster bootstrap LCB is
  the honest read, and it is negative or near zero almost everywhere.
- **Kurtosis, not Sharpe, flags the blowups.** Pooled OOS excess kurtosis hits
  738.5 (market-regime / XRPUSDT / 1h) and 446.0 (bitcoin-momentum / XRPUSDT /
  4h) while the point Sharpes look unremarkable.
- **The Wave 5b round changed no conclusion but did narrow the family.** All 60
  pooled records are `reject` with adjusted p = 1.0 and S_worst below -2.4, as
  were all 28 Wave 5 records per timeframe. What survives directionally on the
  new assets: `market-regime-transition-map-strategy`,
  `smart-trend-candles-strategy`, `stair-reversal-ladder-strategy` (positive mean
  net *and* gross at both timeframes, at roughly half the original magnitude).
- **`YUKA_LAKE_DIR` is now honoured by the Nautilus bar loader**
  (`src/yuka/nautilus/bars.py`, explicit arg > env > default), so the earlier
  Wave 5 note that the adapter is pinned to the 4-symbol lake no longer blocks
  adding symbols. With `YUKA_LAKE_DIR=data/wave5/governed` the five new assets
  load and every fold frame is non-empty.
- **Shell hygiene for these runs:** `tee` into a directory that the Python
  process has not created yet fails at shell start and leaves no log (the 1h run
  lost its stdout log this way; the artefacts were still written). And
  `pgrep -f <script>` inside a `bash -c` that contains the same string matches
  its own command line, so a "wait for the run to finish" loop never exits —
  match on a pattern the wrapper does not contain, or wait on the harness
  monitor instead.
