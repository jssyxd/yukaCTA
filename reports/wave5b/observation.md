# Wave 5b Observation — transfer of the Wave 5 rule strategies to five new governed assets

Worker `w5b-newassets`. Research iteration only: **nothing is promoted**, no parameter or
threshold was tuned on test, and no row at or after the sealed holdout
`2025-12-20T00:00:00Z` was read (last test bar closes `2025-12-19T18:00:00Z` on 1h and
`2025-12-19T08:00:00Z` on 4h; the governed lake itself stops at the holdout start).

## What was run

Same harness as Wave 5 (`tools/run_wave5_matrix.py`), same folds
(`reports/wave5/folds_1h.json` = 12 folds, `reports/wave5/folds_4h.json` = 9 folds),
same cost ladder (0.5x/1x/1.5x/2x/3x + gross), same monthly-cluster bootstrap LCB
(2000 iterations, seed 20261224), same Credal review, on the five assets that were
expanded into `data/wave5/governed` but never used in the original 4-symbol matrix:
XRPUSDT, DOGEUSDT, ADAUSDT, LINKUSDT, AVAXUSDT. `--skip-ml`: rule strategies only.

The six ported rule strategies are unchanged, so this is a pure transfer test.

Runner note: `tools/run_wave5_matrix.py` hard-codes `ROUND_ID = "wave5-matrix"` and
`LEDGER = spec/trials/wave5_matrix.jsonl`, so the stock script would have appended to the
original Wave 5 ledger. A patched copy was used instead
(`/tmp/yuka_wave5b/run_wave5b_matrix.py`, diff in `reports/wave5b/commands.log`):
`ROUND_ID = "wave5b-matrix"`, `LEDGER = spec/trials/wave5b_matrix.jsonl`, and
`PRIOR_N_TRIALS = 1101` (= wave-4 prior 457 + the 644 trial rows already in
`spec/trials/wave5_matrix.jsonl`) so the Credal deflation still sees the full search size.
Original Wave 5 artefacts were verified unchanged (md5 of `spec/trials/wave5_matrix.jsonl`
and `reports/wave5/rounds/verdicts.json` identical before and after).

## Fold / slice counts

| timeframe | folds | strategies | assets | slices expected | slices run | pooled records |
|---|---:|---:|---:|---:|---:|---:|
| 1h | 12 | 6 | 5 | 360 | 360 | 30 |
| 4h | 9 | 6 | 5 | 270 | 270 | 30 |

## ok / reconciled / error

| timeframe | slices | ok | reconciled | error | pooled verdicts |
|---|---:|---:|---:|---:|---:|
| 1h | 360 | 360 | 360 | 0 | 30 |
| 4h | 270 | 270 | 270 | 0 | 30 |

No slice failed, and every slice reconciled against the event-driven share ledger.
All 60 pooled records carry `purge_applied: true`, 49-bar purge/embargo, and
`n_bars_oos` = 12 x 1440 = 17,280 (1h) / 9 x 360 = 3,240 (4h).

### Blowups and degenerate slices that are visible

- **Zero-trade folds.** `bitcoin-momentum-strategy-zenandtheartoftrading` never enters on
  14 of its 60 1h slices and 9 of its 45 4h slices (`n_trades = 0`, `profit_factor = nan`).
  `market-regime-transition-map-strategy` adds 6 zero-trade 4h slices. These are real
  flat-signal slices, not errors — but they mean the pooled number for those pairs is
  diluted by periods where the strategy is simply absent.
- **Fat tails.** Excess kurtosis of the pooled OOS returns reaches 738.5
  (`market-regime-transition-map-strategy` / XRPUSDT / 1h), 641.5
  (`bitcoin-momentum...` / XRPUSDT / 1h), 446.0 (`bitcoin-momentum...` / XRPUSDT / 4h) and
  309.0 (`btc-4h-volume-breakout...` / DOGEUSDT / 1h). The bootstrap LCB, not the point
  Sharpe, is the number to read for these.
- **One fold dominates 4h.** `fold_03` on 4h produces +257.8 % / +218.8 % / +190.3 %
  total return (AVAXUSDT, three different strategies) with fold Sharpes near 7. Every
  4h pooled point Sharpe is therefore partly a single-window trend artefact.
- **Deep single-fold drawdowns.** Worst 4h folds: -63.1 % (mean-reversion / AVAXUSDT),
  -62.2 % (mean-reversion / ADAUSDT), -57.3 % (mean-reversion / XRPUSDT).
- **Negative gross Sharpes exist at fold level**: 155 of 360 1h slices and 130 of 270 4h
  slices have a negative zero-cost Sharpe, so cost is not the whole story.

## Pooled results — 1h

Point Sharpe is the pooled net (1x cost) Sharpe; LCB is the 5th percentile of the
monthly-cluster bootstrap; S_worst is the Credal worst-case lower Sharpe.

| strategy | asset | point Sharpe | LCB Sharpe | clusters | S_worst | DSR | verdict |
|---|---|---:|---:|---:|---:|---:|---|
| market-regime-transition-map-strategy | LINKUSDT | +1.100 | +0.371 | 35 | -2.408 | 0.0379 | reject |
| smart-trend-candles-strategy | AVAXUSDT | +1.075 | -0.058 | 35 | -2.478 | 0.0328 | reject |
| stair-reversal-ladder-strategy | LINKUSDT | +0.939 | +0.009 | 35 | -2.618 | 0.0206 | reject |
| smart-trend-candles-strategy | LINKUSDT | +0.811 | -0.158 | 35 | -2.740 | 0.0135 | reject |
| btc-4h-volume-breakout-momentum-atr-trail | LINKUSDT | +0.770 | -0.104 | 35 | -2.748 | 0.0130 | reject |
| market-regime-transition-map-strategy | XRPUSDT | +0.715 | -0.611 | 35 | -2.676 | 0.0113 | reject |
| smart-trend-candles-strategy | XRPUSDT | +0.637 | -0.456 | 35 | -2.862 | 0.0074 | reject |
| btc-mean-reversion-rsi-bollinger | ADAUSDT | +0.481 | -0.439 | 35 | -3.059 | 0.0041 | reject |
| smart-trend-candles-strategy | DOGEUSDT | +0.395 | -0.613 | 35 | -3.148 | 0.0026 | reject |
| btc-mean-reversion-rsi-bollinger | DOGEUSDT | +0.380 | -0.368 | 35 | -3.159 | 0.0027 | reject |
| market-regime-transition-map-strategy | DOGEUSDT | +0.290 | -0.882 | 35 | -3.250 | 0.0017 | reject |
| market-regime-transition-map-strategy | AVAXUSDT | +0.200 | -0.909 | 35 | -3.349 | 0.0011 | reject |
| stair-reversal-ladder-strategy | XRPUSDT | +0.133 | -0.958 | 35 | -3.423 | 0.0008 | reject |
| market-regime-transition-map-strategy | ADAUSDT | +0.121 | -0.640 | 35 | -3.426 | 0.0008 | reject |
| stair-reversal-ladder-strategy | AVAXUSDT | +0.120 | -0.689 | 35 | -3.449 | 0.0007 | reject |
| stair-reversal-ladder-strategy | DOGEUSDT | +0.036 | -0.903 | 35 | -3.526 | 0.0005 | reject |
| btc-4h-volume-breakout-momentum-atr-trail | AVAXUSDT | -0.001 | -0.808 | 35 | -3.532 | 0.0005 | reject |
| btc-mean-reversion-rsi-bollinger | AVAXUSDT | -0.131 | -0.955 | 35 | -3.671 | 0.0002 | reject |
| stair-reversal-ladder-strategy | ADAUSDT | -0.167 | -1.034 | 35 | -3.733 | 0.0002 | reject |
| bitcoin-momentum-strategy-zenandtheartoftrading | LINKUSDT | -0.176 | -0.956 | 35 | -3.700 | 0.0002 | reject |
| btc-4h-volume-breakout-momentum-atr-trail | ADAUSDT | -0.239 | -1.220 | 35 | -3.766 | 0.0001 | reject |
| bitcoin-momentum-strategy-zenandtheartoftrading | XRPUSDT | -0.251 | -1.785 | 35 | -3.828 | 0.0001 | reject |
| bitcoin-momentum-strategy-zenandtheartoftrading | AVAXUSDT | -0.387 | -1.689 | 35 | -3.919 | 0.0001 | reject |
| btc-mean-reversion-rsi-bollinger | XRPUSDT | -0.405 | -1.283 | 35 | -3.909 | 0.0001 | reject |
| smart-trend-candles-strategy | ADAUSDT | -0.428 | -1.418 | 35 | -3.983 | 0.0000 | reject |
| btc-mean-reversion-rsi-bollinger | LINKUSDT | -0.627 | -1.586 | 35 | -4.157 | 0.0000 | reject |
| bitcoin-momentum-strategy-zenandtheartoftrading | ADAUSDT | -0.634 | -1.388 | 35 | -4.150 | 0.0000 | reject |
| btc-4h-volume-breakout-momentum-atr-trail | XRPUSDT | -0.722 | -2.002 | 35 | -4.251 | 0.0000 | reject |
| bitcoin-momentum-strategy-zenandtheartoftrading | DOGEUSDT | -0.946 | -1.834 | 35 | -4.521 | 0.0000 | reject |
| btc-4h-volume-breakout-momentum-atr-trail | DOGEUSDT | -1.197 | -2.152 | 35 | -4.629 | 0.0000 | reject |

## Pooled results — 4h

| strategy | asset | point Sharpe | LCB Sharpe | clusters | S_worst | DSR | verdict |
|---|---|---:|---:|---:|---:|---:|---|
| smart-trend-candles-strategy | XRPUSDT | +1.113 | +0.031 | 28 | -2.705 | 0.0267 | reject |
| bitcoin-momentum-strategy-zenandtheartoftrading | AVAXUSDT | +1.109 | -1.193 | 28 | -2.929 | 0.0229 | reject |
| market-regime-transition-map-strategy | ADAUSDT | +0.837 | -0.823 | 28 | -3.213 | 0.0092 | reject |
| market-regime-transition-map-strategy | DOGEUSDT | +0.825 | -0.310 | 28 | -3.219 | 0.0090 | reject |
| stair-reversal-ladder-strategy | XRPUSDT | +0.787 | -0.578 | 28 | -3.136 | 0.0083 | reject |
| stair-reversal-ladder-strategy | AVAXUSDT | +0.726 | -1.006 | 28 | -3.415 | 0.0057 | reject |
| smart-trend-candles-strategy | AVAXUSDT | +0.722 | -1.198 | 28 | -3.405 | 0.0058 | reject |
| market-regime-transition-map-strategy | LINKUSDT | +0.524 | -0.539 | 28 | -3.561 | 0.0030 | reject |
| smart-trend-candles-strategy | ADAUSDT | +0.460 | -0.779 | 28 | -3.682 | 0.0022 | reject |
| stair-reversal-ladder-strategy | ADAUSDT | +0.459 | -1.066 | 28 | -3.690 | 0.0022 | reject |
| btc-mean-reversion-rsi-bollinger | DOGEUSDT | +0.448 | -0.638 | 28 | -3.706 | 0.0022 | reject |
| smart-trend-candles-strategy | LINKUSDT | +0.394 | -0.751 | 28 | -3.745 | 0.0017 | reject |
| btc-4h-volume-breakout-momentum-atr-trail | AVAXUSDT | +0.369 | -0.979 | 28 | -3.732 | 0.0017 | reject |
| bitcoin-momentum-strategy-zenandtheartoftrading | DOGEUSDT | +0.313 | -1.070 | 28 | -3.812 | 0.0014 | reject |
| bitcoin-momentum-strategy-zenandtheartoftrading | XRPUSDT | +0.277 | -1.088 | 28 | -3.695 | 0.0013 | reject |
| btc-4h-volume-breakout-momentum-atr-trail | ADAUSDT | +0.267 | -1.552 | 28 | -3.846 | 0.0011 | reject |
| stair-reversal-ladder-strategy | LINKUSDT | +0.257 | -1.312 | 28 | -3.897 | 0.0010 | reject |
| market-regime-transition-map-strategy | XRPUSDT | +0.222 | -1.048 | 28 | -3.910 | 0.0009 | reject |
| stair-reversal-ladder-strategy | DOGEUSDT | +0.093 | -1.286 | 28 | -4.065 | 0.0005 | reject |
| smart-trend-candles-strategy | DOGEUSDT | +0.070 | -1.229 | 28 | -4.082 | 0.0004 | reject |
| market-regime-transition-map-strategy | AVAXUSDT | -0.260 | -1.259 | 28 | -4.426 | 0.0001 | reject |
| btc-mean-reversion-rsi-bollinger | LINKUSDT | -0.266 | -1.187 | 28 | -4.386 | 0.0001 | reject |
| bitcoin-momentum-strategy-zenandtheartoftrading | LINKUSDT | -0.288 | -1.687 | 28 | -4.425 | 0.0001 | reject |
| btc-mean-reversion-rsi-bollinger | AVAXUSDT | -0.291 | -1.034 | 28 | -4.409 | 0.0001 | reject |
| btc-mean-reversion-rsi-bollinger | XRPUSDT | -0.367 | -1.628 | 28 | -4.498 | 0.0001 | reject |
| bitcoin-momentum-strategy-zenandtheartoftrading | ADAUSDT | -0.386 | -1.589 | 28 | -4.526 | 0.0001 | reject |
| btc-mean-reversion-rsi-bollinger | ADAUSDT | -0.687 | -1.534 | 28 | -4.770 | 0.0000 | reject |
| btc-4h-volume-breakout-momentum-atr-trail | XRPUSDT | -0.766 | -2.013 | 28 | -4.908 | 0.0000 | reject |
| btc-4h-volume-breakout-momentum-atr-trail | LINKUSDT | -0.832 | -1.815 | 28 | -4.941 | 0.0000 | reject |
| btc-4h-volume-breakout-momentum-atr-trail | DOGEUSDT | -1.231 | -3.029 | 28 | -5.401 | 0.0000 | reject |

**Every one of the 60 pooled records is `reject`** (adjusted p = 1.0 everywhere).
Best 1h point Sharpe +1.100 (market-regime / LINKUSDT) with LCB +0.371; best 4h point
Sharpe +1.113 (smart-trend-candles / XRPUSDT) with LCB +0.031. Both have S_worst below
-2.4, i.e. the credal lower bound is nowhere near zero. Cluster counts are 35 (1h) and
28 (4h) for every record, and no record is flagged underpowered.

## Cost ladder (pooled net Sharpe by cost multiple)

| timeframe | strategy | asset | gross | 0.5x | 1x | 1.5x | 2x | 3x | turnover/bar |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1h | bitcoin-momentum-strategy-zenandtheartoftrading | ADAUSDT | +0.141 | -0.247 | -0.634 | -1.020 | -1.405 | -2.167 | 0.0417 |
| 1h | bitcoin-momentum-strategy-zenandtheartoftrading | AVAXUSDT | +0.310 | -0.038 | -0.387 | -0.734 | -1.081 | -1.770 | 0.0408 |
| 1h | bitcoin-momentum-strategy-zenandtheartoftrading | DOGEUSDT | -0.209 | -0.577 | -0.946 | -1.313 | -1.680 | -2.409 | 0.0527 |
| 1h | bitcoin-momentum-strategy-zenandtheartoftrading | LINKUSDT | +0.649 | +0.236 | -0.176 | -0.588 | -0.999 | -1.816 | 0.0575 |
| 1h | bitcoin-momentum-strategy-zenandtheartoftrading | XRPUSDT | +0.591 | +0.170 | -0.251 | -0.672 | -1.091 | -1.924 | 0.0589 |
| 1h | btc-4h-volume-breakout-momentum-atr-trail | ADAUSDT | -0.116 | -0.177 | -0.239 | -0.300 | -0.362 | -0.484 | 0.0073 |
| 1h | btc-4h-volume-breakout-momentum-atr-trail | AVAXUSDT | +0.113 | +0.056 | -0.001 | -0.057 | -0.114 | -0.227 | 0.0081 |
| 1h | btc-4h-volume-breakout-momentum-atr-trail | DOGEUSDT | -1.077 | -1.137 | -1.197 | -1.257 | -1.317 | -1.437 | 0.0080 |
| 1h | btc-4h-volume-breakout-momentum-atr-trail | LINKUSDT | +0.867 | +0.819 | +0.770 | +0.721 | +0.673 | +0.575 | 0.0061 |
| 1h | btc-4h-volume-breakout-momentum-atr-trail | XRPUSDT | -0.596 | -0.659 | -0.722 | -0.785 | -0.848 | -0.974 | 0.0072 |
| 1h | btc-mean-reversion-rsi-bollinger | ADAUSDT | +0.890 | +0.686 | +0.481 | +0.276 | +0.072 | -0.336 | 0.0275 |
| 1h | btc-mean-reversion-rsi-bollinger | AVAXUSDT | +0.260 | +0.065 | -0.131 | -0.326 | -0.521 | -0.909 | 0.0298 |
| 1h | btc-mean-reversion-rsi-bollinger | DOGEUSDT | +0.751 | +0.566 | +0.380 | +0.195 | +0.010 | -0.359 | 0.0302 |
| 1h | btc-mean-reversion-rsi-bollinger | LINKUSDT | -0.265 | -0.446 | -0.627 | -0.807 | -0.987 | -1.346 | 0.0279 |
| 1h | btc-mean-reversion-rsi-bollinger | XRPUSDT | -0.040 | -0.222 | -0.405 | -0.588 | -0.770 | -1.133 | 0.0289 |
| 1h | market-regime-transition-map-strategy | ADAUSDT | +0.497 | +0.309 | +0.121 | -0.067 | -0.254 | -0.628 | 0.0169 |
| 1h | market-regime-transition-map-strategy | AVAXUSDT | +0.555 | +0.378 | +0.200 | +0.023 | -0.154 | -0.506 | 0.0168 |
| 1h | market-regime-transition-map-strategy | DOGEUSDT | +0.628 | +0.459 | +0.290 | +0.122 | -0.046 | -0.381 | 0.0178 |
| 1h | market-regime-transition-map-strategy | LINKUSDT | +1.424 | +1.262 | +1.100 | +0.938 | +0.775 | +0.451 | 0.0159 |
| 1h | market-regime-transition-map-strategy | XRPUSDT | +1.050 | +0.882 | +0.715 | +0.547 | +0.380 | +0.044 | 0.0177 |
| 1h | smart-trend-candles-strategy | ADAUSDT | -0.099 | -0.263 | -0.428 | -0.593 | -0.757 | -1.084 | 0.0277 |
| 1h | smart-trend-candles-strategy | AVAXUSDT | +1.365 | +1.220 | +1.075 | +0.930 | +0.786 | +0.496 | 0.0270 |
| 1h | smart-trend-candles-strategy | DOGEUSDT | +0.688 | +0.541 | +0.395 | +0.249 | +0.103 | -0.188 | 0.0284 |
| 1h | smart-trend-candles-strategy | LINKUSDT | +1.090 | +0.950 | +0.811 | +0.671 | +0.532 | +0.254 | 0.0268 |
| 1h | smart-trend-candles-strategy | XRPUSDT | +0.974 | +0.805 | +0.637 | +0.468 | +0.300 | -0.037 | 0.0300 |
| 1h | stair-reversal-ladder-strategy | ADAUSDT | +0.058 | -0.055 | -0.167 | -0.280 | -0.392 | -0.616 | 0.0201 |
| 1h | stair-reversal-ladder-strategy | AVAXUSDT | +0.366 | +0.243 | +0.120 | -0.003 | -0.126 | -0.372 | 0.0223 |
| 1h | stair-reversal-ladder-strategy | DOGEUSDT | +0.244 | +0.140 | +0.036 | -0.068 | -0.172 | -0.379 | 0.0212 |
| 1h | stair-reversal-ladder-strategy | LINKUSDT | +1.157 | +1.048 | +0.939 | +0.830 | +0.721 | +0.504 | 0.0218 |
| 1h | stair-reversal-ladder-strategy | XRPUSDT | +0.332 | +0.232 | +0.133 | +0.033 | -0.066 | -0.265 | 0.0181 |
| 4h | bitcoin-momentum-strategy-zenandtheartoftrading | ADAUSDT | -0.162 | -0.274 | -0.386 | -0.498 | -0.609 | -0.831 | 0.0500 |
| 4h | bitcoin-momentum-strategy-zenandtheartoftrading | AVAXUSDT | +1.268 | +1.188 | +1.109 | +1.030 | +0.951 | +0.794 | 0.0432 |
| 4h | bitcoin-momentum-strategy-zenandtheartoftrading | DOGEUSDT | +0.502 | +0.407 | +0.313 | +0.218 | +0.124 | -0.064 | 0.0488 |
| 4h | bitcoin-momentum-strategy-zenandtheartoftrading | LINKUSDT | -0.098 | -0.193 | -0.288 | -0.383 | -0.477 | -0.666 | 0.0497 |
| 4h | bitcoin-momentum-strategy-zenandtheartoftrading | XRPUSDT | +0.525 | +0.401 | +0.277 | +0.153 | +0.029 | -0.219 | 0.0803 |
| 4h | btc-4h-volume-breakout-momentum-atr-trail | ADAUSDT | +0.377 | +0.322 | +0.267 | +0.212 | +0.157 | +0.047 | 0.0276 |
| 4h | btc-4h-volume-breakout-momentum-atr-trail | AVAXUSDT | +0.489 | +0.429 | +0.369 | +0.309 | +0.249 | +0.129 | 0.0332 |
| 4h | btc-4h-volume-breakout-momentum-atr-trail | DOGEUSDT | -1.095 | -1.163 | -1.231 | -1.299 | -1.366 | -1.501 | 0.0334 |
| 4h | btc-4h-volume-breakout-momentum-atr-trail | LINKUSDT | -0.704 | -0.768 | -0.832 | -0.896 | -0.960 | -1.087 | 0.0249 |
| 4h | btc-4h-volume-breakout-momentum-atr-trail | XRPUSDT | -0.633 | -0.700 | -0.766 | -0.832 | -0.897 | -1.029 | 0.0274 |
| 4h | btc-mean-reversion-rsi-bollinger | ADAUSDT | -0.604 | -0.646 | -0.687 | -0.729 | -0.770 | -0.853 | 0.0321 |
| 4h | btc-mean-reversion-rsi-bollinger | AVAXUSDT | -0.214 | -0.253 | -0.291 | -0.329 | -0.367 | -0.444 | 0.0331 |
| 4h | btc-mean-reversion-rsi-bollinger | DOGEUSDT | +0.542 | +0.495 | +0.448 | +0.401 | +0.353 | +0.259 | 0.0309 |
| 4h | btc-mean-reversion-rsi-bollinger | LINKUSDT | -0.177 | -0.221 | -0.266 | -0.310 | -0.354 | -0.443 | 0.0313 |
| 4h | btc-mean-reversion-rsi-bollinger | XRPUSDT | -0.262 | -0.315 | -0.367 | -0.420 | -0.472 | -0.576 | 0.0361 |
| 4h | market-regime-transition-map-strategy | ADAUSDT | +0.925 | +0.881 | +0.837 | +0.792 | +0.748 | +0.658 | 0.0161 |
| 4h | market-regime-transition-map-strategy | AVAXUSDT | -0.183 | -0.222 | -0.260 | -0.298 | -0.337 | -0.413 | 0.0164 |
| 4h | market-regime-transition-map-strategy | DOGEUSDT | +0.913 | +0.869 | +0.825 | +0.782 | +0.738 | +0.650 | 0.0148 |
| 4h | market-regime-transition-map-strategy | LINKUSDT | +0.610 | +0.567 | +0.524 | +0.480 | +0.437 | +0.350 | 0.0167 |
| 4h | market-regime-transition-map-strategy | XRPUSDT | +0.318 | +0.270 | +0.222 | +0.174 | +0.126 | +0.029 | 0.0210 |
| 4h | smart-trend-candles-strategy | ADAUSDT | +0.538 | +0.499 | +0.460 | +0.421 | +0.383 | +0.305 | 0.0272 |
| 4h | smart-trend-candles-strategy | AVAXUSDT | +0.793 | +0.758 | +0.722 | +0.687 | +0.652 | +0.582 | 0.0293 |
| 4h | smart-trend-candles-strategy | DOGEUSDT | +0.152 | +0.111 | +0.070 | +0.028 | -0.013 | -0.095 | 0.0278 |
| 4h | smart-trend-candles-strategy | LINKUSDT | +0.471 | +0.432 | +0.394 | +0.355 | +0.316 | +0.239 | 0.0284 |
| 4h | smart-trend-candles-strategy | XRPUSDT | +1.183 | +1.148 | +1.113 | +1.078 | +1.043 | +0.973 | 0.0293 |
| 4h | stair-reversal-ladder-strategy | ADAUSDT | +0.516 | +0.488 | +0.459 | +0.430 | +0.402 | +0.344 | 0.0213 |
| 4h | stair-reversal-ladder-strategy | AVAXUSDT | +0.774 | +0.750 | +0.726 | +0.702 | +0.677 | +0.629 | 0.0213 |
| 4h | stair-reversal-ladder-strategy | DOGEUSDT | +0.143 | +0.118 | +0.093 | +0.068 | +0.043 | -0.008 | 0.0198 |
| 4h | stair-reversal-ladder-strategy | LINKUSDT | +0.319 | +0.288 | +0.257 | +0.227 | +0.196 | +0.135 | 0.0244 |
| 4h | stair-reversal-ladder-strategy | XRPUSDT | +0.831 | +0.809 | +0.787 | +0.766 | +0.744 | +0.700 | 0.0185 |

Reading: the 4h cost slope is almost flat (e.g. smart-trend / XRPUSDT goes +1.15 -> +0.97
from 0.5x to 3x) because 4h turnover is low, while 1h decays steeply
(bitcoin-momentum / XRPUSDT: +0.17 -> -1.92). Gross-negative pairs (e.g. 1h
btc-4h-volume-breakout / DOGEUSDT at -1.077 gross) have no edge to recover at any cost.

## Comparison with the original 4-symbol Wave 5 (transfer, not cherry-pick)

Mean pooled net Sharpe per strategy, original 4 assets (BTC/ETH/BNB/SOL) vs the 5 new
assets, rule strategies only:

| timeframe | strategy | old net (mean) | new net (mean) | old gross | new gross | old net>0 | new net>0 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1h | bitcoin-momentum-strategy-zenandtheartoftrading | -0.665 | -0.479 | +0.848 | +0.297 | 1/4 | 0/5 |
| 1h | btc-4h-volume-breakout-momentum-atr-trail | +1.222 | -0.278 | +1.365 | -0.162 | 4/4 | 1/5 |
| 1h | btc-mean-reversion-rsi-bollinger | -0.760 | -0.060 | -0.232 | +0.319 | 1/4 | 2/5 |
| 1h | market-regime-transition-map-strategy | +1.089 | +0.485 | +1.570 | +0.831 | 4/4 | 5/5 |
| 1h | smart-trend-candles-strategy | +0.437 | +0.498 | +0.881 | +0.804 | 4/4 | 4/5 |
| 1h | stair-reversal-ladder-strategy | +0.357 | +0.212 | +0.700 | +0.431 | 3/4 | 4/5 |
| 4h | bitcoin-momentum-strategy-zenandtheartoftrading | -0.136 | +0.205 | +0.260 | +0.407 | 2/4 | 3/5 |
| 4h | btc-4h-volume-breakout-momentum-atr-trail | +0.378 | -0.438 | +0.525 | -0.313 | 4/4 | 2/5 |
| 4h | btc-mean-reversion-rsi-bollinger | +0.285 | -0.233 | +0.418 | -0.143 | 3/4 | 1/5 |
| 4h | market-regime-transition-map-strategy | +0.961 | +0.430 | +1.060 | +0.517 | 4/4 | 4/5 |
| 4h | smart-trend-candles-strategy | +0.690 | +0.552 | +0.789 | +0.627 | 3/4 | 5/5 |
| 4h | stair-reversal-ladder-strategy | +0.484 | +0.464 | +0.558 | +0.517 | 3/4 | 5/5 |

Transfer read:

- **Direction survives for three strategies, magnitude does not.**
  `market-regime-transition-map-strategy`, `smart-trend-candles-strategy` and
  `stair-reversal-ladder-strategy` keep a positive mean net Sharpe and a positive gross
  Sharpe on the new assets at both timeframes, but roughly half the original level
  (1h market-regime +1.089 -> +0.485; 4h +0.961 -> +0.430).
- **`btc-4h-volume-breakout-momentum-atr-trail` does not transfer.** It was the strongest
  1h strategy on the original four (+1.222 mean, 4/4 positive) and collapses to -0.278
  (1/5 positive, mean gross -0.162) on the new five. On 4h it goes +0.378 -> -0.438.
  This is the clearest negative transfer result in the round.
- **`btc-mean-reversion-rsi-bollinger` is inconsistent**: 1h improves slightly
  (-0.760 -> -0.060) while 4h flips to -0.233 with a negative mean gross.
- **`bitcoin-momentum-strategy-zenandtheartoftrading`** stays weak on 1h (-0.665 -> -0.479,
  0/5 positive) and improves on 4h (-0.136 -> +0.205) while carrying the most zero-trade
  folds of any strategy.
- Original Wave 5 verdicts were also all `reject` (28/28 per timeframe), so the new assets
  do not change the wave-level conclusion — they weaken the strongest candidate family.

## Trial ledger

- Ledger path: `spec/trials/wave5b_matrix.jsonl` — 690 rows, all
  `record_type: trial`, all `status: ok`, `round_id: wave5b-matrix`.
  360 `wave5_1h_fold` + 30 `wave5_1h_pooled` + 270 `wave5_4h_fold` + 30 `wave5_4h_pooled`.
- **No duplicates**: trial ids are unique, and the (symbol, strategy, params, role) key is
  unique across all 690 rows. Note that, as in Wave 5, a fold row and its pooled row are
  two separate trials on the same bars — that is the runner's existing accounting, not a
  double-count bug.
- **N_eff used by Credal**: `PRIOR_N_TRIALS = 1101` plus the running count of rows in the
  wave5b ledger at record time, i.e. `n_trials` in the round records ranges from 1,113
  (first 1h record) to 1,790 (last 4h record). Total search size after this round:
  457 (wave-4 prior) + 644 (wave 5) + 690 (wave 5b) = **1,791**.
- The original ledger `spec/trials/wave5_matrix.jsonl` still has exactly 644 rows.

## Recommended next step

**Prune.** Nothing here is close to promotable, and the round's information is mostly
about what to stop testing:

1. Drop `btc-4h-volume-breakout-momentum-atr-trail` and
   `bitcoin-momentum-strategy-zenandtheartoftrading` from further transfer work: the first
   fails outright on the new assets, the second is flat on 1h and half-absent on 4h.
2. Keep `market-regime-transition-map-strategy`, `smart-trend-candles-strategy` and
   `stair-reversal-ladder-strategy` as the surviving family, but treat their 1h numbers as
   cost-limited (steep ladder decay) and their 4h numbers as window-limited (fold_03).
3. Do **not** optimise or combine yet. Combining would be tuned on the same OOS bars that
   produced these verdicts, and every S_worst is below -2.4; a combination cannot be
   justified before the single-strategy lower bounds move.
4. If the operator wants a next iteration, the cheapest honest one is a *pre-registered*
   combination of the three survivors at 4h with the fold_03 window excluded by rule (not
   by outcome), plus a longer OOS window to raise the cluster count above 28.

No promotion, no parameter change, no threshold change was made in this round.

