# Wave 4 Observation — Long Rolling 4h Matrix

## Goal

Replace the short 3-fold / 180-bar 4h test windows with a longer, statistically stronger rolling design; rerun rule strategies and rolling-retrained LightGBM; run cost ladder and Credal review; keep the sealed holdout untouched.

## What changed

- Universe expanded to `BTCUSDT, ETHUSDT, BNBUSDT, SOLUSDT`.
- Rolling folds: `270d train` (1,620 bars) → `45d val` (270 bars) → `120d test` (720 bars), gap 49 bars, 6 folds.
- Total pooled OOS per strategy/asset: 4,320 bars = 720 days (previously 540 bars = 90 days).
- Folds: 2021-12-22 → 2025-09-10, all strictly before the frozen holdout `2025-12-20`.
- Later folds reuse prior test bars as history (rolling retrain); current-fold test bars are never in its training data.
- Fixed 4h annualisation: `periods_per_year_for_timeframe("4h") = 2190` (previously 4h used the 1h constant 8760, inflating Sharpe by `sqrt(6) ≈ 2.45`).
- Fixed signal-change metric to `mean(abs(diff(side)))` (turnover-equivalent notional change), removing a false Credal look-ahead flag on ML models.
- Kaggle kernel `kaggle/wave4_4h` trained 6 rolling LightGBM models and returned predictions.
- Matrix output: `reports/wave4/matrix/stage_table_wave_d.csv` (168 rows; 167 ok, 1 blowup).
- 167 ok slices all passed Nautilus/share-ledger reconciliation (167/167).

## Fold schedule

| fold | train | val | test |
|---|---|---|---|
| 0 | 2021-12-22 → 2022-09-18 | 2022-09-26 → 2022-11-10 | 2022-11-18 → 2023-03-18 |
| 1 | 2022-09-18 → 2023-03-18 | 2023-03-26 → 2023-05-10 | 2023-05-18 → 2023-09-15 |
| 2 | 2023-03-18 → 2023-09-15 | 2023-09-23 → 2023-11-07 | 2023-11-15 → 2024-03-14 |
| 3 | 2023-09-15 → 2024-03-14 | 2024-03-22 → 2024-05-06 | 2024-05-14 → 2024-09-11 |
| 4 | 2024-03-14 → 2024-09-11 | 2024-09-19 → 2024-11-03 | 2024-11-11 → 2025-03-10 |
| 5 | 2024-06-15 → 2025-03-12 | 2025-03-20 → 2025-05-04 | 2025-05-13 → 2025-09-10 |

Timestamps are UTC close bounds; test windows are half-open `[start, end)`.

## Kaggle LightGBM training (`opclown1/yukacta-wave4-4h-train`)

Rows per fold: train 6,164–6,480, val 1,080, test 2,880 (4 symbols).

| fold | test hit_rate | test pearson | val hit_rate | val pearson |
|---|---:|---:|---:|---:|
| 0 | 0.4934 | +0.1002 | 0.5130 | +0.1577 |
| 1 | 0.5438 | +0.1276 | 0.4889 | +0.1209 |
| 2 | 0.5549 | +0.0011 | 0.6241 | +0.0634 |
| 3 | 0.4830 | +0.0807 | 0.4546 | +0.1105 |
| 4 | 0.4170 | -0.1046 | 0.5907 | +0.3197 |
| 5 | 0.4712 | -0.0907 | 0.6259 | +0.3962 |

Validation correlation is weak-to-moderate and unstable across folds; test hit rate is inconsistent (0.417–0.555). This is not a validated edge.

## Pooled OOS result (4,320 bars unless noted)

Each cell: pooled net Sharpe at 1x / fold range. All pooled verdicts are `reject`.

| strategy | BTCUSDT | ETHUSDT | BNBUSDT | SOLUSDT |
|---|---:|---:|---:|---:|
| bitcoin-momentum | 0.248 [-1.64, 2.63] | 0.681 [-1.78, 1.77] | 0.234 [-3.82, 1.98] | -0.346 [-2.85, 2.37] |
| btc-4h-volume-breakout | -0.063 [-3.46, 2.88] | 0.529 [-1.58, 3.17] | 1.991 [-1.70, 3.94] | 0.898 [-0.83, 2.37] |
| btc-mean-reversion | -0.505 [-3.74, 2.71] | -0.874 [-1.80, 1.87] | -0.243 [-1.48, 2.04] | 0.308 [-0.76, 2.34] |
| market-regime | 0.538 [-4.18, 1.47] | 0.798 [-0.25, 2.00] | 0.485 [-2.83, 2.89] | 0.235 [-4.39, 1.69] |
| smart-trend | 1.008 [-1.74, 3.48] | 0.646 [-2.32, 2.07] | 1.524 [-1.13, 4.38] | 1.318 [-0.35, 2.76] |
| stair-reversal | 1.507 [-0.90, 4.60] | 0.336 [-3.82, 3.36] | 0.950 [-2.42, 2.79] | 1.046 [-1.03, 2.70] |
| yuka_lgbm_4h | -0.751 [-2.41, 2.32] | -0.580 [-2.63, 4.78] | 0.371 [-2.17, 3.00] | -0.454 [-3.14, 0.15] (5 folds, 3,600 bars) |

Trades (mean per fold): momentum 55–67, volume-breakout 16–21, mean-reversion 22–24, market-regime 9–13, smart-trend 19–21, stair-reversal 14–17, LGBM 21–34. Higher-turnover momentum and ML lose more to costs.

## Cost ladder (best pooled slices)

| slice | 0.5x | 1x | 1.5x | 2x | 3x |
|---|---:|---:|---:|---:|---:|
| volume-breakout BNB | 2.056 | 1.991 | 1.926 | 1.860 | 1.728 |
| smart-trend BNB | 1.582 | 1.524 | 1.466 | 1.408 | 1.292 |
| stair-reversal BTC | 1.567 | 1.507 | 1.447 | 1.386 | 1.266 |
| smart-trend SOL | 1.350 | 1.318 | 1.287 | 1.256 | 1.194 |
| stair-reversal SOL | 1.068 | 1.046 | 1.023 | 1.000 | 0.955 |
| LGBM BNB | 0.472 | 0.371 | 0.271 | 0.170 | -0.031 |

The strongest pooled slices survive 3x costs, but remain fragile across folds and fail the multiple-testing Credal gate.

## Credal review

- 28 pooled verdicts: **28 reject, 0 accept, 0 accept_with_caution, 0 insufficient_evidence**.
- All 28 fail `deflated_sharpe` and `credal_sharpe_bounds`; `S_worst` ranges from -1.14 to -4.17.
- `adjusted_p_value = 1.0` for all 28 under `n_trials = 457` (429 prior + 24 rule combos + 4 ML symbols).
- `sample_size_adequacy`: 25 fail, 2 warn, 1 pass. Pooling 6 folds gives 4,320 bars (>2,190 minimum), but high claimed Sharpe / selection bias and fold dispersion keep power weak.
- `purged_embargo_integrity`: 28 warn (expected: pooled OOS spans non-contiguous folds; `n_bars_oos` is the actual 4,320 OOS bars while calendar span is longer). No integrity failure; actual gap at each boundary is 49 bars.
- `stability`: 11 fail, 14 warn, 3 pass.
- `cost_sensitivity`: 18 pass, 2 warn, 8 fail.
- `look_ahead_red_flags`: 28 warn (`signal_lag_bars=0`, next-open execution; no failures after fixing the signal-change field).
- `data_snooping_reuse`: 28 warn (same governed history reused across waves; trial count carried).
- `feature_drift`: advisory insufficient (not recorded in the pooled rule/ML records in this run).
- `hyperparameter_load`: 28 pass.

## Failure kept visible

`yuka_lgbm__SOLUSDT__4h__ml_direct__fold_00` is `status=blowup`: the model was short while SOL rose from 13.61 to 22.67 (+66.6%); after funding, the net equity path went negative and `compute_metrics` refused to annualise a compounding account with non-positive equity. The slice is excluded from the pooled SOL ML record (3,600 OOS bars, 5 folds) and is not silently dropped.

## Interpretation

1. Longer windows fixed the statistical-power problem at the sample-size level but did not produce a strategy that survives selection-bias adjustment. Every pooled result is `reject`.
2. Best raw candidates by pooled 1x Sharpe: volume-breakout BNB (1.991), smart-trend BNB (1.524), stair-reversal BTC (1.507), smart-trend SOL (1.318), stair-reversal SOL (1.046).
3. Their fold ranges include negative folds and their `S_worst` is negative; they are research leads, not promotable.
4. The LightGBM 4h rolling model is not yet an edge; validation correlation does not persist into test, and one SOL fold blows up.
5. Next steps should be pre-registered on new data (new assets/timeframes/regimes) or an untouched holdout protocol, not another parameter search on these folds. If a new hypothesis is tried, increment the trial ledger first.
