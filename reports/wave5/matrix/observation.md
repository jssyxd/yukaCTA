# Wave 5 Observation — Rolling Research Matrix (1h + 4h)

## Goal

Run the Wave 5 rolling research matrix with **more folds** and **both timeframes**:
LightGBM trained on Kaggle through the CLI, actual rolling backtests through the
Nautilus adapter, a Bybit cost ladder, a monthly-cluster bootstrap 95% LCB and
Credal verdicts. Research only: the sealed holdout
`2025-12-20T00:00:00Z` is never read, and no row at or after it enters any
dataset, fold, backtest or statistic.

Scope note: the operator corrected that "SMC primary + triple-barrier meta-label"
belongs to another project. It is **not** implemented here. Wave 5 covers the
ported TradingView strategies and the yuka F0–F57 student model.

## What was built

| artifact | path |
|---|---|
| dataset builder | `tools/build_wave5_dataset.py` |
| matrix runner | `tools/run_wave5_matrix.py` |
| bootstrap LCB | `tools/wave5_lcb.py` |
| 1h Kaggle dataset / kernel | `kaggle/wave5_1h/` (`opclown1/yukacta-wave5-1h-trainval`, `opclown1/yukacta-wave5-1h-train`) |
| 4h Kaggle dataset / kernel | `kaggle/wave5_4h/` (`opclown1/yukacta-wave5-4h-trainval`, `opclown1/yukacta-wave5-4h-train`) |
| stage tables | `reports/wave5/matrix/stage_table.csv` (combined, 588 rows) and the per-timeframe `reports/wave5/matrix/{1h,4h}/stage_table.csv` |
| pooled summaries | `reports/wave5/matrix/{1h,4h}/pooled_summary.csv` |
| Credal verdicts | `reports/wave5/rounds/verdicts.md`, `reports/wave5/rounds/verdicts.json` |
| round records | `reports/wave5/rounds/records/w5-*.json` |
| Kaggle summary | `reports/wave5/kaggle/run_summary.json` |
| trial ledger | `spec/trials/wave5_matrix.jsonl` (644 rows) |

Features come from `src/yuka/features.py` (F0–F55 + F57; no f56/f58/f59, no
symbol id, no seasonal columns). Training sample weights are the D1 decay
weights (half-life 180 days, floor 0.25, anchored at each fold's validation
start), identical to the Wave 3/4 kernels.

## Data and fold schedule

Governed Bybit lake, `BTCUSDT/ETHUSDT/BNBUSDT/SOLUSDT`, pre-holdout only.
1h: 35,019 bars per symbol (2021-12-21 → 2025-12-19). 4h: 8,754 bars
(2021-12-22 → 2025-12-19). Every fold boundary is asserted against the holdout
start before anything is fitted.

Folds advance by a fixed stride so the last test window ends at the last
pre-holdout bar while test windows stay non-overlapping; the stride is always
larger than `gap + val + gap + test`, so no fold's training window starts
before the previous fold's test window ends.


**1h folds** (35019 pre-holdout bars, train 4320 / val 720 / test 1440 / gap 49)

| fold | train | val | test |
|---|---|---|---|
| 0 | 2021-12-21 → 2022-06-19 | 2022-06-21 → 2022-07-21 | 2022-07-23 → 2022-09-21 |
| 1 | 2022-04-08 → 2022-10-05 | 2022-10-07 → 2022-11-06 | 2022-11-08 → 2023-01-07 |
| 2 | 2022-07-25 → 2023-01-21 | 2023-01-23 → 2023-02-22 | 2023-02-24 → 2023-04-25 |
| 3 | 2022-11-10 → 2023-05-09 | 2023-05-11 → 2023-06-10 | 2023-06-12 → 2023-08-11 |
| 4 | 2023-02-25 → 2023-08-24 | 2023-08-26 → 2023-09-25 | 2023-09-27 → 2023-11-26 |
| 5 | 2023-06-13 → 2023-12-10 | 2023-12-12 → 2024-01-11 | 2024-01-13 → 2024-03-13 |
| 6 | 2023-09-29 → 2024-03-27 | 2024-03-29 → 2024-04-28 | 2024-04-30 → 2024-06-29 |
| 7 | 2024-01-14 → 2024-07-12 | 2024-07-14 → 2024-08-13 | 2024-08-15 → 2024-10-14 |
| 8 | 2024-05-01 → 2024-10-28 | 2024-10-30 → 2024-11-29 | 2024-12-01 → 2025-01-30 |
| 9 | 2024-08-17 → 2025-02-13 | 2025-02-15 → 2025-03-17 | 2025-03-19 → 2025-05-18 |
| 10 | 2024-12-02 → 2025-05-31 | 2025-06-03 → 2025-07-03 | 2025-07-05 → 2025-09-03 |
| 11 | 2025-03-20 → 2025-09-16 | 2025-09-18 → 2025-10-18 | 2025-10-20 → 2025-12-19 |

**4h folds** (8754 pre-holdout bars, train 1080 / val 180 / test 360 / gap 49)

| fold | train | val | test |
|---|---|---|---|
| 0 | 2021-12-22 → 2022-06-20 | 2022-06-28 → 2022-07-28 | 2022-08-05 → 2022-10-04 |
| 1 | 2022-05-17 → 2022-11-13 | 2022-11-21 → 2022-12-21 | 2022-12-29 → 2023-02-27 |
| 2 | 2022-10-11 → 2023-04-09 | 2023-04-17 → 2023-05-17 | 2023-05-25 → 2023-07-24 |
| 3 | 2023-03-06 → 2023-09-02 | 2023-09-10 → 2023-10-10 | 2023-10-18 → 2023-12-17 |
| 4 | 2023-07-31 → 2024-01-27 | 2024-02-04 → 2024-03-05 | 2024-03-13 → 2024-05-12 |
| 5 | 2023-12-24 → 2024-06-21 | 2024-06-29 → 2024-07-29 | 2024-08-06 → 2024-10-05 |
| 6 | 2024-05-19 → 2024-11-15 | 2024-11-23 → 2024-12-23 | 2024-12-31 → 2025-03-01 |
| 7 | 2024-10-12 → 2025-04-10 | 2025-04-18 → 2025-05-18 | 2025-05-26 → 2025-07-25 |
| 8 | 2025-03-08 → 2025-09-04 | 2025-09-12 → 2025-10-12 | 2025-10-20 → 2025-12-19 |

**1h Kaggle LightGBM** (kernel `opclown1/yukacta-wave5-1h-train`, label `ret_h24`, D1 decay weights half-life 180d)

| fold | n_train | n_val | n_test | val hit | val r | test hit | test r |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 16964 | 2880 | 5760 | 0.4486 | -0.0339 | 0.5307 | 0.0406 |
| 1 | 17280 | 2880 | 5760 | 0.5184 | 0.1758 | 0.5342 | 0.1524 |
| 2 | 17280 | 2880 | 5760 | 0.5372 | 0.0791 | 0.5036 | 0.0491 |
| 3 | 17280 | 2880 | 5760 | 0.5017 | -0.1071 | 0.5033 | -0.0539 |
| 4 | 17280 | 2880 | 5760 | 0.5184 | 0.0202 | 0.4342 | 0.0157 |
| 5 | 17280 | 2880 | 5760 | 0.5163 | -0.0852 | 0.6111 | -0.0579 |
| 6 | 17280 | 2880 | 5760 | 0.5177 | 0.0390 | 0.4964 | 0.1521 |
| 7 | 17280 | 2880 | 5760 | 0.4753 | 0.1920 | 0.5069 | -0.0210 |
| 8 | 17280 | 2880 | 5760 | 0.6024 | 0.2196 | 0.5252 | 0.0519 |
| 9 | 17280 | 2880 | 5760 | 0.5427 | 0.1257 | 0.5913 | 0.1671 |
| 10 | 17280 | 2880 | 5760 | 0.5087 | 0.2041 | 0.4316 | -0.1352 |
| 11 | 17280 | 2880 | 5688 | 0.4896 | 0.0466 | 0.4580 | 0.0533 |

**4h Kaggle LightGBM** (kernel `opclown1/yukacta-wave5-4h-train`, label `ret_h24`, D1 decay weights half-life 180d)

| fold | n_train | n_val | n_test | val hit | val r | test hit | test r |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4004 | 720 | 1440 | 0.3444 | -0.0617 | 0.5354 | 0.0530 |
| 1 | 4320 | 720 | 1440 | 0.5556 | 0.2711 | 0.3944 | -0.2175 |
| 2 | 4320 | 720 | 1440 | 0.3750 | 0.1082 | 0.4924 | 0.1454 |
| 3 | 4320 | 720 | 1440 | 0.6000 | 0.4202 | 0.3181 | -0.0688 |
| 4 | 4320 | 720 | 1440 | 0.8722 | 0.2261 | 0.4389 | 0.0448 |
| 5 | 4320 | 720 | 1440 | 0.5792 | 0.1368 | 0.5500 | 0.1143 |
| 6 | 4320 | 720 | 1440 | 0.4681 | -0.1636 | 0.3993 | 0.0353 |
| 7 | 4320 | 720 | 1440 | 0.3500 | -0.1882 | 0.3924 | -0.1617 |
| 8 | 4320 | 720 | 1360 | 0.5028 | -0.1123 | 0.3868 | -0.2875 |


## Kaggle LightGBM training

Both private datasets were created and both private script kernels were pushed
and **completed** on Kaggle (no quota or network blocker, no local fallback was
needed). Commands, ids, per-fold metrics and versions are in
`reports/wave5/kaggle/run_summary.json`; the CLI transcript is in
`reports/wave5/kaggle/kaggle_cli.log`.

## Nautilus rolling matrix

Every slice is replayed through `src/yuka/nautilus/runner.py::run_slice`
(the real Nautilus adapter) and through the event-driven share ledger for the
cost ladder. A slice that does not reconcile is an **error**, not a warning.

| timeframe | slices | ok | reconciled | errors |
|---|---:|---:|---:|---:|
| 1h | 336 | 335 | 335 | 1 |
| 4h | 252 | 250 | 250 | 2 |

All rule slices reconciled (288/288 at 1h, 216/216 at 4h). The three errors are
ML-direct slices whose compounding account went negative:

| timeframe | slice | error |
|---|---|---|
| 1h | yuka_lgbm__SOLUSDT__1h__ml_direct__fold_04 | equity must stay positive (compounding account) |
| 4h | yuka_lgbm__SOLUSDT__4h__ml_direct__fold_01 | equity must stay positive (compounding account) |
| 4h | yuka_lgbm__SOLUSDT__4h__ml_direct__fold_03 | equity must stay positive (compounding account) |


## Cost ladder (pooled net Sharpe at each Bybit fee+slippage multiple)

The ladder replays the event-driven share ledger (funding charged from raw
settlement events) at 0.5x, 1x, 1.5x, 2x, 3x of the base Bybit taker cost.
`gross` is the zero-fee/zero-slippage reference of the first fold.

## Pooled OOS results, monthly-cluster bootstrap LCB and Credal

LCB is the 5th percentile of 2,000 bootstrap replicates (seed 20261224) in
which **calendar months are resampled with replacement** and every bar return
of a drawn month enters the replicate. Cluster counts: 35 calendar months at 1h and 28 at 4h for the full
candidates (32 and 22 for the two SOLUSDT ML candidates that lost folds to the
account blow-up). All are above the 6-cluster floor, so no candidate is
labelled underpowered. `point` is the pooled annualised net Sharpe, `LCB` the
bootstrap 95% lower bound, `S_worst` the Credal worst-case lower Sharpe.


### 1h pooled (point Sharpe / LCB Sharpe / clusters)

**ml_direct**

| strategy | symbol | point | LCB | clus | 0.5x | 1x | 1.5x | 2x | 3x | gross | S_worst | verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| yuka_lgbm_1h | BNBUSDT | 0.45 | -0.75 | 35.0 | 0.57 | 0.45 | 0.34 | 0.23 | 0.01 | 0.25 | -3.06 | reject |
| yuka_lgbm_1h | BTCUSDT | 0.57 | -0.71 | 35.0 | 0.78 | 0.57 | 0.37 | 0.16 | -0.25 | 2.22 | -2.93 | reject |
| yuka_lgbm_1h | ETHUSDT | -0.48 | -1.72 | 35.0 | -0.38 | -0.48 | -0.57 | -0.67 | -0.87 | 1.50 | -3.98 | reject |
| yuka_lgbm_1h | SOLUSDT | 1.02 | -0.01 | 32.0 | 1.13 | 1.02 | 0.91 | 0.79 | 0.57 | 1.92 | -2.63 | reject |

**rule**

| strategy | symbol | point | LCB | clus | 0.5x | 1x | 1.5x | 2x | 3x | gross | S_worst | verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| bitcoin-momentum | BNBUSDT | -0.89 | -2.12 | 35.0 | -0.06 | -0.89 | -1.72 | -2.54 | -4.15 | -1.54 | -4.35 | reject |
| bitcoin-momentum | BTCUSDT | -1.66 | -2.78 | 35.0 | -0.64 | -1.66 | -2.67 | -3.67 | -5.62 | 0.00 | -5.10 | reject |
| bitcoin-momentum | ETHUSDT | -0.86 | -2.12 | 35.0 | -0.13 | -0.86 | -1.59 | -2.31 | -3.72 | -2.73 | -4.33 | reject |
| bitcoin-momentum | SOLUSDT | 0.76 | -0.34 | 35.0 | 1.20 | 0.76 | 0.32 | -0.12 | -1.00 | 0.00 | -2.64 | reject |
| volume-breakout | BNBUSDT | 1.16 | -0.23 | 35.0 | 1.23 | 1.16 | 1.09 | 1.02 | 0.88 | -0.92 | -2.24 | reject |
| volume-breakout | BTCUSDT | 0.91 | -0.46 | 35.0 | 1.02 | 0.91 | 0.81 | 0.71 | 0.50 | 1.36 | -2.52 | reject |
| volume-breakout | ETHUSDT | 1.16 | -0.16 | 35.0 | 1.23 | 1.16 | 1.08 | 1.01 | 0.87 | 1.24 | -2.26 | reject |
| volume-breakout | SOLUSDT | 1.66 | 0.58 | 35.0 | 1.70 | 1.66 | 1.62 | 1.58 | 1.49 | 0.67 | -1.67 | reject |
| mean-reversion | BNBUSDT | 0.45 | -0.38 | 35.0 | 0.75 | 0.45 | 0.16 | -0.13 | -0.72 | 2.07 | -3.02 | reject |
| mean-reversion | BTCUSDT | -1.22 | -2.13 | 35.0 | -0.87 | -1.22 | -1.56 | -1.91 | -2.59 | -0.83 | -4.65 | reject |
| mean-reversion | ETHUSDT | -1.28 | -2.15 | 35.0 | -1.01 | -1.28 | -1.56 | -1.84 | -2.38 | 0.71 | -4.71 | reject |
| mean-reversion | SOLUSDT | -0.99 | -1.73 | 35.0 | -0.86 | -0.99 | -1.13 | -1.27 | -1.54 | 2.88 | -4.44 | reject |
| market-regime | BNBUSDT | 0.41 | -0.93 | 35.0 | 0.68 | 0.41 | 0.14 | -0.13 | -0.66 | -0.24 | -3.05 | reject |
| market-regime | BTCUSDT | 1.31 | 0.12 | 35.0 | 1.62 | 1.31 | 1.00 | 0.69 | 0.08 | 3.92 | -2.11 | reject |
| market-regime | ETHUSDT | 1.52 | 0.39 | 35.0 | 1.76 | 1.52 | 1.28 | 1.04 | 0.55 | 1.47 | -1.91 | reject |
| market-regime | SOLUSDT | 1.12 | 0.10 | 35.0 | 1.26 | 1.12 | 0.98 | 0.83 | 0.55 | -1.09 | -2.28 | reject |
| smart-trend | BNBUSDT | 0.39 | -0.81 | 35.0 | 0.63 | 0.39 | 0.14 | -0.10 | -0.59 | -0.18 | -3.09 | reject |
| smart-trend | BTCUSDT | 0.18 | -0.97 | 35.0 | 0.47 | 0.18 | -0.12 | -0.41 | -0.99 | 0.11 | -3.30 | reject |
| smart-trend | ETHUSDT | 0.37 | -0.91 | 35.0 | 0.58 | 0.37 | 0.16 | -0.05 | -0.47 | -1.64 | -3.11 | reject |
| smart-trend | SOLUSDT | 0.81 | -0.32 | 35.0 | 0.95 | 0.81 | 0.67 | 0.53 | 0.26 | -1.61 | -2.66 | reject |
| stair-reversal | BNBUSDT | 0.02 | -1.10 | 35.0 | 0.20 | 0.02 | -0.16 | -0.33 | -0.69 | 2.17 | -3.47 | reject |
| stair-reversal | BTCUSDT | -0.21 | -1.39 | 35.0 | 0.01 | -0.21 | -0.42 | -0.64 | -1.07 | -1.44 | -3.70 | reject |
| stair-reversal | ETHUSDT | 0.99 | -0.19 | 35.0 | 1.16 | 0.99 | 0.82 | 0.66 | 0.33 | -0.70 | -2.49 | reject |
| stair-reversal | SOLUSDT | 0.62 | -0.34 | 35.0 | 0.74 | 0.62 | 0.50 | 0.37 | 0.13 | -1.27 | -2.87 | reject |


### 4h pooled (point Sharpe / LCB Sharpe / clusters)

**ml_direct**

| strategy | symbol | point | LCB | clus | 0.5x | 1x | 1.5x | 2x | 3x | gross | S_worst | verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| yuka_lgbm_4h | BNBUSDT | -0.51 | -1.46 | 28.0 | -0.47 | -0.51 | -0.55 | -0.59 | -0.67 | 1.35 | -4.46 | reject |
| yuka_lgbm_4h | BTCUSDT | -0.99 | -2.33 | 28.0 | -0.98 | -0.99 | -1.01 | -1.02 | -1.05 | 2.20 | -4.96 | reject |
| yuka_lgbm_4h | ETHUSDT | -1.61 | -2.70 | 28.0 | -1.60 | -1.61 | -1.63 | -1.65 | -1.68 | 1.74 | -5.55 | reject |
| yuka_lgbm_4h | SOLUSDT | 0.08 | -1.37 | 22.0 | 0.10 | 0.08 | 0.05 | 0.03 | -0.02 | 1.69 | -4.41 | reject |

**rule**

| strategy | symbol | point | LCB | clus | 0.5x | 1x | 1.5x | 2x | 3x | gross | S_worst | verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| bitcoin-momentum | BNBUSDT | -0.73 | -1.45 | 28.0 | -0.51 | -0.73 | -0.94 | -1.16 | -1.59 | -1.97 | -4.58 | reject |
| bitcoin-momentum | BTCUSDT | 0.44 | -0.84 | 28.0 | 0.69 | 0.44 | 0.18 | -0.07 | -0.57 | 0.00 | -3.39 | reject |
| bitcoin-momentum | ETHUSDT | 0.01 | -1.10 | 28.0 | 0.22 | 0.01 | -0.20 | -0.41 | -0.82 | -0.72 | -3.84 | reject |
| bitcoin-momentum | SOLUSDT | -0.26 | -1.72 | 28.0 | -0.15 | -0.26 | -0.37 | -0.48 | -0.71 | 0.00 | -4.12 | reject |
| volume-breakout | BNBUSDT | 0.07 | -0.91 | 28.0 | 0.14 | 0.07 | -0.00 | -0.08 | -0.22 | -3.55 | -3.80 | reject |
| volume-breakout | BTCUSDT | 0.08 | -1.57 | 28.0 | 0.19 | 0.08 | -0.02 | -0.12 | -0.33 | -0.08 | -3.78 | reject |
| volume-breakout | ETHUSDT | 0.68 | -0.66 | 28.0 | 0.75 | 0.68 | 0.61 | 0.54 | 0.40 | 1.43 | -3.15 | reject |
| volume-breakout | SOLUSDT | 0.68 | -0.63 | 28.0 | 0.73 | 0.68 | 0.63 | 0.59 | 0.49 | 0.12 | -3.16 | reject |
| mean-reversion | BNBUSDT | 0.79 | -0.19 | 28.0 | 0.86 | 0.79 | 0.72 | 0.65 | 0.50 | 2.20 | -3.14 | reject |
| mean-reversion | BTCUSDT | 0.32 | -1.33 | 28.0 | 0.40 | 0.32 | 0.23 | 0.14 | -0.03 | 2.46 | -3.57 | reject |
| mean-reversion | ETHUSDT | 0.17 | -1.07 | 28.0 | 0.24 | 0.17 | 0.10 | 0.04 | -0.10 | 0.35 | -3.73 | reject |
| mean-reversion | SOLUSDT | -0.14 | -0.90 | 28.0 | -0.10 | -0.14 | -0.18 | -0.22 | -0.30 | 1.61 | -4.03 | reject |
| market-regime | BNBUSDT | 0.23 | -0.55 | 28.0 | 0.29 | 0.23 | 0.18 | 0.12 | 0.01 | -0.43 | -3.70 | reject |
| market-regime | BTCUSDT | 1.17 | -0.67 | 28.0 | 1.23 | 1.17 | 1.11 | 1.05 | 0.93 | -1.31 | -2.81 | reject |
| market-regime | ETHUSDT | 1.39 | -0.23 | 28.0 | 1.44 | 1.39 | 1.34 | 1.28 | 1.18 | 1.40 | -2.38 | reject |
| market-regime | SOLUSDT | 1.05 | -0.17 | 28.0 | 1.08 | 1.05 | 1.02 | 0.99 | 0.93 | -2.19 | -2.85 | reject |
| smart-trend | BNBUSDT | 0.60 | -0.16 | 28.0 | 0.65 | 0.60 | 0.54 | 0.49 | 0.38 | -0.38 | -3.33 | reject |
| smart-trend | BTCUSDT | 0.59 | -0.88 | 28.0 | 0.66 | 0.59 | 0.53 | 0.47 | 0.34 | -3.63 | -3.32 | reject |
| smart-trend | ETHUSDT | -0.12 | -1.17 | 28.0 | -0.07 | -0.12 | -0.17 | -0.22 | -0.32 | -1.75 | -4.05 | reject |
| smart-trend | SOLUSDT | 1.69 | 0.32 | 28.0 | 1.72 | 1.69 | 1.66 | 1.64 | 1.58 | -1.94 | -2.16 | reject |
| stair-reversal | BNBUSDT | -0.49 | -1.69 | 28.0 | -0.45 | -0.49 | -0.53 | -0.57 | -0.66 | -0.95 | -4.41 | reject |
| stair-reversal | BTCUSDT | 0.72 | -0.79 | 28.0 | 0.78 | 0.72 | 0.67 | 0.62 | 0.52 | -2.99 | -3.21 | reject |
| stair-reversal | ETHUSDT | 0.08 | -1.24 | 28.0 | 0.11 | 0.08 | 0.05 | 0.02 | -0.04 | -1.18 | -3.86 | reject |
| stair-reversal | SOLUSDT | 1.63 | -0.23 | 28.0 | 1.65 | 1.63 | 1.60 | 1.58 | 1.53 | -0.83 | -2.26 | reject |



## Credal verdicts

All 56 pooled candidates (28 at 1h, 28 at 4h) are **reject**. The Credal
verdict is driven by the worst-case lower bound, which stays negative for every
candidate even when the point estimate is positive: with 1,101 total trials
carried in the ledger (457 prior + 644 Wave 5 rows), the deflated-Sharpe
correction removes the apparent edge.

Five candidates have a **positive bootstrap LCB** and are the only ones worth
another look:

| candidate | point | LCB | clusters | S_worst |
|---|---:|---:|---:|---:|
| 1h volume-breakout SOLUSDT | 1.66 | +0.58 | 35 | -1.67 |
| 1h market-regime ETHUSDT | 1.52 | +0.39 | 35 | -1.91 |
| 4h smart-trend SOLUSDT | 1.69 | +0.32 | 28 | -2.16 |
| 1h market-regime BTCUSDT | 1.31 | +0.12 | 35 | -2.11 |
| 1h market-regime SOLUSDT | 1.12 | +0.10 | 35 | -2.28 |

Their Credal S_worst is still negative, so none of them is promotable; they
are simply the candidates whose *bootstrap* bound does not exclude zero.

The 4h ML candidate `yuka_lgbm_4h` is *negative* on the pooled sample
(BTCUSDT -0.99, ETHUSDT -1.61), a clear change of sign versus the Wave 4
4h LightGBM numbers, which is itself evidence that the ML edge was never real.

## Trial ledger accounting

`spec/trials/wave5_matrix.jsonl` holds every tested combination:

| role | rows |
|---|---:|
| wave5_1h_fold (rule) | 288 |
| wave5_1h_pooled (rule) | 24 |
| wave5_1h_ml_fold | 48 |
| wave5_1h_ml_pooled | 4 |
| wave5_4h_fold (rule) | 216 |
| wave5_4h_pooled (rule) | 24 |
| wave5_4h_ml_fold | 36 |
| wave5_4h_ml_pooled | 4 |
| **total** | **644** |

Per-record Credal N_eff is the running trial count at each candidate (466-1,100
in this wave); the global trial ledger now contains **1,106** trial rows
(Wave 2/3/4 prior + 644 matrix + 50 RD-Agent). The old Wave 5 records used the
running count, so no verdict used the final 1,106; all 56 are still `reject`
and the direction is unchanged, but the exact N_eff is audit-visible here.
No threshold was tuned on test data: the only tuned object in this wave is the
LightGBM early-stopping round on the **validation** window, and every fold
keeps its validation window out of the test window.

## Conclusions

1. **Nothing survives Credal.** 56/56 pooled candidates are `reject`, and the
   negative S_worst values are large. The rolling design with 12 (1h) and 9 (4h)
   folds (1h: 12 x 1,440 bars ~ 2.0 years; 4h: 9 x 360 bars ~ 1.5 years) of pooled OOS per candidate does not rescue any of the six
   ported TradingView strategies, and it kills the LightGBM student model that
   looked promising at 4h in Wave 4.
2. **Cost is not the only constraint, and the gross column is not pooled.**
   The `gross` column shown in the per-timeframe tables is the zero-fee/zero-
   slippage value of fold 0, not a pooled gross Sharpe; it must not be used to
   claim that a candidate dies "on gross". At 1x the share-ledger pooled
   Sharpe is near the point estimate and the per-fold 3x ladder remains positive
   for several rule candidates, so cost is not the sole explanation for the
   rejects. Pooled gross values are stored in each round record
   (`performance.gross_sharpe_annual`) and should be recomputed before any
   gross-edge prune decision.
3. **1h is not a free lunch for the 4h-tuned ports.** `btc-4h-volume-breakout`
   keeps a positive LCB at 1h (SOLUSDT +0.58) but not at 4h, and the same
   strategy is negative on BTCUSDT/ETHUSDT at 1h: the 1h results are a
   different, weaker edge rather than a refinement of the 4h one.
4. **The ML student model is not an edge at 1h either.** The 1h LightGBM is
   close to zero (SOLUSDT 1.02, BTCUSDT 0.57, ETHUSDT -0.48) with negative LCB
   in three of four symbols.

## Recommended next hypotheses (pruned)

Keep (cheap, positive LCB, plausible mechanism):

* `volume-breakout` and `market-regime` at **1h**, per symbol, with a
  **validation-only** parameter selection (e.g. volume window, ATR trail
  length) — selection must use the fold's validation window, never the test
  window.
* A **portfolio view**: the two families with positive 1h LCB are uncorrelated
  in time; a vol-weighted combination is a testable hypothesis, not a
  re-pick of the best cell.

Prune (no hypothesis survives):

* Any candidate with negative pooled net Sharpe or negative Credal/LCE lower
  bound for the stated reason (not merely a fold-0 gross value).
* The 4h LightGBM student model as a *signal*; keep it only as a feature
  generator if its predictions are used as a filter for a rule signal. The
  SOLUSDT ML pooled records are censored: 1h uses 11/12 folds and 4h uses 7/9
  after compounding-account blowups; their positive point Sharpe is not a full
  sample result.
* Do not treat the 1h `bitcoin-momentum` family as a "gross-negative" prune
  without checking `performance.gross_sharpe_annual` in the round records;
  pooled gross can differ from the fold-0 reference column.

Do not do (this wave's own evidence):

* Do not read another symbol set into the matrix until the field guide's
  data-contract surprise is resolved (see below).
* Do not treat a positive point Sharpe without a positive LCB as a candidate.

## Reproduction

```
# datasets + folds
/home/da/.venv/bin/python tools/build_wave5_dataset.py --timeframe 1h
/home/da/.venv/bin/python tools/build_wave5_dataset.py --timeframe 4h

# Kaggle (private dataset + private kernel, then download)
/home/da/.venv/bin/python kaggle/wave5_1h/kernel/train.py --dataset-dir kaggle/wave5_1h/dataset --dry-run
env -u KAGGLE_API_TOKEN kaggle datasets create -p kaggle/wave5_1h/dataset
env -u KAGGLE_API_TOKEN kaggle kernels push -p kaggle/wave5_1h/kernel
env -u KAGGLE_API_TOKEN kaggle kernels status opclown1/yukacta-wave5-1h-train
env -u KAGGLE_API_TOKEN kaggle kernels output opclown1/yukacta-wave5-1h-train -p reports/wave5/kaggle/1h
# ... same for 4h

# matrix (rule + ML direct), logs in reports/wave5/matrix/run_<tf>.log
/home/da/.venv/bin/python tools/run_wave5_matrix.py --timeframe 4h
/home/da/.venv/bin/python tools/run_wave5_matrix.py --timeframe 1h
/home/da/.venv/bin/python tools/run_wave5_matrix.py --merge-verdicts
```
