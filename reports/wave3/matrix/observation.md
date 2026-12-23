# Wave A matrix observation (2026-12-23)

Window: `2025-09-20T00:00:00Z` .. `2025-12-20T00:00:00Z` (history only; no holdout rows).
Strategies: 6 fetched TV ports x BTCUSDT/ETHUSDT x 1h/4h = 24 rule slices.
ML: Kaggle LightGBM (`ret_h24`) 3 folds x BTC/ETH = 6 `ml_direct` slices (fold test windows).
Cost: baseline 5.75 bps one-way (5.5 fee + 2.0 slippage), event-driven funding; no cost ladder.
Reconciliation: 30/30 unit tapes passed; 22/30 full-strategy reconciliation passed; 8 residuals
(4 volume-breakout, 1 mean-reversion BTC 4h, 3 LGBM) are recorded in result.json.

## Stage summary

| strategy | tf | n slices | mean net Sharpe | best | trades |
|---|---:|---:|---:|---:|---:|
| bitcoin-momentum | 1h | 2 | -1.78 | -1.22 | 210 |
| bitcoin-momentum | 4h | 2 | -0.76 | 1.12 | 44 |
| btc-4h-volume-breakout | 1h | 2 | 0.86 | 1.36 | 38 |
| btc-4h-volume-breakout | 4h | 2 | 1.70 | 2.60 | 38 |
| btc-mean-reversion | 1h | 2 | -0.24 | 0.40 | 156 |
| btc-mean-reversion | 4h | 2 | 2.99 | 4.18 | 44 |
| market-regime | 1h | 2 | 0.47 | 1.03 | 43 |
| market-regime | 4h | 2 | 1.90 | 4.08 | 8 |
| smart-trend | 1h | 2 | -3.44 | -3.15 | 136 |
| smart-trend | 4h | 2 | -1.96 | -1.71 | 34 |
| stair-reversal | 1h | 2 | -2.33 | -2.09 | 104 |
| stair-reversal | 4h | 2 | -4.61 | -4.25 | 32 |
| yuka_lgbm | 1h | 6 | -1.33 | 1.16 | 61 |

Full slice table: `reports/wave3/matrix/stage_table.csv`. Kaggle outputs:
`reports/wave3/kaggle/run2/` (`results.json`, models, predictions).

## Reading

- The strongest single-window numbers are 4h mean-reversion (ETH 4.18), market-regime
  (BTC 4.08) and volume-breakout (ETH 2.60). These are **one 3-month window** and
  market-regime 4h has only 4 trades; they are not evidence of a persistent edge.
- 1h results are mostly negative or weak; the `yuka_lgbm` 3-fold test Sharpe is mixed
  (-4.9 to +1.16) and uses `ret_h24` with sign predictions, so it is exploratory.
- Every slice is currently a trial in the search space; Wave 2 inherited 363 trials
  must be added to `n_trials` in the round record. No Credal verdict has been computed
  yet; no slice is promoted. The sealed holdout was never read.

## Rolling 4h check (3 frozen folds)

The three 4h leaders were also run on the 3 frozen test folds
(`reports/wave3/matrix/stage_table_wave_b.csv`; same baseline costs, full sizing):

| strategy | symbol | mean Sharpe across folds | min | max | trades | recon passed |
|---|---|---:|---:|---:|---:|---:|
| btc-4h-volume-breakout | BTCUSDT | +6.49 | -0.08 | +12.03 | 11 | 0/3 |
| btc-4h-volume-breakout | ETHUSDT | -0.10 | -8.84 | +8.28 | 11 | 1/3 |
| btc-mean-reversion | BTCUSDT | -6.81 | -14.27 | -2.97 | 25 | 1/3 |
| btc-mean-reversion | ETHUSDT | -1.39 | -4.68 | +4.68 | 21 | 0/3 |
| market-regime | BTCUSDT | -0.01 | -10.79 | +7.23 | 7 | 3/3 |
| market-regime | ETHUSDT | +0.13 | -3.02 | +3.42 | 6 | 3/3 |

These are tiny-trade, high-variance estimates (many folds have 1-6 trades), and
volume-breakout/mean-reversion full-strategy reconciliation is not consistently
passing. They are observations only; none is promotable. The next wave must use
vol-target sizing, more folds/data, and a reconciled execution path before any
Credal record is considered.

## Next-wave decision (proposed)

1. **Wave B (4h first)**: run the three 4h leaders (volume-breakout, mean-reversion,
   market-regime) across all 3 frozen folds on BTC/ETH, with cost ladder 0.5x..3x and
   round-record/Credal review. Keep 1h only for strategies with positive validation
   evidence; drop smart-trend and stair-reversal from the next wave unless a new
   pre-registered hypothesis explains the gap.
2. **ML**: add 4h dataset/folds (features aligned at 4h close), run LightGBM with
   validation-only selection, save fold predictions, and backtest both `ml_direct`
   and `ml_meta`; include SHAP/importance and ablation of F56/F57/F58/F59 and funding/OI.
3. **Reconciliation**: RESOLVED 2026-12-23. Added an independent share-accounting
   ledger (`src/yuka/nautilus/ledger.py`) matching Nautilus fixed-quantity execution;
   Wave A is 30/30 reconciled and Wave C is 36/36 reconciled. Legacy fraction-engine
   drift remains visible as `legacy_diffs`.
4. **RD-Agent**: runtime installed at `/home/da/.cache/venvs/rdagent`, conda shim and
   governed-lake data prep wired; one factor-loop iteration completed and recorded at
   `reports/wave3/rdagent/` (3 factors proposed, OOS Sharpe -4.75, feedback rejects
   replacement). Embedding network is blocked in this environment;
   `YUKA_RDAGENT_LOCAL_EMBEDDING=1` provides a deterministic knowledge-base fallback.
   Do not substitute local ad-hoc factors.
5. **Credal gate**: build one round record per matrix slice with `n_trials=363+new`,
   monthly clustered bootstrap, cost ladder, and run `tools/review_round.py
   --fail-on-reject`; only `accept` can enter Wave C/incumbent. Holdout remains sealed.

## Wave C follow-up (2026-12-23)

- 4h × 6 strategies × BTC/ETH × 3 frozen folds = 36 slices; all 36 reconciled
  (unit tape and share-ledger full strategy). Table:
  `reports/wave3/matrix/stage_table_wave_c.csv`.
- Cost ladder (0.5x, 1x, 1.5x, 2x, 3x) computed with the share-ledger execution model.
- Credal review: 36 round records, **22 reject / 14 insufficient_evidence**, zero
  accept. Verdicts: `reports/wave3/rounds_4h_verdicts.json` and `.md`.
- Per-fold 4h OOS is only 179–180 bars (about 30 days) with 1–17 trades, far below
  the 2190-bar Credal sample threshold. Treat all Wave C edges as exploratory only.
- Kaggle LightGBM run2 still has 3 fold models; test hit rate 0.484–0.555, test
  Pearson -0.019–0.126; no promotion.
