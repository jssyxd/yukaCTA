# Wave 3 — pre-registered selection rule

**Status:** frozen before any Wave 3 candidate is evaluated.
**Owner:** captain. **Changed only by a new dated version; never tuned after results.**

**Data source:** Bybit governed lake, linear perpetuals, 1h (and 4h where stated):
`/home/da/桌面/iflow/database/03_governed_lake/v2_parquet_lake/crypto/bybit_perpetuals/`.
No other exchange OHLCV is allowed. Symbols: BTCUSDT, ETHUSDT primary; BNBUSDT,
SOLUSDT auxiliary only if explicitly included in a round.

## 1. D0 windows (user-confirmed option B)

`3.data-timeframe.txt` requires three windows and a last-12-month holdout; these
cannot both be training constraints. The user confirmed option B on 2026-12-22:

| block | UTC interval (half-open) | use |
|---|---|---|
| history | `[2021-12-21T20:00Z, 2025-12-20T00:00Z)` | rolling/expanding train + validation + fold test only |
| sealed holdout | `[2025-12-20T00:00Z, 2026-12-20T00:00Z)` | untouched until the single final unlock |
| three reference windows | `2026-11-20..12-20`, `2026-09-20..11-20`, `2025-09-20..2026-09-20` (within holdout) | holdout-only stratified reporting; never training weights |

Explicit waiver: the three reference windows are not used as training samples. They
are reported separately inside the holdout. Holdout rows are physically excluded from
every training/validation/test fold; code must assert `max(timestamp) < holdout_start`
for all fit inputs.

## 2. Windows, splits, purge and embargo

- Information span of a label:
  `L = execution_lag_bars + max(label_horizon_bars, max_holding_bars, triple_barrier_bars)`.
- Default frozen values: `execution_lag_bars = 1`, `label_horizon_bars = 24`,
  `max_holding_bars = 24`, `triple_barrier_bars = None`, `embargo_bars = 24`.
  Therefore `gap_bars = 1 + max(24, 24) + 24 = 49` bars at every boundary.
- If a strategy uses a holding period >24 bars, it must use the larger `L` before
  the fold is created; the fold artifact records the values used.
- Fold shape: rolling 12-month train (`8760` 1h bars), 2-month validation (`1440`),
  1-month test (`720`), step 1 month (`720`). Expanding variants allowed only if
  declared in the round artifact before seeing results.
- Every boundary (train->validation, validation->test, adjacent folds) has at least
  `gap_bars`; adjacent test windows do not overlap. `tools/split_guard.py` must
  validate all folds; a failure stops the round.
- `signal_lag_bars = 0` is allowed only with `execution_price = "next_open"`.
  No same-bar close/vwap execution.

## 3. D1 training weights (user-accepted 2026-12-22)

For each fold, with validation start time `t_val_start` (UTC bar-close timestamp),
and training bar close time `t_i`:

```
d_i = max(0, (t_val_start - t_i) / 86400)          # age in days
w_i = max(0.25, 0.5 ** (d_i / 180.0))             # half-life 180 days, floor 0.25
w_i = w_i / mean(w over this fold's training rows) # normalize to mean 1
```

- Applied **only** to training rows used to fit the model.
- Validation, fold-test, OOS, holdout and all reported metrics are **unweighted**
  (`w = 1`).
- No holdout row can receive a weight; any `t_i >= holdout_start` is an error.
- The half-life (180 days), floor (0.25), normalization and reference
  `t_val_start` are frozen. They are recorded in each fold artifact and in the
  round record. Changing them counts as a new trial.

## 4. Labels, objective and selection

- Candidate labels: forward log return over `H in {1, 4, 24}` bars; neutral band
  and threshold frozen in the round record before the run. **Features and signals**
  at `t_i` use only bars closed at or before `t_i`; the **forward-return label** at
  `t_i` deliberately uses bars `(t_i, t_i + H]` and must be NaN when any required
  future bar is missing. This label uses future data by construction and is never
  an input feature; the purge/embargo gap prevents label windows straddling splits.
- Objective: annualised **net** Sharpe on the validation window, using the cost
  model declared below. Gross Sharpe is diagnostic only.
- Selection: choose the incumbent on validation; never select using fold-test or
  holdout. A candidate is rejected if validation net Sharpe <=0 or if it fails any
  integrity check.
- Trials: every feature, threshold, horizon, label rule, model hyperparameter,
  strategy variant and ablation selection is counted in the global append-only
  trial ledger. Failures/timeouts count. Wave 3 inherits Wave 2's **363**
  hypotheses on BTCUSDT: `n_trials = 363 + new_trials`; `n_rounds_on_same_data`
  and `same_bars_reused_across_rounds = true` are recorded whenever earlier data
  are reused. This is deliberately conservative for all Wave 3 symbols.
- `n_trials` for Credal uses `max(declared n_trials, implied search-space lower
  bound)` from `src/yuka/credal.py`; never reset per fold.

## 5. Costs and metrics

- Bybit linear baseline: taker 5.5 bps + slippage 2.0 bps **one way**;
  funding charged at actual funding timestamps from `bybit_<SYM>_funding.parquet`
  (event-driven, never hardcoded 00/08/16). Keep the legacy 5+2 bps comparison
  only as a diagnostic.
- Cost ladder: 0.5x, 1x, 1.5x, 2x, 3x base costs; report net Sharpe at each.
- Required outputs per symbol x fold x window: IS validation/test metrics, OOS
  metrics, Net Expectancy, PnL, Profit Factor, Sharpe, Calmar, MaxDD, win rate
  (diagnostic), turnover, trade count, funding cost, slippage cost, subwindows,
  monthly clustered bootstrap 95% CI (fixed seed, >=5000 resamples).

## 6. Power analysis (must be reported, not hidden)

For `n` bars and 24/7 hourly bars (`8766` bars/year), annualised Sharpe standard
error is approximately `SE = sqrt(8766/n)`. At 80% power and two-sided 5%:
`MDE = (z_0.975 + z_0.80) * SE = 2.8016 * sqrt(8766/n)`.

| OOS length | n bars | SE | MDE (annualised Sharpe) |
|---|---:|---:|---:|
| 3 months | 2190 | 2.00 | 5.60 |
| 6 months | 4380 | 1.414 | 3.96 |
| 12 months | 8760 | 1.001 | 2.80 |

Consequence: a 12-month holdout cannot reliably detect a true Sharpe of 1.2 with
80% power at 5% significance. Do not turn a fixed 1.2 threshold into a pass/fail
claim. Report `S_worst`, DSR, adjusted p, MDE and the CI; use `credal.py` verdicts.
`insufficient_evidence` is a legitimate, honest result.

## 7. Acceptance gates

| gate | rule |
|---|---|
| Credal | `verdict == accept` passes; `accept_with_caution` needs human review; `reject` blocks promotion; `insufficient_evidence` is reported |
| Credal lower bound | `S_worst > 0` required for promotion |
| DSR / adjusted p | DSR >= 0.95 and adjusted p <= 0.05 for `accept` (as implemented) |
| Net Sharpe | target >=1.2, stretch >=1.8; always report MDE and CI, never claim undetectable values |
| MaxDD | <=15% single symbol target, 20% hard ceiling |
| Profit Factor | >=1.4 |
| Costs | survives 1.5x and 2x; edge must not collapse by >80% gross->net |
| Stability | profitable in >=2/3 subwindows; regime shift check passes or is disclosed |
| Sample | OOS >=2190 bars for Credal; monthly cluster bootstrap with declared cluster count |
| Holdout | read once after incumbent freeze; hash/manifest recorded; no tuning after |

## 8. Holdout unlock procedure

Before unlock, freeze: candidate, features, weights, model version, cost model,
fold definitions, and a SHA-256 manifest of the holdout slice. Unlock exactly once
in a separate evaluator job. Any post-unlock change creates a new round and cannot
reuse the same holdout claim; the trial counter continues.

## 9. Machine-readable block

```json
{
  "d0": "B",
  "holdout_start_utc": "2025-12-20T00:00:00Z",
  "holdout_end_utc": "2026-12-20T00:00:00Z",
  "history_start_utc": "2021-12-21T20:00:00Z",
  "train_bars": 8760,
  "val_bars": 1440,
  "test_bars": 720,
  "step_bars": 720,
  "execution_lag_bars": 1,
  "label_horizon_bars": 24,
  "max_holding_bars": 24,
  "embargo_bars": 24,
  "gap_bars": 49,
  "weight_half_life_days": 180,
  "weight_floor": 0.25,
  "weight_normalization": "mean_one_per_train_fold",
  "weight_scope": "train_only",
  "inherited_trials": 363,
  "fee_bps_one_way": 5.5,
  "slippage_bps_one_way": 2.0,
  "cost_ladder": [0.5, 1.0, 1.5, 2.0, 3.0],
  "min_oos_bars": 2190,
  "bootstrap_resamples": 5000,
  "bootstrap_seed": 20261222
}
```
