# Credal Review Reference

Implementation: `src/yuka/credal.py`; contract: `yuka.credal.round-record/1`.

The review is an offline anti-overfitting / anti-hallucination gate. It takes a round record and returns a verdict driven by the **worst-case** Sharpe `S_worst`, not the point estimate.

## Required record fields

- `strategy`: name, `bar_interval_minutes`, `signal_lag_bars`, `execution_price`, `signal_change_rate_per_bar`.
- `data`: IS/OOS periods, `n_bars_is`, `n_bars_oos`, purge and embargo bars, OOS returns, regime stats.
- `performance`: IS/OOS annual Sharpe, net Sharpe, gross Sharpe, skew, excess kurtosis, wins, turnover, cost sensitivity (0.5x..3x), subwindows, IS/OOS regime stats.
- `hypothesis_search`: `n_trials`, factor expressions tried, rounds on same data, selection flags.

## Checks

| Check | Blocks? | Meaning |
|---|---|---|
| deflated Sharpe | yes | point Sharpe vs best-of-N noise |
| credal Sharpe bounds | yes | `S_worst > 0` required |
| credal win rate | warn | imprecise Beta interval over win rate |
| sample size adequacy | yes | OOS bars vs minimum/power |
| purge/embargo integrity | yes (integrity) | real timestamp gap |
| cost sensitivity | yes | net edge and break-even cost |
| stability | warn/fail | profitability across subwindows |
| look-ahead red flags | yes (integrity) | lag/execution/turnover consistency |
| regime transfer | warn/fail | IS vs OOS volatility/mean shift |
| feature drift | advisory | PSI/KS OOD signal |
| data snooping/reuse | warn/fail | trial reuse and selection |
| hyperparameter load | warn/fail | OOS bars per tuned knob |

## Verdicts

- `accept`: eligible only for a separate untouched holdout/prospective protocol; never live.
- `accept_with_caution`: fix warnings or use new data.
- `insufficient_evidence`: extend OOS/folds; do not promote.
- `reject`: kill or redesign; write down the failed premise.

## Wave 4 example

- Pooled OOS 4,320 bars (6 folds × 720), 4h annualisation 2,190.
- `S_worst = point Sharpe − expected max noise Sharpe − 1.645 × SE`.
- Even when pooled bars exceed the minimum, selection bias with `n_trials=457` often forces `adjusted_p` near 1 and `reject`; that is the review doing its job.
- A pooled record is still a non-contiguous OOS span (folds separated by validation/gap), so `purged_embargo_integrity` may warn on `bar_count_drift_fraction`; report it and do not hide it by faking `n_bars_oos`.

## Rules

- Never edit a verdict JSON by hand.
- Always report `S_worst` and the blocking reasons.
- `reject`/`insufficient_evidence` is a result, not a reason to rerun until it passes.
- If a retry is a new hypothesis, increment `n_trials` before rerunning.
