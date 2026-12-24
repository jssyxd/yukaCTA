# Backtest and Rolling Retraining Reference

## Execution contract

- Signal known at bar `t` close.
- Fill at next bar open; on continuous Bybit bars `close[t] == open[t+1]`, but the adapter still verifies `ts_init`/`ts_event` and visibility.
- NautilusTrader is the event-driven authority; an independent pure share-accounting ledger is the reconciliation reference.
- Nautilus holds base-asset quantity; the ledger must mirror that, not the legacy continuous-fraction engine.
- Funding is charged on the recorded position from raw settlement events; it is not native to the Nautilus account.

## Reconciliation

Two layers:

1. **Unit tape**: commission and funding arithmetic vs reference, tolerance `1e-6`.
2. **Full strategy**: net return, net Sharpe, turnover, trade count and funding cost vs the share ledger, with frozen tolerances.

A slice that fails reconciliation is `status=error` and excluded from pooled promotion aggregates. Legacy fraction-engine deltas are retained as `legacy_diffs`.

## Rolling folds

Use `tools/rolling_splits.py`:

```python
from rolling_splits import build_rolling_folds, annotate_folds
folds = build_rolling_folds(
    n_bars=8754, train_bars=1620, val_bars=270, test_bars=720, gap_bars=49
)
```

Wave 4 shape on 4h:

- training: 1,620 bars = 270 days rolling lookback;
- validation: 270 bars = 45 days;
- test: 720 bars = 120 days;
- gap: 49 bars at train→val and val→test;
- 6 folds, total pooled OOS 4,320 bars = 720 days;
- later folds reuse prior test bars as historical training history (rolling retrain), but never their own future test bars;
- all bars strictly before the sealed holdout.

Timestamp semantics are half-open `[start, end)`. The fold artifact stores `*_end_ts` as the first bar after the block so `wrangle_frame(start, end)` and Kaggle `slice_rows` include exactly the intended bars.

## Why previous 4h folds were underpowered

- 3 folds × 180 bars test = 540 OOS bars, each fold 30 days.
- Credal minimum OOS is 2,190 bars; per-fold verdict was inevitably `insufficient_evidence`.
- Fixed by 6 folds × 720 bars = 4,320 pooled OOS bars and pooled Credal review.
- Additional fix: 4h annualisation changed from the 1h constant 8,760 to 2,190; earlier 4h Sharpe was inflated by `sqrt(6)`.

## Pooled metrics

For each strategy/asset:

1. concatenate per-fold net returns in fold order (fold 0..5);
2. compute Sharpe with `periods_per_year=2190`;
3. report per-fold net return as subwindows for stability;
4. compute cost ladder on the same pooled construction;
5. build Credal record with actual pooled returns and honest `n_bars_oos`.

## Stress testing

- cost ladder `[0.5, 1.0, 1.5, 2.0, 3.0]` on fee + slippage; funding unscaled;
- gross-of-fee/slippage ledger for cost-collapse check;
- funding/OI coverage and multi-settlement checks;
- turnover and trade count plausibility;
- regime transfer (trend up/down, volatility);
- future: borrow cost, basis, max participation, exchange outage.
