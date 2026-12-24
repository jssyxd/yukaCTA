# Lookahead Audit Checklist

Run before any strategy enters a matrix or is promoted.

- [ ] Bars indexed by UTC close; no still-forming bar.
- [ ] `ts_init == bar_close`, `ts_event == bar_open`, difference equals timeframe.
- [ ] Features at row `t` use only bars closed at or before `t` (including rolling windows).
- [ ] Higher-timeframe features use only completed HTF bars and declared shift.
- [ ] Forward label at `t` reads `(t, t+H]`; gaps produce NaN.
- [ ] Signal at bar `t` executes at `t+1` open (or documented equivalent) and the adapter proves it.
- [ ] Prefix invariance test passes on truncated history.
- [ ] No `shift(-1)`/negative shift or future join in feature code.
- [ ] No zero-fill of warm-up or missing bars.
- [ ] No symbol ID/PID or calendar feature used to memorize the asset.
- [ ] No holdout rows in train/val/test artifacts or logs.
- [ ] No test-window data used for early stopping, threshold selection or feature selection.
- [ ] Cost and funding timestamps are event-time aligned, not bar-open default.
- [ ] Turnover <= 2x declared signal change rate; no impossible fills.
- [ ] Reconciliation passes; residuals explained.
- [ ] 4h or other timeframe uses the correct annualisation factor.
