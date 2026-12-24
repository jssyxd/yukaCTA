# Feature Mining and Ablation Reference

## Hypothesis budget

Every expression, parameter set, feature group, model class and threshold is a trial. Maintain an append-only ledger (JSONL/TSV) with:

```text
trial_id, wave, date, source, expression, params, folds, data_hash, cost_model, metrics, verdict, owner
```

The Credal deflated Sharpe uses `n_eff`; unreported trials make the result invalid. Wave 4 inherits 429 prior trials and uses `n_trials=457`.

## Expression discipline

- Features only read closed bars up to `t`.
- Forward labels read `(t, t+H]`; gaps produce NaN, never shorter horizons.
- No symbol ID, product ID, seasonal calendar or month-of-year leakage unless the exact strategy is cross-sectional and the feature is explicitly justified and tested.
- Scale by ATR or rolling std using the same window and sample semantics as the source. Clip outliers only if the source does and the choice is pre-registered.
- Keep feature names stable across folds and assets.

## Mining loop

1. Write the economic rationale and expected sign.
2. Compute the factor on train only; check coverage, NaN, infinities, distribution.
3. Run purged walk-forward validation on registered folds.
4. Report IC/pearson, hit rate, turnover, cost-adjusted return, feature importance/gain and SHAP.
5. Add it to a model only if it survives ablation and feature stability checks.

## Ablation

Required ablations for a model with feature groups:

- remove each group (momentum, mean-reversion, channel, trend/acceleration, efficiency, ATR structure, volume, funding/OI);
- permutation importance on validation;
- top-20 feature overlap across folds (stability);
- correlation/VIF pruning on train only;
- asset ablation: does the edge survive when one symbol is removed?

## RD-Agent / AlphaGPT notes

- RD-Agent and AlphaGPT are hypothesis generators, not evidence. Their output enters the same trial ledger and fold protocol.
- Run factor evaluation on governed pre-holdout history only.
- A generated factor that only improves one fold or one symbol is a hypothesis, not a result.
- Log failed generations too (the trial count must include them).

## Anti-overfitting checklist

- [ ] No selection on pooled OOS.
- [ ] Validation used for hyperparameters/early stopping only.
- [ ] Feature preprocessing fitted on train only.
- [ ] Trial count updated for every attempt.
- [ ] Feature drift (PSI/KS) reported between train and OOS.
- [ ] A random-sign permutation baseline is run with the same folds/costs.
