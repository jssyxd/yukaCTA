# Playbook: Credal Review

1. Collect pooled OOS returns and cost ledger from all folds for one strategy/asset.
2. Build a `yuka.credal.round-record/1` record with:
   - IS period; OOS period; actual `n_bars_oos`;
   - purge/embargo bars and actual gap;
   - observed OOS returns;
   - net/gross Sharpe with timeframe-correct annualisation;
   - cost sensitivity 0.5x..3x;
   - per-fold subwindows;
   - IS/OOS regime stats;
   - honest `n_trials` including prior waves.
3. Run:
   ```python
   from yuka.credal import review_record
   verdict = review_record(record)
   ```
4. Report `verdict`, `credal_sharpe_lower` (S_worst), `deflated_sharpe_probability`, `adjusted_p_value`, blocking reasons and evidence gaps.
5. Do not edit verdict fields. If a record is incomplete, fix the record builder and rerun.
6. Apply the verdict: reject → kill/redesign; insufficient → extend sample; caution → fix warnings; accept → plan an independent holdout/prospective test.
