# Credal review report

reviewer: src/yuka/credal.py v0.2.1 (schema yuka.credal.round-record/1)

## Comparison

| round | verdict | point Sharpe | S_worst | S_best | DSR | adj. p | N_eff | blockers |
|---|---|---|---|---|---|---|---|---|
| rdagent-btcusdt-iter001 | reject | -1.653419 | -5.872202 | 1.057587 | 1e-06 | 1.0 | 366 | 5 |
| rdagent-btcusdt-iter001 | reject | -2.03325 | -6.271015 | 0.690507 | 0.0 | 1.0 | 368 | 5 |
| rdagent-btcusdt-iter002 | reject | -2.15224 | -4.69864 | -0.642722 | 0.000255 | 1.0 | 373 | 5 |
| rdagent-ethusdt-iter001 | reject | 0.170019 | -4.035908 | 2.873039 | 0.002784 | 1.0 | 367 | 6 |
| rdagent-ethusdt-iter002 | reject | 0.401749 | -1.86698 | 1.900411 | 0.343016 | 1.0 | 371 | 4 |
| rdagent-btcusdt-iter001 | reject | -3.749784 | -7.950931 | -1.049836 | 0.0 | 1.0 | 367 | 5 |
| rdagent-btcusdt-iter002 | reject | -1.37177 | -6.253096 | 2.001462 | 0.0 | 1.0 | 372 | 5 |
| rdagent-ethusdt-iter001 | reject | -0.625066 | -4.876766 | 2.109833 | 0.000134 | 1.0 | 376 | 5 |
| rdagent-ethusdt-iter002 | reject | -1.425058 | -4.104631 | 0.100669 | 0.002716 | 1.0 | 379 | 5 |
| rdagent-btcusdt-iter001 | reject | -2.749274 | -7.010057 | -0.011 | 0.0 | 1.0 | 367 | 5 |

## Round `rdagent-btcusdt-iter001`

**Verdict: REJECT**

| field | value |
|---|---|
| point_sharpe | -1.653419 |
| S_worst (credal lower) | -5.872202 |
| credal upper | 1.057587 |
| effective_hypotheses | 366 |
| deflated_sharpe_probability | 1e-06 |
| adjusted_p_value | 1.0 |
| minimum_detectable_sharpe | 2.56811 |
| cost_break_even_multiple | None |
| stability_fraction_profitable | 0.25 |
| oos_bars | 10482 |

### Checks

| check | verdict | null hypothesis | proves / does not prove |
|---|---|---|---|
| `deflated_sharpe` | fail | H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise) | **proves:** if it passes: the reported Sharpe exceeds the expected maximum of N_eff noise trials by enough that selection bias alone is unlikely to explain it — **does not prove:** it does not prove the edge is causal, will persist, or is free of data snooping beyond the counted trials; N_eff is only as honest as the declared trial counts |
|  | statistic | `{"adjusted_p_value": 1.0, "deflated_sharpe_probability": 1e-06, "effective_hypotheses": 366, "effective_hypotheses_basis": "declared n_trials=366", "expected_ma` |  |
| `credal_sharpe_bounds` | fail | H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0) | **proves:** if it passes: every distribution of true Sharpe consistent with the observed moments, sample size and selection bias still implies a positive worst case (S_worst > 0) — **does not prove:** it does not bound model risk, execution drift, or any bias absent from the record (e.g. unreported trials widen the set further) |
|  | statistic | `{"credal_sharpe_lower": -5.872202, "credal_sharpe_lower_name": "S_worst", "credal_sharpe_upper": 1.057587, "oos_bars": 10482, "point_sharpe": -1.653419, "se_ann` |  |
| `credal_win_rate` | warn | H0: the win rate is <= 0.5 for every Beta prior in the ambiguity set (the edge's sign is an artefact of a few large wins) | **proves:** if it passes: even under the most diffuse prior in the set the win rate is above 50%, so the sign of the edge survives prior imprecision — **does not prove:** it says nothing about the *size* of the edge (that is S_worst) and nothing about why the wins occur; a high win rate can coexist with a Sharpe that collapses to zero after costs |
|  | statistic | `{"credal_level": 0.95, "observations": 10482, "prior_set": [{"posterior_lower": 0.453069, "posterior_upper": 0.472157, "prior_alpha": 0.5, "prior_beta": 0.5, "v` |  |
| `sample_size_adequacy` | fail | H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power | **proves:** if it passes: the OOS window is long enough for the claimed Sharpe to be distinguishable from zero at the stated confidence and power — **does not prove:** it says nothing about whether the Sharpe is genuine (that is the deflation/credal checks) — only that the sample could reveal it |
|  | statistic | `{"minimum_detectable_sharpe": 2.56811, "oos_bars": 10482, "oos_bars_needed_for_80pct_power": null, "t_statistic_sharpe_vs_zero": -1.803737}` |  |
| `purged_embargo_integrity` | pass | H0: the IS and OOS windows overlap within the declared purge + embargo horizon (labels near the boundary leak into the test window) | **proves:** if it passes: the actual timestamps leave at least purge+embargo bars between the end of IS and the start of OOS — no boundary label leakage at the declared horizons — **does not prove:** it does not prove the horizon itself is long enough for the label length (that is the caller's modelling choice), nor that features, not just labels, avoid the boundary |
|  | statistic | `{"bar_count_drift_fraction": 9.5e-05, "declared_oos_bars": 10482, "derived_oos_bars": 10481.0, "embargo_horizon_bars": 24, "is_end": "2024-10-07T05:00:00+00:00"` |  |
| `cost_sensitivity` | fail | H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story) | **proves:** if it passes: the reported net Sharpe survives at least 2x the declared base costs and the gross->net drop is under 50% — **does not prove:** it cannot prove the declared costs are realistic (fee schedule, slippage and impact modelling belong to the producer of the record) |
|  | statistic | `{"break_even_cost_multiple": null, "break_even_display": "does not break even within tested multiples", "cost_multiples_tested": [0.5, 1.0, 1.5, 2.0, 3.0], "gro` |  |
| `stability` | fail | H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge) | **proves:** if it passes: the strategy is profitable in at least 2/3 of its sub-windows, so the result is not one lucky regime — **does not prove:** sub-windows are still drawn from the same sample; a strategy can be stable and still overfit to the whole period |
|  | statistic | `{"fraction_profitable": 0.25, "mode": "declared_subwindows", "n_subwindows": 8, "subwindow_values": [-0.017352, -0.01035, -0.019322, -0.01627, -0.008581, -0.003` |  |
| `look_ahead_red_flags` | warn | H0: the observed turnover/behaviour is inconsistent with the declared signal lag and change rate (the signal layer peeks at the future) | **proves:** if it passes: the declared lag, execution price and turnover are mutually consistent — no free lunch visible in the reported trading pattern — **does not prove:** it cannot prove the absence of look-ahead inside feature construction; it only cross-checks the declared parameters against the observed trading statistics the record reports |
|  | statistic | `{"execution_price": "next_open", "problems": ["signal_lag_bars=0: only defensible with next_open execution; verify fills manually"], "signal_change_rate_per_bar` |  |
| `regime_transfer` | insufficient | H0: the OOS regime statistics come from a different distribution than the IS ones (non-stationarity) | **proves:** nothing — **does not prove:** no regime statistics on both sides of the split |
|  | statistic | `{"is_regimes": null, "oos_regimes": null}` |  |
| `feature_drift` | insufficient | H0: OOS feature distributions are not shifted relative to the train fold | **proves:** nothing — the record has no feature_drift block — **does not prove:** it cannot certify that features are in-distribution on OOS |
|  | statistic | `{"feature_drift_available": false}` |  |
| `data_snooping_reuse` | pass | H0: the same bars were reused for selection across rounds without the reuse being counted in the hypothesis budget (the OOS window has quietly become part of the training set) | **proves:** if it passes: the record declares no cross-round reuse of the same bars and no selection on the OOS window — **does not prove:** it audits only what the record declares; undeclared reuse cannot be detected from a JSON record — pair it with the effective-hypotheses deflation, which at least prices the declared search |
|  | statistic | `{"effective_hypotheses": 366, "n_rounds_on_same_data": 1, "same_bars_reused_across_rounds": true, "selection_used_oos": false}` |  |
| `hyperparameter_load` | pass | H0: the number of hand-selected features and thresholds is too large relative to the OOS sample for the reported fit to be distinguishable from selection noise | **proves:** if it passes: the OOS window carries at least ~100 bars per feature/threshold knob that was selected, so per-knob selection noise is small — **does not prove:** it is a crude load ratio, not a formal degrees-of-freedom correction; correlated features make the real load smaller, hand-tuning on IS makes the effective load larger |
|  | statistic | `{"n_features_selected": 60, "n_thresholds_tuned": 0, "oos_bars": 10482, "oos_bars_per_tuned_parameter": 171.836066}` |  |

### Blocking reasons
- deflated_sharpe: check failed — H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise)
- credal_sharpe_bounds: check failed — H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0)
- sample_size_adequacy: check failed — H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power
- cost_sensitivity: check failed — H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story)
- stability: check failed — H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge)

### Evidence gaps
- regime_transfer: insufficient evidence in record

### Required next actions
- audit the signal layer: declare signal_lag_bars and signal_change_rate_per_bar, execute at next_open, and explain any turnover above 1.0 per bar
- report every trial (expressions, thresholds, rounds) and re-estimate the Sharpe with multiple-testing deflation, or pre-register the strategy before touching new data
- the claimed OOS Sharpe is not positive, so no window length makes it detectable — fix the strategy before asking for more data (the minimum detectable Sharpe for this window is 2.56811)
- re-run cost sensitivity to >= 2x base costs and report the gross/net decomposition; if the edge dies at 1x, kill the strategy
- report per-sub-window (half-year / vol-regime) performance; a strategy profitable in < 2/3 of sub-windows is regime luck
- compare IS vs OOS regime statistics and either re-fit per regime or state explicitly that the edge is regime-conditional

### Provenance
- code_version: 0.2.1
- created_at: 2026-12-24T06:54:58.547540Z
- record_path: reports/wave5/rdagent/w5a-btcusdt/iteration_001.json
- record_sha256: d25022e5f31925cd20af48a063d45cf24bbb29b2f5570c5128c76f1ceebf12a9
- round_id: rdagent-btcusdt-iter001
- schema_version: yuka.credal.round-record/1
- source: rd-agent

## Round `rdagent-btcusdt-iter001`

**Verdict: REJECT**

| field | value |
|---|---|
| point_sharpe | -2.03325 |
| S_worst (credal lower) | -6.271015 |
| credal upper | 0.690507 |
| effective_hypotheses | 368 |
| deflated_sharpe_probability | 0.0 |
| adjusted_p_value | 1.0 |
| minimum_detectable_sharpe | 2.578722 |
| cost_break_even_multiple | None |
| stability_fraction_profitable | 0.25 |
| oos_bars | 10482 |

### Checks

| check | verdict | null hypothesis | proves / does not prove |
|---|---|---|---|
| `deflated_sharpe` | fail | H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise) | **proves:** if it passes: the reported Sharpe exceeds the expected maximum of N_eff noise trials by enough that selection bias alone is unlikely to explain it — **does not prove:** it does not prove the edge is causal, will persist, or is free of data snooping beyond the counted trials; N_eff is only as honest as the declared trial counts |
|  | statistic | `{"adjusted_p_value": 1.0, "deflated_sharpe_probability": 0.0, "effective_hypotheses": 368, "effective_hypotheses_basis": "declared n_trials=368", "expected_max_` |  |
| `credal_sharpe_bounds` | fail | H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0) | **proves:** if it passes: every distribution of true Sharpe consistent with the observed moments, sample size and selection bias still implies a positive worst case (S_worst > 0) — **does not prove:** it does not bound model risk, execution drift, or any bias absent from the record (e.g. unreported trials widen the set further) |
|  | statistic | `{"credal_sharpe_lower": -6.271015, "credal_sharpe_lower_name": "S_worst", "credal_sharpe_upper": 0.690507, "oos_bars": 10482, "point_sharpe": -2.03325, "se_annu` |  |
| `credal_win_rate` | warn | H0: the win rate is <= 0.5 for every Beta prior in the ambiguity set (the edge's sign is an artefact of a few large wins) | **proves:** if it passes: even under the most diffuse prior in the set the win rate is above 50%, so the sign of the edge survives prior imprecision — **does not prove:** it says nothing about the *size* of the edge (that is S_worst) and nothing about why the wins occur; a high win rate can coexist with a Sharpe that collapses to zero after costs |
|  | statistic | `{"credal_level": 0.95, "observations": 10482, "prior_set": [{"posterior_lower": 0.423182, "posterior_upper": 0.442149, "prior_alpha": 0.5, "prior_beta": 0.5, "v` |  |
| `sample_size_adequacy` | fail | H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power | **proves:** if it passes: the OOS window is long enough for the claimed Sharpe to be distinguishable from zero at the stated confidence and power — **does not prove:** it says nothing about whether the Sharpe is genuine (that is the deflation/credal checks) — only that the sample could reveal it |
|  | statistic | `{"minimum_detectable_sharpe": 2.578722, "oos_bars": 10482, "oos_bars_needed_for_80pct_power": null, "t_statistic_sharpe_vs_zero": -2.208972}` |  |
| `purged_embargo_integrity` | pass | H0: the IS and OOS windows overlap within the declared purge + embargo horizon (labels near the boundary leak into the test window) | **proves:** if it passes: the actual timestamps leave at least purge+embargo bars between the end of IS and the start of OOS — no boundary label leakage at the declared horizons — **does not prove:** it does not prove the horizon itself is long enough for the label length (that is the caller's modelling choice), nor that features, not just labels, avoid the boundary |
|  | statistic | `{"bar_count_drift_fraction": 9.5e-05, "declared_oos_bars": 10482, "derived_oos_bars": 10481.0, "embargo_horizon_bars": 24, "is_end": "2024-10-07T05:00:00+00:00"` |  |
| `cost_sensitivity` | fail | H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story) | **proves:** if it passes: the reported net Sharpe survives at least 2x the declared base costs and the gross->net drop is under 50% — **does not prove:** it cannot prove the declared costs are realistic (fee schedule, slippage and impact modelling belong to the producer of the record) |
|  | statistic | `{"break_even_cost_multiple": null, "break_even_display": "does not break even within tested multiples", "cost_multiples_tested": [0.5, 1.0, 1.5, 2.0, 3.0], "gro` |  |
| `stability` | fail | H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge) | **proves:** if it passes: the strategy is profitable in at least 2/3 of its sub-windows, so the result is not one lucky regime — **does not prove:** sub-windows are still drawn from the same sample; a strategy can be stable and still overfit to the whole period |
|  | statistic | `{"fraction_profitable": 0.25, "mode": "declared_subwindows", "n_subwindows": 8, "subwindow_values": [0.003504, -0.018931, -0.012317, -0.013008, -0.012355, -0.01` |  |
| `look_ahead_red_flags` | warn | H0: the observed turnover/behaviour is inconsistent with the declared signal lag and change rate (the signal layer peeks at the future) | **proves:** if it passes: the declared lag, execution price and turnover are mutually consistent — no free lunch visible in the reported trading pattern — **does not prove:** it cannot prove the absence of look-ahead inside feature construction; it only cross-checks the declared parameters against the observed trading statistics the record reports |
|  | statistic | `{"execution_price": "next_open", "problems": ["signal_lag_bars=0: only defensible with next_open execution; verify fills manually"], "signal_change_rate_per_bar` |  |
| `regime_transfer` | insufficient | H0: the OOS regime statistics come from a different distribution than the IS ones (non-stationarity) | **proves:** nothing — **does not prove:** no regime statistics on both sides of the split |
|  | statistic | `{"is_regimes": null, "oos_regimes": null}` |  |
| `feature_drift` | insufficient | H0: OOS feature distributions are not shifted relative to the train fold | **proves:** nothing — the record has no feature_drift block — **does not prove:** it cannot certify that features are in-distribution on OOS |
|  | statistic | `{"feature_drift_available": false}` |  |
| `data_snooping_reuse` | pass | H0: the same bars were reused for selection across rounds without the reuse being counted in the hypothesis budget (the OOS window has quietly become part of the training set) | **proves:** if it passes: the record declares no cross-round reuse of the same bars and no selection on the OOS window — **does not prove:** it audits only what the record declares; undeclared reuse cannot be detected from a JSON record — pair it with the effective-hypotheses deflation, which at least prices the declared search |
|  | statistic | `{"effective_hypotheses": 368, "n_rounds_on_same_data": 1, "same_bars_reused_across_rounds": true, "selection_used_oos": false}` |  |
| `hyperparameter_load` | pass | H0: the number of hand-selected features and thresholds is too large relative to the OOS sample for the reported fit to be distinguishable from selection noise | **proves:** if it passes: the OOS window carries at least ~100 bars per feature/threshold knob that was selected, so per-knob selection noise is small — **does not prove:** it is a crude load ratio, not a formal degrees-of-freedom correction; correlated features make the real load smaller, hand-tuning on IS makes the effective load larger |
|  | statistic | `{"n_features_selected": 60, "n_thresholds_tuned": 0, "oos_bars": 10482, "oos_bars_per_tuned_parameter": 171.836066}` |  |

### Blocking reasons
- deflated_sharpe: check failed — H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise)
- credal_sharpe_bounds: check failed — H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0)
- sample_size_adequacy: check failed — H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power
- cost_sensitivity: check failed — H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story)
- stability: check failed — H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge)

### Evidence gaps
- regime_transfer: insufficient evidence in record

### Required next actions
- audit the signal layer: declare signal_lag_bars and signal_change_rate_per_bar, execute at next_open, and explain any turnover above 1.0 per bar
- report every trial (expressions, thresholds, rounds) and re-estimate the Sharpe with multiple-testing deflation, or pre-register the strategy before touching new data
- the claimed OOS Sharpe is not positive, so no window length makes it detectable — fix the strategy before asking for more data (the minimum detectable Sharpe for this window is 2.578722)
- re-run cost sensitivity to >= 2x base costs and report the gross/net decomposition; if the edge dies at 1x, kill the strategy
- report per-sub-window (half-year / vol-regime) performance; a strategy profitable in < 2/3 of sub-windows is regime luck
- compare IS vs OOS regime statistics and either re-fit per regime or state explicitly that the edge is regime-conditional

### Provenance
- code_version: 0.2.1
- created_at: 2026-12-24T06:59:45.750538Z
- record_path: reports/wave5/rdagent/w5b-btcusdt/iteration_001.json
- record_sha256: 95f29a6733506a3acf508960c8309d12c556e4f6e274f974cb63cf5d40e1a325
- round_id: rdagent-btcusdt-iter001
- schema_version: yuka.credal.round-record/1
- source: rd-agent

## Round `rdagent-btcusdt-iter002`

**Verdict: REJECT**

| field | value |
|---|---|
| point_sharpe | -2.15224 |
| S_worst (credal lower) | -4.69864 |
| credal upper | -0.642722 |
| effective_hypotheses | 373 |
| deflated_sharpe_probability | 0.000255 |
| adjusted_p_value | 1.0 |
| minimum_detectable_sharpe | 2.571076 |
| cost_break_even_multiple | 0.502554 |
| stability_fraction_profitable | 0.125 |
| oos_bars | 10482 |

### Checks

| check | verdict | null hypothesis | proves / does not prove |
|---|---|---|---|
| `deflated_sharpe` | fail | H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise) | **proves:** if it passes: the reported Sharpe exceeds the expected maximum of N_eff noise trials by enough that selection bias alone is unlikely to explain it — **does not prove:** it does not prove the edge is causal, will persist, or is free of data snooping beyond the counted trials; N_eff is only as honest as the declared trial counts |
|  | statistic | `{"adjusted_p_value": 1.0, "deflated_sharpe_probability": 0.000255, "effective_hypotheses": 373, "effective_hypotheses_basis": "declared n_trials=373", "expected` |  |
| `credal_sharpe_bounds` | fail | H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0) | **proves:** if it passes: every distribution of true Sharpe consistent with the observed moments, sample size and selection bias still implies a positive worst case (S_worst > 0) — **does not prove:** it does not bound model risk, execution drift, or any bias absent from the record (e.g. unreported trials widen the set further) |
|  | statistic | `{"credal_sharpe_lower": -4.69864, "credal_sharpe_lower_name": "S_worst", "credal_sharpe_upper": -0.642722, "oos_bars": 10482, "point_sharpe": -2.15224, "se_annu` |  |
| `credal_win_rate` | warn | H0: the win rate is <= 0.5 for every Beta prior in the ambiguity set (the edge's sign is an artefact of a few large wins) | **proves:** if it passes: even under the most diffuse prior in the set the win rate is above 50%, so the sign of the edge survives prior imprecision — **does not prove:** it says nothing about the *size* of the edge (that is S_worst) and nothing about why the wins occur; a high win rate can coexist with a Sharpe that collapses to zero after costs |
|  | statistic | `{"credal_level": 0.95, "observations": 10482, "prior_set": [{"posterior_lower": 0.438597, "posterior_upper": 0.457635, "prior_alpha": 0.5, "prior_beta": 0.5, "v` |  |
| `sample_size_adequacy` | fail | H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power | **proves:** if it passes: the OOS window is long enough for the claimed Sharpe to be distinguishable from zero at the stated confidence and power — **does not prove:** it says nothing about whether the Sharpe is genuine (that is the deflation/credal checks) — only that the sample could reveal it |
|  | statistic | `{"minimum_detectable_sharpe": 2.571076, "oos_bars": 10482, "oos_bars_needed_for_80pct_power": null, "t_statistic_sharpe_vs_zero": -2.345199}` |  |
| `purged_embargo_integrity` | pass | H0: the IS and OOS windows overlap within the declared purge + embargo horizon (labels near the boundary leak into the test window) | **proves:** if it passes: the actual timestamps leave at least purge+embargo bars between the end of IS and the start of OOS — no boundary label leakage at the declared horizons — **does not prove:** it does not prove the horizon itself is long enough for the label length (that is the caller's modelling choice), nor that features, not just labels, avoid the boundary |
|  | statistic | `{"bar_count_drift_fraction": 9.5e-05, "declared_oos_bars": 10482, "derived_oos_bars": 10481.0, "embargo_horizon_bars": 24, "is_end": "2024-10-07T05:00:00+00:00"` |  |
| `cost_sensitivity` | fail | H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story) | **proves:** if it passes: the reported net Sharpe survives at least 2x the declared base costs and the gross->net drop is under 50% — **does not prove:** it cannot prove the declared costs are realistic (fee schedule, slippage and impact modelling belong to the producer of the record) |
|  | statistic | `{"break_even_cost_multiple": 0.502554, "break_even_display": 0.502554, "cost_multiples_tested": [0.5, 1.0, 1.5, 2.0, 3.0], "gross_to_net_sharpe_drop_fraction": ` |  |
| `stability` | fail | H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge) | **proves:** if it passes: the strategy is profitable in at least 2/3 of its sub-windows, so the result is not one lucky regime — **does not prove:** sub-windows are still drawn from the same sample; a strategy can be stable and still overfit to the whole period |
|  | statistic | `{"fraction_profitable": 0.125, "mode": "declared_subwindows", "n_subwindows": 8, "subwindow_values": [0.00577, -0.016408, -0.013803, -0.008615, -0.013492, -0.02` |  |
| `look_ahead_red_flags` | warn | H0: the observed turnover/behaviour is inconsistent with the declared signal lag and change rate (the signal layer peeks at the future) | **proves:** if it passes: the declared lag, execution price and turnover are mutually consistent — no free lunch visible in the reported trading pattern — **does not prove:** it cannot prove the absence of look-ahead inside feature construction; it only cross-checks the declared parameters against the observed trading statistics the record reports |
|  | statistic | `{"execution_price": "next_open", "problems": ["signal_lag_bars=0: only defensible with next_open execution; verify fills manually"], "signal_change_rate_per_bar` |  |
| `regime_transfer` | insufficient | H0: the OOS regime statistics come from a different distribution than the IS ones (non-stationarity) | **proves:** nothing — **does not prove:** no regime statistics on both sides of the split |
|  | statistic | `{"is_regimes": null, "oos_regimes": null}` |  |
| `feature_drift` | insufficient | H0: OOS feature distributions are not shifted relative to the train fold | **proves:** nothing — the record has no feature_drift block — **does not prove:** it cannot certify that features are in-distribution on OOS |
|  | statistic | `{"feature_drift_available": false}` |  |
| `data_snooping_reuse` | warn | H0: the same bars were reused for selection across rounds without the reuse being counted in the hypothesis budget (the OOS window has quietly become part of the training set) | **proves:** if it passes: the record declares no cross-round reuse of the same bars and no selection on the OOS window — **does not prove:** it audits only what the record declares; undeclared reuse cannot be detected from a JSON record — pair it with the effective-hypotheses deflation, which at least prices the declared search |
|  | statistic | `{"effective_hypotheses": 373, "n_rounds_on_same_data": 2, "same_bars_reused_across_rounds": true, "selection_used_oos": false}` |  |
| `hyperparameter_load` | pass | H0: the number of hand-selected features and thresholds is too large relative to the OOS sample for the reported fit to be distinguishable from selection noise | **proves:** if it passes: the OOS window carries at least ~100 bars per feature/threshold knob that was selected, so per-knob selection noise is small — **does not prove:** it is a crude load ratio, not a formal degrees-of-freedom correction; correlated features make the real load smaller, hand-tuning on IS makes the effective load larger |
|  | statistic | `{"n_features_selected": 60, "n_thresholds_tuned": 0, "oos_bars": 10482, "oos_bars_per_tuned_parameter": 171.836066}` |  |

### Blocking reasons
- deflated_sharpe: check failed — H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise)
- credal_sharpe_bounds: check failed — H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0)
- sample_size_adequacy: check failed — H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power
- cost_sensitivity: check failed — H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story)
- stability: check failed — H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge)

### Evidence gaps
- regime_transfer: insufficient evidence in record

### Required next actions
- audit the signal layer: declare signal_lag_bars and signal_change_rate_per_bar, execute at next_open, and explain any turnover above 1.0 per bar
- report every trial (expressions, thresholds, rounds) and re-estimate the Sharpe with multiple-testing deflation, or pre-register the strategy before touching new data
- the claimed OOS Sharpe is not positive, so no window length makes it detectable — fix the strategy before asking for more data (the minimum detectable Sharpe for this window is 2.571076)
- re-run cost sensitivity to >= 2x base costs and report the gross/net decomposition; if the edge dies at 1x, kill the strategy
- report per-sub-window (half-year / vol-regime) performance; a strategy profitable in < 2/3 of sub-windows is regime luck
- compare IS vs OOS regime statistics and either re-fit per regime or state explicitly that the edge is regime-conditional
- stop reusing the same bars for selection across rounds without counting each round in the hypothesis budget; hold out a truly untouched final window

### Provenance
- code_version: 0.2.1
- created_at: 2026-12-24T07:02:32.414835Z
- record_path: reports/wave5/rdagent/w5b-btcusdt/iteration_002.json
- record_sha256: ef10138e4d21baf2c8c81618ece55f9477cc602d25078bc175cb54b7eeb8be55
- round_id: rdagent-btcusdt-iter002
- schema_version: yuka.credal.round-record/1
- source: rd-agent

## Round `rdagent-ethusdt-iter001`

**Verdict: REJECT**

| field | value |
|---|---|
| point_sharpe | 0.170019 |
| S_worst (credal lower) | -4.035908 |
| credal upper | 2.873039 |
| effective_hypotheses | 367 |
| deflated_sharpe_probability | 0.002784 |
| adjusted_p_value | 1.0 |
| minimum_detectable_sharpe | 2.559815 |
| cost_break_even_multiple | None |
| stability_fraction_profitable | 0.375 |
| oos_bars | 10482 |

### Checks

| check | verdict | null hypothesis | proves / does not prove |
|---|---|---|---|
| `deflated_sharpe` | fail | H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise) | **proves:** if it passes: the reported Sharpe exceeds the expected maximum of N_eff noise trials by enough that selection bias alone is unlikely to explain it — **does not prove:** it does not prove the edge is causal, will persist, or is free of data snooping beyond the counted trials; N_eff is only as honest as the declared trial counts |
|  | statistic | `{"adjusted_p_value": 1.0, "deflated_sharpe_probability": 0.002784, "effective_hypotheses": 367, "effective_hypotheses_basis": "declared n_trials=367", "expected` |  |
| `credal_sharpe_bounds` | fail | H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0) | **proves:** if it passes: every distribution of true Sharpe consistent with the observed moments, sample size and selection bias still implies a positive worst case (S_worst > 0) — **does not prove:** it does not bound model risk, execution drift, or any bias absent from the record (e.g. unreported trials widen the set further) |
|  | statistic | `{"credal_sharpe_lower": -4.035908, "credal_sharpe_lower_name": "S_worst", "credal_sharpe_upper": 2.873039, "oos_bars": 10482, "point_sharpe": 0.170019, "se_annu` |  |
| `credal_win_rate` | warn | H0: the win rate is <= 0.5 for every Beta prior in the ambiguity set (the edge's sign is an artefact of a few large wins) | **proves:** if it passes: even under the most diffuse prior in the set the win rate is above 50%, so the sign of the edge survives prior imprecision — **does not prove:** it says nothing about the *size* of the edge (that is S_worst) and nothing about why the wins occur; a high win rate can coexist with a Sharpe that collapses to zero after costs |
|  | statistic | `{"credal_level": 0.95, "observations": 10482, "prior_set": [{"posterior_lower": 0.476222, "posterior_upper": 0.495356, "prior_alpha": 0.5, "prior_beta": 0.5, "v` |  |
| `sample_size_adequacy` | fail | H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power | **proves:** if it passes: the OOS window is long enough for the claimed Sharpe to be distinguishable from zero at the stated confidence and power — **does not prove:** it says nothing about whether the Sharpe is genuine (that is the deflation/credal checks) — only that the sample could reveal it |
|  | statistic | `{"minimum_detectable_sharpe": 2.559815, "oos_bars": 10482, "oos_bars_needed_for_80pct_power": 2380199, "t_statistic_sharpe_vs_zero": 0.186077}` |  |
| `purged_embargo_integrity` | pass | H0: the IS and OOS windows overlap within the declared purge + embargo horizon (labels near the boundary leak into the test window) | **proves:** if it passes: the actual timestamps leave at least purge+embargo bars between the end of IS and the start of OOS — no boundary label leakage at the declared horizons — **does not prove:** it does not prove the horizon itself is long enough for the label length (that is the caller's modelling choice), nor that features, not just labels, avoid the boundary |
|  | statistic | `{"bar_count_drift_fraction": 9.5e-05, "declared_oos_bars": 10482, "derived_oos_bars": 10481.0, "embargo_horizon_bars": 24, "is_end": "2024-10-07T05:00:00+00:00"` |  |
| `cost_sensitivity` | fail | H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story) | **proves:** if it passes: the reported net Sharpe survives at least 2x the declared base costs and the gross->net drop is under 50% — **does not prove:** it cannot prove the declared costs are realistic (fee schedule, slippage and impact modelling belong to the producer of the record) |
|  | statistic | `{"break_even_cost_multiple": null, "break_even_display": "does not break even within tested multiples", "cost_multiples_tested": [0.5, 1.0, 1.5, 2.0, 3.0], "gro` |  |
| `stability` | fail | H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge) | **proves:** if it passes: the strategy is profitable in at least 2/3 of its sub-windows, so the result is not one lucky regime — **does not prove:** sub-windows are still drawn from the same sample; a strategy can be stable and still overfit to the whole period |
|  | statistic | `{"fraction_profitable": 0.375, "mode": "declared_subwindows", "n_subwindows": 8, "subwindow_values": [0.006309, -0.001539, -0.002936, -0.004492, -0.001613, -0.0` |  |
| `look_ahead_red_flags` | warn | H0: the observed turnover/behaviour is inconsistent with the declared signal lag and change rate (the signal layer peeks at the future) | **proves:** if it passes: the declared lag, execution price and turnover are mutually consistent — no free lunch visible in the reported trading pattern — **does not prove:** it cannot prove the absence of look-ahead inside feature construction; it only cross-checks the declared parameters against the observed trading statistics the record reports |
|  | statistic | `{"execution_price": "next_open", "problems": ["signal_lag_bars=0: only defensible with next_open execution; verify fills manually"], "signal_change_rate_per_bar` |  |
| `regime_transfer` | insufficient | H0: the OOS regime statistics come from a different distribution than the IS ones (non-stationarity) | **proves:** nothing — **does not prove:** no regime statistics on both sides of the split |
|  | statistic | `{"is_regimes": null, "oos_regimes": null}` |  |
| `feature_drift` | insufficient | H0: OOS feature distributions are not shifted relative to the train fold | **proves:** nothing — the record has no feature_drift block — **does not prove:** it cannot certify that features are in-distribution on OOS |
|  | statistic | `{"feature_drift_available": false}` |  |
| `data_snooping_reuse` | pass | H0: the same bars were reused for selection across rounds without the reuse being counted in the hypothesis budget (the OOS window has quietly become part of the training set) | **proves:** if it passes: the record declares no cross-round reuse of the same bars and no selection on the OOS window — **does not prove:** it audits only what the record declares; undeclared reuse cannot be detected from a JSON record — pair it with the effective-hypotheses deflation, which at least prices the declared search |
|  | statistic | `{"effective_hypotheses": 367, "n_rounds_on_same_data": 1, "same_bars_reused_across_rounds": true, "selection_used_oos": false}` |  |
| `hyperparameter_load` | pass | H0: the number of hand-selected features and thresholds is too large relative to the OOS sample for the reported fit to be distinguishable from selection noise | **proves:** if it passes: the OOS window carries at least ~100 bars per feature/threshold knob that was selected, so per-knob selection noise is small — **does not prove:** it is a crude load ratio, not a formal degrees-of-freedom correction; correlated features make the real load smaller, hand-tuning on IS makes the effective load larger |
|  | statistic | `{"n_features_selected": 60, "n_thresholds_tuned": 0, "oos_bars": 10482, "oos_bars_per_tuned_parameter": 171.836066}` |  |

### Blocking reasons
- deflated_sharpe: check failed — H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise)
- credal_sharpe_bounds: check failed — H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0)
- sample_size_adequacy: check failed — H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power
- cost_sensitivity: check failed — H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story)
- stability: check failed — H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge)
- selection_bias: the reported Sharpe is consistent with the best of N_eff=367 noise trials (adjusted_p=1.0 > 0.1); the selection is biased upward and the claim does not survive multiple-testing adjustment

### Evidence gaps
- regime_transfer: insufficient evidence in record

### Required next actions
- audit the signal layer: declare signal_lag_bars and signal_change_rate_per_bar, execute at next_open, and explain any turnover above 1.0 per bar
- report every trial (expressions, thresholds, rounds) and re-estimate the Sharpe with multiple-testing deflation, or pre-register the strategy before touching new data
- extend the OOS window to >= 2380199 bars (or lower the claimed Sharpe) so the claim is detectable at 5% significance / 80% power
- re-run cost sensitivity to >= 2x base costs and report the gross/net decomposition; if the edge dies at 1x, kill the strategy
- report per-sub-window (half-year / vol-regime) performance; a strategy profitable in < 2/3 of sub-windows is regime luck
- compare IS vs OOS regime statistics and either re-fit per regime or state explicitly that the edge is regime-conditional

### Provenance
- code_version: 0.2.1
- created_at: 2026-12-24T07:05:46.374831Z
- record_path: reports/wave5/rdagent/w5b-ethusdt/iteration_001.json
- record_sha256: e1a4a11091f5a489d9a0008bd70ace74b9efcba7e499da9bba39ef9e04de5338
- round_id: rdagent-ethusdt-iter001
- schema_version: yuka.credal.round-record/1
- source: rd-agent

## Round `rdagent-ethusdt-iter002`

**Verdict: REJECT**

| field | value |
|---|---|
| point_sharpe | 0.401749 |
| S_worst (credal lower) | -1.86698 |
| credal upper | 1.900411 |
| effective_hypotheses | 371 |
| deflated_sharpe_probability | 0.343016 |
| adjusted_p_value | 1.0 |
| minimum_detectable_sharpe | 2.552585 |
| cost_break_even_multiple | 1.207749 |
| stability_fraction_profitable | 0.75 |
| oos_bars | 10482 |

### Checks

| check | verdict | null hypothesis | proves / does not prove |
|---|---|---|---|
| `deflated_sharpe` | fail | H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise) | **proves:** if it passes: the reported Sharpe exceeds the expected maximum of N_eff noise trials by enough that selection bias alone is unlikely to explain it — **does not prove:** it does not prove the edge is causal, will persist, or is free of data snooping beyond the counted trials; N_eff is only as honest as the declared trial counts |
|  | statistic | `{"adjusted_p_value": 1.0, "deflated_sharpe_probability": 0.343016, "effective_hypotheses": 371, "effective_hypotheses_basis": "declared n_trials=371", "expected` |  |
| `credal_sharpe_bounds` | fail | H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0) | **proves:** if it passes: every distribution of true Sharpe consistent with the observed moments, sample size and selection bias still implies a positive worst case (S_worst > 0) — **does not prove:** it does not bound model risk, execution drift, or any bias absent from the record (e.g. unreported trials widen the set further) |
|  | statistic | `{"credal_sharpe_lower": -1.86698, "credal_sharpe_lower_name": "S_worst", "credal_sharpe_upper": 1.900411, "oos_bars": 10482, "point_sharpe": 0.401749, "se_annua` |  |
| `credal_win_rate` | warn | H0: the win rate is <= 0.5 for every Beta prior in the ambiguity set (the edge's sign is an artefact of a few large wins) | **proves:** if it passes: even under the most diffuse prior in the set the win rate is above 50%, so the sign of the edge survives prior imprecision — **does not prove:** it says nothing about the *size* of the edge (that is S_worst) and nothing about why the wins occur; a high win rate can coexist with a Sharpe that collapses to zero after costs |
|  | statistic | `{"credal_level": 0.95, "observations": 10482, "prior_set": [{"posterior_lower": 0.456974, "posterior_upper": 0.476073, "prior_alpha": 0.5, "prior_beta": 0.5, "v` |  |
| `sample_size_adequacy` | fail | H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power | **proves:** if it passes: the OOS window is long enough for the claimed Sharpe to be distinguishable from zero at the stated confidence and power — **does not prove:** it says nothing about whether the Sharpe is genuine (that is the deflation/credal checks) — only that the sample could reveal it |
|  | statistic | `{"minimum_detectable_sharpe": 2.552585, "oos_bars": 10482, "oos_bars_needed_for_80pct_power": 426285, "t_statistic_sharpe_vs_zero": 0.440939}` |  |
| `purged_embargo_integrity` | pass | H0: the IS and OOS windows overlap within the declared purge + embargo horizon (labels near the boundary leak into the test window) | **proves:** if it passes: the actual timestamps leave at least purge+embargo bars between the end of IS and the start of OOS — no boundary label leakage at the declared horizons — **does not prove:** it does not prove the horizon itself is long enough for the label length (that is the caller's modelling choice), nor that features, not just labels, avoid the boundary |
|  | statistic | `{"bar_count_drift_fraction": 9.5e-05, "declared_oos_bars": 10482, "derived_oos_bars": 10481.0, "embargo_horizon_bars": 24, "is_end": "2024-10-07T05:00:00+00:00"` |  |
| `cost_sensitivity` | warn | H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story) | **proves:** if it passes: the reported net Sharpe survives at least 2x the declared base costs and the gross->net drop is under 50% — **does not prove:** it cannot prove the declared costs are realistic (fee schedule, slippage and impact modelling belong to the producer of the record) |
|  | statistic | `{"break_even_cost_multiple": 1.207749, "break_even_display": 1.207749, "cost_multiples_tested": [0.5, 1.0, 1.5, 2.0, 3.0], "gross_to_net_sharpe_drop_fraction": ` |  |
| `stability` | pass | H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge) | **proves:** if it passes: the strategy is profitable in at least 2/3 of its sub-windows, so the result is not one lucky regime — **does not prove:** sub-windows are still drawn from the same sample; a strategy can be stable and still overfit to the whole period |
|  | statistic | `{"fraction_profitable": 0.75, "mode": "declared_subwindows", "n_subwindows": 8, "subwindow_values": [0.016786, -0.012715, 0.000531, 0.01849, 0.000613, -0.008941` |  |
| `look_ahead_red_flags` | warn | H0: the observed turnover/behaviour is inconsistent with the declared signal lag and change rate (the signal layer peeks at the future) | **proves:** if it passes: the declared lag, execution price and turnover are mutually consistent — no free lunch visible in the reported trading pattern — **does not prove:** it cannot prove the absence of look-ahead inside feature construction; it only cross-checks the declared parameters against the observed trading statistics the record reports |
|  | statistic | `{"execution_price": "next_open", "problems": ["signal_lag_bars=0: only defensible with next_open execution; verify fills manually"], "signal_change_rate_per_bar` |  |
| `regime_transfer` | insufficient | H0: the OOS regime statistics come from a different distribution than the IS ones (non-stationarity) | **proves:** nothing — **does not prove:** no regime statistics on both sides of the split |
|  | statistic | `{"is_regimes": null, "oos_regimes": null}` |  |
| `feature_drift` | insufficient | H0: OOS feature distributions are not shifted relative to the train fold | **proves:** nothing — the record has no feature_drift block — **does not prove:** it cannot certify that features are in-distribution on OOS |
|  | statistic | `{"feature_drift_available": false}` |  |
| `data_snooping_reuse` | warn | H0: the same bars were reused for selection across rounds without the reuse being counted in the hypothesis budget (the OOS window has quietly become part of the training set) | **proves:** if it passes: the record declares no cross-round reuse of the same bars and no selection on the OOS window — **does not prove:** it audits only what the record declares; undeclared reuse cannot be detected from a JSON record — pair it with the effective-hypotheses deflation, which at least prices the declared search |
|  | statistic | `{"effective_hypotheses": 371, "n_rounds_on_same_data": 2, "same_bars_reused_across_rounds": true, "selection_used_oos": false}` |  |
| `hyperparameter_load` | pass | H0: the number of hand-selected features and thresholds is too large relative to the OOS sample for the reported fit to be distinguishable from selection noise | **proves:** if it passes: the OOS window carries at least ~100 bars per feature/threshold knob that was selected, so per-knob selection noise is small — **does not prove:** it is a crude load ratio, not a formal degrees-of-freedom correction; correlated features make the real load smaller, hand-tuning on IS makes the effective load larger |
|  | statistic | `{"n_features_selected": 60, "n_thresholds_tuned": 0, "oos_bars": 10482, "oos_bars_per_tuned_parameter": 171.836066}` |  |

### Blocking reasons
- deflated_sharpe: check failed — H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise)
- credal_sharpe_bounds: check failed — H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0)
- sample_size_adequacy: check failed — H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power
- selection_bias: the reported Sharpe is consistent with the best of N_eff=371 noise trials (adjusted_p=1.0 > 0.1); the selection is biased upward and the claim does not survive multiple-testing adjustment

### Evidence gaps
- regime_transfer: insufficient evidence in record

### Required next actions
- audit the signal layer: declare signal_lag_bars and signal_change_rate_per_bar, execute at next_open, and explain any turnover above 1.0 per bar
- report every trial (expressions, thresholds, rounds) and re-estimate the Sharpe with multiple-testing deflation, or pre-register the strategy before touching new data
- extend the OOS window to >= 426285 bars (or lower the claimed Sharpe) so the claim is detectable at 5% significance / 80% power
- re-run cost sensitivity to >= 2x base costs and report the gross/net decomposition; if the edge dies at 1x, kill the strategy
- compare IS vs OOS regime statistics and either re-fit per regime or state explicitly that the edge is regime-conditional
- stop reusing the same bars for selection across rounds without counting each round in the hypothesis budget; hold out a truly untouched final window

### Provenance
- code_version: 0.2.1
- created_at: 2026-12-24T07:08:44.136685Z
- record_path: reports/wave5/rdagent/w5b-ethusdt/iteration_002.json
- record_sha256: 7285f4189766224b2cc3984fed44686eeba65e98121165dc79442caf8d1c8592
- round_id: rdagent-ethusdt-iter002
- schema_version: yuka.credal.round-record/1
- source: rd-agent

## Round `rdagent-btcusdt-iter001`

**Verdict: REJECT**

| field | value |
|---|---|
| point_sharpe | -3.749784 |
| S_worst (credal lower) | -7.950931 |
| credal upper | -1.049836 |
| effective_hypotheses | 367 |
| deflated_sharpe_probability | 0.0 |
| adjusted_p_value | 1.0 |
| minimum_detectable_sharpe | 2.556906 |
| cost_break_even_multiple | None |
| stability_fraction_profitable | 0.125 |
| oos_bars | 10482 |

### Checks

| check | verdict | null hypothesis | proves / does not prove |
|---|---|---|---|
| `deflated_sharpe` | fail | H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise) | **proves:** if it passes: the reported Sharpe exceeds the expected maximum of N_eff noise trials by enough that selection bias alone is unlikely to explain it — **does not prove:** it does not prove the edge is causal, will persist, or is free of data snooping beyond the counted trials; N_eff is only as honest as the declared trial counts |
|  | statistic | `{"adjusted_p_value": 1.0, "deflated_sharpe_probability": 0.0, "effective_hypotheses": 367, "effective_hypotheses_basis": "declared n_trials=367", "expected_max_` |  |
| `credal_sharpe_bounds` | fail | H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0) | **proves:** if it passes: every distribution of true Sharpe consistent with the observed moments, sample size and selection bias still implies a positive worst case (S_worst > 0) — **does not prove:** it does not bound model risk, execution drift, or any bias absent from the record (e.g. unreported trials widen the set further) |
|  | statistic | `{"credal_sharpe_lower": -7.950931, "credal_sharpe_lower_name": "S_worst", "credal_sharpe_upper": -1.049836, "oos_bars": 10482, "point_sharpe": -3.749784, "se_an` |  |
| `credal_win_rate` | warn | H0: the win rate is <= 0.5 for every Beta prior in the ambiguity set (the edge's sign is an artefact of a few large wins) | **proves:** if it passes: even under the most diffuse prior in the set the win rate is above 50%, so the sign of the edge survives prior imprecision — **does not prove:** it says nothing about the *size* of the edge (that is S_worst) and nothing about why the wins occur; a high win rate can coexist with a Sharpe that collapses to zero after costs |
|  | statistic | `{"credal_level": 0.95, "observations": 10482, "prior_set": [{"posterior_lower": 0.39428, "posterior_upper": 0.413062, "prior_alpha": 0.5, "prior_beta": 0.5, "va` |  |
| `sample_size_adequacy` | fail | H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power | **proves:** if it passes: the OOS window is long enough for the claimed Sharpe to be distinguishable from zero at the stated confidence and power — **does not prove:** it says nothing about whether the Sharpe is genuine (that is the deflation/credal checks) — only that the sample could reveal it |
|  | statistic | `{"minimum_detectable_sharpe": 2.556906, "oos_bars": 10482, "oos_bars_needed_for_80pct_power": null, "t_statistic_sharpe_vs_zero": -4.108614}` |  |
| `purged_embargo_integrity` | pass | H0: the IS and OOS windows overlap within the declared purge + embargo horizon (labels near the boundary leak into the test window) | **proves:** if it passes: the actual timestamps leave at least purge+embargo bars between the end of IS and the start of OOS — no boundary label leakage at the declared horizons — **does not prove:** it does not prove the horizon itself is long enough for the label length (that is the caller's modelling choice), nor that features, not just labels, avoid the boundary |
|  | statistic | `{"bar_count_drift_fraction": 9.5e-05, "declared_oos_bars": 10482, "derived_oos_bars": 10481.0, "embargo_horizon_bars": 24, "is_end": "2024-10-07T05:00:00+00:00"` |  |
| `cost_sensitivity` | fail | H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story) | **proves:** if it passes: the reported net Sharpe survives at least 2x the declared base costs and the gross->net drop is under 50% — **does not prove:** it cannot prove the declared costs are realistic (fee schedule, slippage and impact modelling belong to the producer of the record) |
|  | statistic | `{"break_even_cost_multiple": null, "break_even_display": "does not break even within tested multiples", "cost_multiples_tested": [0.5, 1.0, 1.5, 2.0, 3.0], "gro` |  |
| `stability` | fail | H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge) | **proves:** if it passes: the strategy is profitable in at least 2/3 of its sub-windows, so the result is not one lucky regime — **does not prove:** sub-windows are still drawn from the same sample; a strategy can be stable and still overfit to the whole period |
|  | statistic | `{"fraction_profitable": 0.125, "mode": "declared_subwindows", "n_subwindows": 8, "subwindow_values": [0.002091, -0.029776, -0.030257, -0.025707, -0.015276, -0.0` |  |
| `look_ahead_red_flags` | warn | H0: the observed turnover/behaviour is inconsistent with the declared signal lag and change rate (the signal layer peeks at the future) | **proves:** if it passes: the declared lag, execution price and turnover are mutually consistent — no free lunch visible in the reported trading pattern — **does not prove:** it cannot prove the absence of look-ahead inside feature construction; it only cross-checks the declared parameters against the observed trading statistics the record reports |
|  | statistic | `{"execution_price": "next_open", "problems": ["signal_lag_bars=0: only defensible with next_open execution; verify fills manually"], "signal_change_rate_per_bar` |  |
| `regime_transfer` | insufficient | H0: the OOS regime statistics come from a different distribution than the IS ones (non-stationarity) | **proves:** nothing — **does not prove:** no regime statistics on both sides of the split |
|  | statistic | `{"is_regimes": null, "oos_regimes": null}` |  |
| `feature_drift` | insufficient | H0: OOS feature distributions are not shifted relative to the train fold | **proves:** nothing — the record has no feature_drift block — **does not prove:** it cannot certify that features are in-distribution on OOS |
|  | statistic | `{"feature_drift_available": false}` |  |
| `data_snooping_reuse` | pass | H0: the same bars were reused for selection across rounds without the reuse being counted in the hypothesis budget (the OOS window has quietly become part of the training set) | **proves:** if it passes: the record declares no cross-round reuse of the same bars and no selection on the OOS window — **does not prove:** it audits only what the record declares; undeclared reuse cannot be detected from a JSON record — pair it with the effective-hypotheses deflation, which at least prices the declared search |
|  | statistic | `{"effective_hypotheses": 367, "n_rounds_on_same_data": 1, "same_bars_reused_across_rounds": true, "selection_used_oos": false}` |  |
| `hyperparameter_load` | pass | H0: the number of hand-selected features and thresholds is too large relative to the OOS sample for the reported fit to be distinguishable from selection noise | **proves:** if it passes: the OOS window carries at least ~100 bars per feature/threshold knob that was selected, so per-knob selection noise is small — **does not prove:** it is a crude load ratio, not a formal degrees-of-freedom correction; correlated features make the real load smaller, hand-tuning on IS makes the effective load larger |
|  | statistic | `{"n_features_selected": 60, "n_thresholds_tuned": 0, "oos_bars": 10482, "oos_bars_per_tuned_parameter": 171.836066}` |  |

### Blocking reasons
- deflated_sharpe: check failed — H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise)
- credal_sharpe_bounds: check failed — H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0)
- sample_size_adequacy: check failed — H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power
- cost_sensitivity: check failed — H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story)
- stability: check failed — H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge)

### Evidence gaps
- regime_transfer: insufficient evidence in record

### Required next actions
- audit the signal layer: declare signal_lag_bars and signal_change_rate_per_bar, execute at next_open, and explain any turnover above 1.0 per bar
- report every trial (expressions, thresholds, rounds) and re-estimate the Sharpe with multiple-testing deflation, or pre-register the strategy before touching new data
- the claimed OOS Sharpe is not positive, so no window length makes it detectable — fix the strategy before asking for more data (the minimum detectable Sharpe for this window is 2.556906)
- re-run cost sensitivity to >= 2x base costs and report the gross/net decomposition; if the edge dies at 1x, kill the strategy
- report per-sub-window (half-year / vol-regime) performance; a strategy profitable in < 2/3 of sub-windows is regime luck
- compare IS vs OOS regime statistics and either re-fit per regime or state explicitly that the edge is regime-conditional

### Provenance
- code_version: 0.2.1
- created_at: 2026-12-24T07:13:28.298701Z
- record_path: reports/wave5/rdagent/w5c-btcusdt/iteration_001.json
- record_sha256: 58976253855566b9f64835214231d9ca952be7737d988f517508957b636759d6
- round_id: rdagent-btcusdt-iter001
- schema_version: yuka.credal.round-record/1
- source: rd-agent

## Round `rdagent-btcusdt-iter002`

**Verdict: REJECT**

| field | value |
|---|---|
| point_sharpe | -1.37177 |
| S_worst (credal lower) | -6.253096 |
| credal upper | 2.001462 |
| effective_hypotheses | 372 |
| deflated_sharpe_probability | 0.0 |
| adjusted_p_value | 1.0 |
| minimum_detectable_sharpe | 2.56865 |
| cost_break_even_multiple | 1.057288 |
| stability_fraction_profitable | 0.25 |
| oos_bars | 10482 |

### Checks

| check | verdict | null hypothesis | proves / does not prove |
|---|---|---|---|
| `deflated_sharpe` | fail | H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise) | **proves:** if it passes: the reported Sharpe exceeds the expected maximum of N_eff noise trials by enough that selection bias alone is unlikely to explain it — **does not prove:** it does not prove the edge is causal, will persist, or is free of data snooping beyond the counted trials; N_eff is only as honest as the declared trial counts |
|  | statistic | `{"adjusted_p_value": 1.0, "deflated_sharpe_probability": 0.0, "effective_hypotheses": 372, "effective_hypotheses_basis": "declared n_trials=372", "expected_max_` |  |
| `credal_sharpe_bounds` | fail | H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0) | **proves:** if it passes: every distribution of true Sharpe consistent with the observed moments, sample size and selection bias still implies a positive worst case (S_worst > 0) — **does not prove:** it does not bound model risk, execution drift, or any bias absent from the record (e.g. unreported trials widen the set further) |
|  | statistic | `{"credal_sharpe_lower": -6.253096, "credal_sharpe_lower_name": "S_worst", "credal_sharpe_upper": 2.001462, "oos_bars": 10482, "point_sharpe": -1.37177, "se_annu` |  |
| `credal_win_rate` | warn | H0: the win rate is <= 0.5 for every Beta prior in the ambiguity set (the edge's sign is an artefact of a few large wins) | **proves:** if it passes: even under the most diffuse prior in the set the win rate is above 50%, so the sign of the edge survives prior imprecision — **does not prove:** it says nothing about the *size* of the edge (that is S_worst) and nothing about why the wins occur; a high win rate can coexist with a Sharpe that collapses to zero after costs |
|  | statistic | `{"credal_level": 0.95, "observations": 10482, "prior_set": [{"posterior_lower": 0.440596, "posterior_upper": 0.459642, "prior_alpha": 0.5, "prior_beta": 0.5, "v` |  |
| `sample_size_adequacy` | fail | H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power | **proves:** if it passes: the OOS window is long enough for the claimed Sharpe to be distinguishable from zero at the stated confidence and power — **does not prove:** it says nothing about whether the Sharpe is genuine (that is the deflation/credal checks) — only that the sample could reveal it |
|  | statistic | `{"minimum_detectable_sharpe": 2.56865, "oos_bars": 10482, "oos_bars_needed_for_80pct_power": null, "t_statistic_sharpe_vs_zero": -1.496167}` |  |
| `purged_embargo_integrity` | pass | H0: the IS and OOS windows overlap within the declared purge + embargo horizon (labels near the boundary leak into the test window) | **proves:** if it passes: the actual timestamps leave at least purge+embargo bars between the end of IS and the start of OOS — no boundary label leakage at the declared horizons — **does not prove:** it does not prove the horizon itself is long enough for the label length (that is the caller's modelling choice), nor that features, not just labels, avoid the boundary |
|  | statistic | `{"bar_count_drift_fraction": 9.5e-05, "declared_oos_bars": 10482, "derived_oos_bars": 10481.0, "embargo_horizon_bars": 24, "is_end": "2024-10-07T05:00:00+00:00"` |  |
| `cost_sensitivity` | fail | H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story) | **proves:** if it passes: the reported net Sharpe survives at least 2x the declared base costs and the gross->net drop is under 50% — **does not prove:** it cannot prove the declared costs are realistic (fee schedule, slippage and impact modelling belong to the producer of the record) |
|  | statistic | `{"break_even_cost_multiple": 1.057288, "break_even_display": 1.057288, "cost_multiples_tested": [0.5, 1.0, 1.5, 2.0, 3.0], "gross_to_net_sharpe_drop_fraction": ` |  |
| `stability` | fail | H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge) | **proves:** if it passes: the strategy is profitable in at least 2/3 of its sub-windows, so the result is not one lucky regime — **does not prove:** sub-windows are still drawn from the same sample; a strategy can be stable and still overfit to the whole period |
|  | statistic | `{"fraction_profitable": 0.25, "mode": "declared_subwindows", "n_subwindows": 8, "subwindow_values": [0.020188, -0.003871, -0.017514, -0.018388, -0.028416, -0.02` |  |
| `look_ahead_red_flags` | warn | H0: the observed turnover/behaviour is inconsistent with the declared signal lag and change rate (the signal layer peeks at the future) | **proves:** if it passes: the declared lag, execution price and turnover are mutually consistent — no free lunch visible in the reported trading pattern — **does not prove:** it cannot prove the absence of look-ahead inside feature construction; it only cross-checks the declared parameters against the observed trading statistics the record reports |
|  | statistic | `{"execution_price": "next_open", "problems": ["signal_lag_bars=0: only defensible with next_open execution; verify fills manually"], "signal_change_rate_per_bar` |  |
| `regime_transfer` | insufficient | H0: the OOS regime statistics come from a different distribution than the IS ones (non-stationarity) | **proves:** nothing — **does not prove:** no regime statistics on both sides of the split |
|  | statistic | `{"is_regimes": null, "oos_regimes": null}` |  |
| `feature_drift` | insufficient | H0: OOS feature distributions are not shifted relative to the train fold | **proves:** nothing — the record has no feature_drift block — **does not prove:** it cannot certify that features are in-distribution on OOS |
|  | statistic | `{"feature_drift_available": false}` |  |
| `data_snooping_reuse` | warn | H0: the same bars were reused for selection across rounds without the reuse being counted in the hypothesis budget (the OOS window has quietly become part of the training set) | **proves:** if it passes: the record declares no cross-round reuse of the same bars and no selection on the OOS window — **does not prove:** it audits only what the record declares; undeclared reuse cannot be detected from a JSON record — pair it with the effective-hypotheses deflation, which at least prices the declared search |
|  | statistic | `{"effective_hypotheses": 372, "n_rounds_on_same_data": 2, "same_bars_reused_across_rounds": true, "selection_used_oos": false}` |  |
| `hyperparameter_load` | pass | H0: the number of hand-selected features and thresholds is too large relative to the OOS sample for the reported fit to be distinguishable from selection noise | **proves:** if it passes: the OOS window carries at least ~100 bars per feature/threshold knob that was selected, so per-knob selection noise is small — **does not prove:** it is a crude load ratio, not a formal degrees-of-freedom correction; correlated features make the real load smaller, hand-tuning on IS makes the effective load larger |
|  | statistic | `{"n_features_selected": 60, "n_thresholds_tuned": 0, "oos_bars": 10482, "oos_bars_per_tuned_parameter": 171.836066}` |  |

### Blocking reasons
- deflated_sharpe: check failed — H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise)
- credal_sharpe_bounds: check failed — H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0)
- sample_size_adequacy: check failed — H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power
- cost_sensitivity: check failed — H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story)
- stability: check failed — H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge)

### Evidence gaps
- regime_transfer: insufficient evidence in record

### Required next actions
- audit the signal layer: declare signal_lag_bars and signal_change_rate_per_bar, execute at next_open, and explain any turnover above 1.0 per bar
- report every trial (expressions, thresholds, rounds) and re-estimate the Sharpe with multiple-testing deflation, or pre-register the strategy before touching new data
- the claimed OOS Sharpe is not positive, so no window length makes it detectable — fix the strategy before asking for more data (the minimum detectable Sharpe for this window is 2.56865)
- re-run cost sensitivity to >= 2x base costs and report the gross/net decomposition; if the edge dies at 1x, kill the strategy
- report per-sub-window (half-year / vol-regime) performance; a strategy profitable in < 2/3 of sub-windows is regime luck
- compare IS vs OOS regime statistics and either re-fit per regime or state explicitly that the edge is regime-conditional
- stop reusing the same bars for selection across rounds without counting each round in the hypothesis budget; hold out a truly untouched final window

### Provenance
- code_version: 0.2.1
- created_at: 2026-12-24T07:24:05.521924Z
- record_path: reports/wave5/rdagent/w5c-btcusdt/iteration_002.json
- record_sha256: f0b5d711a60a546eddf43e36c0150cd6f81c156d3fae4bb5e7af62351434207a
- round_id: rdagent-btcusdt-iter002
- schema_version: yuka.credal.round-record/1
- source: rd-agent

## Round `rdagent-ethusdt-iter001`

**Verdict: REJECT**

| field | value |
|---|---|
| point_sharpe | -0.625066 |
| S_worst (credal lower) | -4.876766 |
| credal upper | 2.109833 |
| effective_hypotheses | 376 |
| deflated_sharpe_probability | 0.000134 |
| adjusted_p_value | 1.0 |
| minimum_detectable_sharpe | 2.58348 |
| cost_break_even_multiple | 0.523576 |
| stability_fraction_profitable | 0.375 |
| oos_bars | 10482 |

### Checks

| check | verdict | null hypothesis | proves / does not prove |
|---|---|---|---|
| `deflated_sharpe` | fail | H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise) | **proves:** if it passes: the reported Sharpe exceeds the expected maximum of N_eff noise trials by enough that selection bias alone is unlikely to explain it — **does not prove:** it does not prove the edge is causal, will persist, or is free of data snooping beyond the counted trials; N_eff is only as honest as the declared trial counts |
|  | statistic | `{"adjusted_p_value": 1.0, "deflated_sharpe_probability": 0.000134, "effective_hypotheses": 376, "effective_hypotheses_basis": "declared n_trials=376", "expected` |  |
| `credal_sharpe_bounds` | fail | H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0) | **proves:** if it passes: every distribution of true Sharpe consistent with the observed moments, sample size and selection bias still implies a positive worst case (S_worst > 0) — **does not prove:** it does not bound model risk, execution drift, or any bias absent from the record (e.g. unreported trials widen the set further) |
|  | statistic | `{"credal_sharpe_lower": -4.876766, "credal_sharpe_lower_name": "S_worst", "credal_sharpe_upper": 2.109833, "oos_bars": 10482, "point_sharpe": -0.625066, "se_ann` |  |
| `credal_win_rate` | warn | H0: the win rate is <= 0.5 for every Beta prior in the ambiguity set (the edge's sign is an artefact of a few large wins) | **proves:** if it passes: even under the most diffuse prior in the set the win rate is above 50%, so the sign of the edge survives prior imprecision — **does not prove:** it says nothing about the *size* of the edge (that is S_worst) and nothing about why the wins occur; a high win rate can coexist with a Sharpe that collapses to zero after costs |
|  | statistic | `{"credal_level": 0.95, "observations": 10482, "prior_set": [{"posterior_lower": 0.436312, "posterior_upper": 0.455341, "prior_alpha": 0.5, "prior_beta": 0.5, "v` |  |
| `sample_size_adequacy` | fail | H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power | **proves:** if it passes: the OOS window is long enough for the claimed Sharpe to be distinguishable from zero at the stated confidence and power — **does not prove:** it says nothing about whether the Sharpe is genuine (that is the deflation/credal checks) — only that the sample could reveal it |
|  | statistic | `{"minimum_detectable_sharpe": 2.58348, "oos_bars": 10482, "oos_bars_needed_for_80pct_power": null, "t_statistic_sharpe_vs_zero": -0.677836}` |  |
| `purged_embargo_integrity` | pass | H0: the IS and OOS windows overlap within the declared purge + embargo horizon (labels near the boundary leak into the test window) | **proves:** if it passes: the actual timestamps leave at least purge+embargo bars between the end of IS and the start of OOS — no boundary label leakage at the declared horizons — **does not prove:** it does not prove the horizon itself is long enough for the label length (that is the caller's modelling choice), nor that features, not just labels, avoid the boundary |
|  | statistic | `{"bar_count_drift_fraction": 9.5e-05, "declared_oos_bars": 10482, "derived_oos_bars": 10481.0, "embargo_horizon_bars": 24, "is_end": "2024-10-07T05:00:00+00:00"` |  |
| `cost_sensitivity` | fail | H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story) | **proves:** if it passes: the reported net Sharpe survives at least 2x the declared base costs and the gross->net drop is under 50% — **does not prove:** it cannot prove the declared costs are realistic (fee schedule, slippage and impact modelling belong to the producer of the record) |
|  | statistic | `{"break_even_cost_multiple": 0.523576, "break_even_display": 0.523576, "cost_multiples_tested": [0.5, 1.0, 1.5, 2.0, 3.0], "gross_to_net_sharpe_drop_fraction": ` |  |
| `stability` | fail | H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge) | **proves:** if it passes: the strategy is profitable in at least 2/3 of its sub-windows, so the result is not one lucky regime — **does not prove:** sub-windows are still drawn from the same sample; a strategy can be stable and still overfit to the whole period |
|  | statistic | `{"fraction_profitable": 0.375, "mode": "declared_subwindows", "n_subwindows": 8, "subwindow_values": [0.013348, -0.018519, -0.01227, 0.00417, -0.000163, -0.0057` |  |
| `look_ahead_red_flags` | warn | H0: the observed turnover/behaviour is inconsistent with the declared signal lag and change rate (the signal layer peeks at the future) | **proves:** if it passes: the declared lag, execution price and turnover are mutually consistent — no free lunch visible in the reported trading pattern — **does not prove:** it cannot prove the absence of look-ahead inside feature construction; it only cross-checks the declared parameters against the observed trading statistics the record reports |
|  | statistic | `{"execution_price": "next_open", "problems": ["signal_lag_bars=0: only defensible with next_open execution; verify fills manually"], "signal_change_rate_per_bar` |  |
| `regime_transfer` | insufficient | H0: the OOS regime statistics come from a different distribution than the IS ones (non-stationarity) | **proves:** nothing — **does not prove:** no regime statistics on both sides of the split |
|  | statistic | `{"is_regimes": null, "oos_regimes": null}` |  |
| `feature_drift` | insufficient | H0: OOS feature distributions are not shifted relative to the train fold | **proves:** nothing — the record has no feature_drift block — **does not prove:** it cannot certify that features are in-distribution on OOS |
|  | statistic | `{"feature_drift_available": false}` |  |
| `data_snooping_reuse` | pass | H0: the same bars were reused for selection across rounds without the reuse being counted in the hypothesis budget (the OOS window has quietly become part of the training set) | **proves:** if it passes: the record declares no cross-round reuse of the same bars and no selection on the OOS window — **does not prove:** it audits only what the record declares; undeclared reuse cannot be detected from a JSON record — pair it with the effective-hypotheses deflation, which at least prices the declared search |
|  | statistic | `{"effective_hypotheses": 376, "n_rounds_on_same_data": 1, "same_bars_reused_across_rounds": true, "selection_used_oos": false}` |  |
| `hyperparameter_load` | pass | H0: the number of hand-selected features and thresholds is too large relative to the OOS sample for the reported fit to be distinguishable from selection noise | **proves:** if it passes: the OOS window carries at least ~100 bars per feature/threshold knob that was selected, so per-knob selection noise is small — **does not prove:** it is a crude load ratio, not a formal degrees-of-freedom correction; correlated features make the real load smaller, hand-tuning on IS makes the effective load larger |
|  | statistic | `{"n_features_selected": 60, "n_thresholds_tuned": 0, "oos_bars": 10482, "oos_bars_per_tuned_parameter": 171.836066}` |  |

### Blocking reasons
- deflated_sharpe: check failed — H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise)
- credal_sharpe_bounds: check failed — H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0)
- sample_size_adequacy: check failed — H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power
- cost_sensitivity: check failed — H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story)
- stability: check failed — H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge)

### Evidence gaps
- regime_transfer: insufficient evidence in record

### Required next actions
- audit the signal layer: declare signal_lag_bars and signal_change_rate_per_bar, execute at next_open, and explain any turnover above 1.0 per bar
- report every trial (expressions, thresholds, rounds) and re-estimate the Sharpe with multiple-testing deflation, or pre-register the strategy before touching new data
- the claimed OOS Sharpe is not positive, so no window length makes it detectable — fix the strategy before asking for more data (the minimum detectable Sharpe for this window is 2.58348)
- re-run cost sensitivity to >= 2x base costs and report the gross/net decomposition; if the edge dies at 1x, kill the strategy
- report per-sub-window (half-year / vol-regime) performance; a strategy profitable in < 2/3 of sub-windows is regime luck
- compare IS vs OOS regime statistics and either re-fit per regime or state explicitly that the edge is regime-conditional

### Provenance
- code_version: 0.2.1
- created_at: 2026-12-24T07:31:32.615585Z
- record_path: reports/wave5/rdagent/w5c-ethusdt/iteration_001.json
- record_sha256: 5b26523c45fbe5d3c8b89eb738abadc52819e44becbc00ae0ba85410c75515e5
- round_id: rdagent-ethusdt-iter001
- schema_version: yuka.credal.round-record/1
- source: rd-agent

## Round `rdagent-ethusdt-iter002`

**Verdict: REJECT**

| field | value |
|---|---|
| point_sharpe | -1.425058 |
| S_worst (credal lower) | -4.104631 |
| credal upper | 0.100669 |
| effective_hypotheses | 379 |
| deflated_sharpe_probability | 0.002716 |
| adjusted_p_value | 1.0 |
| minimum_detectable_sharpe | 2.598683 |
| cost_break_even_multiple | None |
| stability_fraction_profitable | 0.125 |
| oos_bars | 10482 |

### Checks

| check | verdict | null hypothesis | proves / does not prove |
|---|---|---|---|
| `deflated_sharpe` | fail | H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise) | **proves:** if it passes: the reported Sharpe exceeds the expected maximum of N_eff noise trials by enough that selection bias alone is unlikely to explain it — **does not prove:** it does not prove the edge is causal, will persist, or is free of data snooping beyond the counted trials; N_eff is only as honest as the declared trial counts |
|  | statistic | `{"adjusted_p_value": 1.0, "deflated_sharpe_probability": 0.002716, "effective_hypotheses": 379, "effective_hypotheses_basis": "declared n_trials=379", "expected` |  |
| `credal_sharpe_bounds` | fail | H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0) | **proves:** if it passes: every distribution of true Sharpe consistent with the observed moments, sample size and selection bias still implies a positive worst case (S_worst > 0) — **does not prove:** it does not bound model risk, execution drift, or any bias absent from the record (e.g. unreported trials widen the set further) |
|  | statistic | `{"credal_sharpe_lower": -4.104631, "credal_sharpe_lower_name": "S_worst", "credal_sharpe_upper": 0.100669, "oos_bars": 10482, "point_sharpe": -1.425058, "se_ann` |  |
| `credal_win_rate` | warn | H0: the win rate is <= 0.5 for every Beta prior in the ambiguity set (the edge's sign is an artefact of a few large wins) | **proves:** if it passes: even under the most diffuse prior in the set the win rate is above 50%, so the sign of the edge survives prior imprecision — **does not prove:** it says nothing about the *size* of the edge (that is S_worst) and nothing about why the wins occur; a high win rate can coexist with a Sharpe that collapses to zero after costs |
|  | statistic | `{"credal_level": 0.95, "observations": 10482, "prior_set": [{"posterior_lower": 0.455545, "posterior_upper": 0.47464, "prior_alpha": 0.5, "prior_beta": 0.5, "va` |  |
| `sample_size_adequacy` | fail | H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power | **proves:** if it passes: the OOS window is long enough for the claimed Sharpe to be distinguishable from zero at the stated confidence and power — **does not prove:** it says nothing about whether the Sharpe is genuine (that is the deflation/credal checks) — only that the sample could reveal it |
|  | statistic | `{"minimum_detectable_sharpe": 2.598683, "oos_bars": 10482, "oos_bars_needed_for_80pct_power": null, "t_statistic_sharpe_vs_zero": -1.536325}` |  |
| `purged_embargo_integrity` | pass | H0: the IS and OOS windows overlap within the declared purge + embargo horizon (labels near the boundary leak into the test window) | **proves:** if it passes: the actual timestamps leave at least purge+embargo bars between the end of IS and the start of OOS — no boundary label leakage at the declared horizons — **does not prove:** it does not prove the horizon itself is long enough for the label length (that is the caller's modelling choice), nor that features, not just labels, avoid the boundary |
|  | statistic | `{"bar_count_drift_fraction": 9.5e-05, "declared_oos_bars": 10482, "derived_oos_bars": 10481.0, "embargo_horizon_bars": 24, "is_end": "2024-10-07T05:00:00+00:00"` |  |
| `cost_sensitivity` | fail | H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story) | **proves:** if it passes: the reported net Sharpe survives at least 2x the declared base costs and the gross->net drop is under 50% — **does not prove:** it cannot prove the declared costs are realistic (fee schedule, slippage and impact modelling belong to the producer of the record) |
|  | statistic | `{"break_even_cost_multiple": null, "break_even_display": "does not break even within tested multiples", "cost_multiples_tested": [0.5, 1.0, 1.5, 2.0, 3.0], "gro` |  |
| `stability` | fail | H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge) | **proves:** if it passes: the strategy is profitable in at least 2/3 of its sub-windows, so the result is not one lucky regime — **does not prove:** sub-windows are still drawn from the same sample; a strategy can be stable and still overfit to the whole period |
|  | statistic | `{"fraction_profitable": 0.125, "mode": "declared_subwindows", "n_subwindows": 8, "subwindow_values": [-0.005799, -0.008355, -0.002435, -0.001635, 0.006422, -0.0` |  |
| `look_ahead_red_flags` | warn | H0: the observed turnover/behaviour is inconsistent with the declared signal lag and change rate (the signal layer peeks at the future) | **proves:** if it passes: the declared lag, execution price and turnover are mutually consistent — no free lunch visible in the reported trading pattern — **does not prove:** it cannot prove the absence of look-ahead inside feature construction; it only cross-checks the declared parameters against the observed trading statistics the record reports |
|  | statistic | `{"execution_price": "next_open", "problems": ["signal_lag_bars=0: only defensible with next_open execution; verify fills manually"], "signal_change_rate_per_bar` |  |
| `regime_transfer` | insufficient | H0: the OOS regime statistics come from a different distribution than the IS ones (non-stationarity) | **proves:** nothing — **does not prove:** no regime statistics on both sides of the split |
|  | statistic | `{"is_regimes": null, "oos_regimes": null}` |  |
| `feature_drift` | insufficient | H0: OOS feature distributions are not shifted relative to the train fold | **proves:** nothing — the record has no feature_drift block — **does not prove:** it cannot certify that features are in-distribution on OOS |
|  | statistic | `{"feature_drift_available": false}` |  |
| `data_snooping_reuse` | warn | H0: the same bars were reused for selection across rounds without the reuse being counted in the hypothesis budget (the OOS window has quietly become part of the training set) | **proves:** if it passes: the record declares no cross-round reuse of the same bars and no selection on the OOS window — **does not prove:** it audits only what the record declares; undeclared reuse cannot be detected from a JSON record — pair it with the effective-hypotheses deflation, which at least prices the declared search |
|  | statistic | `{"effective_hypotheses": 379, "n_rounds_on_same_data": 2, "same_bars_reused_across_rounds": true, "selection_used_oos": false}` |  |
| `hyperparameter_load` | pass | H0: the number of hand-selected features and thresholds is too large relative to the OOS sample for the reported fit to be distinguishable from selection noise | **proves:** if it passes: the OOS window carries at least ~100 bars per feature/threshold knob that was selected, so per-knob selection noise is small — **does not prove:** it is a crude load ratio, not a formal degrees-of-freedom correction; correlated features make the real load smaller, hand-tuning on IS makes the effective load larger |
|  | statistic | `{"n_features_selected": 60, "n_thresholds_tuned": 0, "oos_bars": 10482, "oos_bars_per_tuned_parameter": 171.836066}` |  |

### Blocking reasons
- deflated_sharpe: check failed — H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise)
- credal_sharpe_bounds: check failed — H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0)
- sample_size_adequacy: check failed — H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power
- cost_sensitivity: check failed — H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story)
- stability: check failed — H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge)

### Evidence gaps
- regime_transfer: insufficient evidence in record

### Required next actions
- audit the signal layer: declare signal_lag_bars and signal_change_rate_per_bar, execute at next_open, and explain any turnover above 1.0 per bar
- report every trial (expressions, thresholds, rounds) and re-estimate the Sharpe with multiple-testing deflation, or pre-register the strategy before touching new data
- the claimed OOS Sharpe is not positive, so no window length makes it detectable — fix the strategy before asking for more data (the minimum detectable Sharpe for this window is 2.598683)
- re-run cost sensitivity to >= 2x base costs and report the gross/net decomposition; if the edge dies at 1x, kill the strategy
- report per-sub-window (half-year / vol-regime) performance; a strategy profitable in < 2/3 of sub-windows is regime luck
- compare IS vs OOS regime statistics and either re-fit per regime or state explicitly that the edge is regime-conditional
- stop reusing the same bars for selection across rounds without counting each round in the hypothesis budget; hold out a truly untouched final window

### Provenance
- code_version: 0.2.1
- created_at: 2026-12-24T07:34:35.176888Z
- record_path: reports/wave5/rdagent/w5c-ethusdt/iteration_002.json
- record_sha256: 857c6bb0701c3ded84720a3e5d631bf02b15090009e44a3b22e32d8c4f13c983
- round_id: rdagent-ethusdt-iter002
- schema_version: yuka.credal.round-record/1
- source: rd-agent

## Round `rdagent-btcusdt-iter001`

**Verdict: REJECT**

| field | value |
|---|---|
| point_sharpe | -2.749274 |
| S_worst (credal lower) | -7.010057 |
| credal upper | -0.011 |
| effective_hypotheses | 367 |
| deflated_sharpe_probability | 0.0 |
| adjusted_p_value | 1.0 |
| minimum_detectable_sharpe | 2.593202 |
| cost_break_even_multiple | None |
| stability_fraction_profitable | 0.0 |
| oos_bars | 10482 |

### Checks

| check | verdict | null hypothesis | proves / does not prove |
|---|---|---|---|
| `deflated_sharpe` | fail | H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise) | **proves:** if it passes: the reported Sharpe exceeds the expected maximum of N_eff noise trials by enough that selection bias alone is unlikely to explain it — **does not prove:** it does not prove the edge is causal, will persist, or is free of data snooping beyond the counted trials; N_eff is only as honest as the declared trial counts |
|  | statistic | `{"adjusted_p_value": 1.0, "deflated_sharpe_probability": 0.0, "effective_hypotheses": 367, "effective_hypotheses_basis": "declared n_trials=367", "expected_max_` |  |
| `credal_sharpe_bounds` | fail | H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0) | **proves:** if it passes: every distribution of true Sharpe consistent with the observed moments, sample size and selection bias still implies a positive worst case (S_worst > 0) — **does not prove:** it does not bound model risk, execution drift, or any bias absent from the record (e.g. unreported trials widen the set further) |
|  | statistic | `{"credal_sharpe_lower": -7.010057, "credal_sharpe_lower_name": "S_worst", "credal_sharpe_upper": -0.011, "oos_bars": 10482, "point_sharpe": -2.749274, "se_annua` |  |
| `credal_win_rate` | warn | H0: the win rate is <= 0.5 for every Beta prior in the ambiguity set (the edge's sign is an artefact of a few large wins) | **proves:** if it passes: even under the most diffuse prior in the set the win rate is above 50%, so the sign of the edge survives prior imprecision — **does not prove:** it says nothing about the *size* of the edge (that is S_worst) and nothing about why the wins occur; a high win rate can coexist with a Sharpe that collapses to zero after costs |
|  | statistic | `{"credal_level": 0.95, "observations": 10482, "prior_set": [{"posterior_lower": 0.406064, "posterior_upper": 0.42493, "prior_alpha": 0.5, "prior_beta": 0.5, "va` |  |
| `sample_size_adequacy` | fail | H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power | **proves:** if it passes: the OOS window is long enough for the claimed Sharpe to be distinguishable from zero at the stated confidence and power — **does not prove:** it says nothing about whether the Sharpe is genuine (that is the deflation/credal checks) — only that the sample could reveal it |
|  | statistic | `{"minimum_detectable_sharpe": 2.593202, "oos_bars": 10482, "oos_bars_needed_for_80pct_power": null, "t_statistic_sharpe_vs_zero": -2.970199}` |  |
| `purged_embargo_integrity` | pass | H0: the IS and OOS windows overlap within the declared purge + embargo horizon (labels near the boundary leak into the test window) | **proves:** if it passes: the actual timestamps leave at least purge+embargo bars between the end of IS and the start of OOS — no boundary label leakage at the declared horizons — **does not prove:** it does not prove the horizon itself is long enough for the label length (that is the caller's modelling choice), nor that features, not just labels, avoid the boundary |
|  | statistic | `{"bar_count_drift_fraction": 9.5e-05, "declared_oos_bars": 10482, "derived_oos_bars": 10481.0, "embargo_horizon_bars": 24, "is_end": "2024-10-07T05:00:00+00:00"` |  |
| `cost_sensitivity` | fail | H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story) | **proves:** if it passes: the reported net Sharpe survives at least 2x the declared base costs and the gross->net drop is under 50% — **does not prove:** it cannot prove the declared costs are realistic (fee schedule, slippage and impact modelling belong to the producer of the record) |
|  | statistic | `{"break_even_cost_multiple": null, "break_even_display": "does not break even within tested multiples", "cost_multiples_tested": [0.5, 1.0, 1.5, 2.0, 3.0], "gro` |  |
| `stability` | fail | H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge) | **proves:** if it passes: the strategy is profitable in at least 2/3 of its sub-windows, so the result is not one lucky regime — **does not prove:** sub-windows are still drawn from the same sample; a strategy can be stable and still overfit to the whole period |
|  | statistic | `{"fraction_profitable": 0.0, "mode": "declared_subwindows", "n_subwindows": 8, "subwindow_values": [-0.010866, -0.027288, -0.00419, -0.000701, -0.025554, -0.020` |  |
| `look_ahead_red_flags` | warn | H0: the observed turnover/behaviour is inconsistent with the declared signal lag and change rate (the signal layer peeks at the future) | **proves:** if it passes: the declared lag, execution price and turnover are mutually consistent — no free lunch visible in the reported trading pattern — **does not prove:** it cannot prove the absence of look-ahead inside feature construction; it only cross-checks the declared parameters against the observed trading statistics the record reports |
|  | statistic | `{"execution_price": "next_open", "problems": ["signal_lag_bars=0: only defensible with next_open execution; verify fills manually"], "signal_change_rate_per_bar` |  |
| `regime_transfer` | insufficient | H0: the OOS regime statistics come from a different distribution than the IS ones (non-stationarity) | **proves:** nothing — **does not prove:** no regime statistics on both sides of the split |
|  | statistic | `{"is_regimes": null, "oos_regimes": null}` |  |
| `feature_drift` | insufficient | H0: OOS feature distributions are not shifted relative to the train fold | **proves:** nothing — the record has no feature_drift block — **does not prove:** it cannot certify that features are in-distribution on OOS |
|  | statistic | `{"feature_drift_available": false}` |  |
| `data_snooping_reuse` | pass | H0: the same bars were reused for selection across rounds without the reuse being counted in the hypothesis budget (the OOS window has quietly become part of the training set) | **proves:** if it passes: the record declares no cross-round reuse of the same bars and no selection on the OOS window — **does not prove:** it audits only what the record declares; undeclared reuse cannot be detected from a JSON record — pair it with the effective-hypotheses deflation, which at least prices the declared search |
|  | statistic | `{"effective_hypotheses": 367, "n_rounds_on_same_data": 1, "same_bars_reused_across_rounds": true, "selection_used_oos": false}` |  |
| `hyperparameter_load` | pass | H0: the number of hand-selected features and thresholds is too large relative to the OOS sample for the reported fit to be distinguishable from selection noise | **proves:** if it passes: the OOS window carries at least ~100 bars per feature/threshold knob that was selected, so per-knob selection noise is small — **does not prove:** it is a crude load ratio, not a formal degrees-of-freedom correction; correlated features make the real load smaller, hand-tuning on IS makes the effective load larger |
|  | statistic | `{"n_features_selected": 60, "n_thresholds_tuned": 0, "oos_bars": 10482, "oos_bars_per_tuned_parameter": 171.836066}` |  |

### Blocking reasons
- deflated_sharpe: check failed — H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise)
- credal_sharpe_bounds: check failed — H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0)
- sample_size_adequacy: check failed — H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power
- cost_sensitivity: check failed — H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story)
- stability: check failed — H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge)

### Evidence gaps
- regime_transfer: insufficient evidence in record

### Required next actions
- audit the signal layer: declare signal_lag_bars and signal_change_rate_per_bar, execute at next_open, and explain any turnover above 1.0 per bar
- report every trial (expressions, thresholds, rounds) and re-estimate the Sharpe with multiple-testing deflation, or pre-register the strategy before touching new data
- the claimed OOS Sharpe is not positive, so no window length makes it detectable — fix the strategy before asking for more data (the minimum detectable Sharpe for this window is 2.593202)
- re-run cost sensitivity to >= 2x base costs and report the gross/net decomposition; if the edge dies at 1x, kill the strategy
- report per-sub-window (half-year / vol-regime) performance; a strategy profitable in < 2/3 of sub-windows is regime luck
- compare IS vs OOS regime statistics and either re-fit per regime or state explicitly that the edge is regime-conditional

### Provenance
- code_version: 0.2.1
- created_at: 2026-12-24T07:39:37.073655Z
- record_path: reports/wave5/rdagent/w5d-btcusdt/iteration_001.json
- record_sha256: 640f70ca7f0b0c9e81942dee494d24c0105d89746ac8a712764a4d1b19babbf3
- round_id: rdagent-btcusdt-iter001
- schema_version: yuka.credal.round-record/1
- source: rd-agent
