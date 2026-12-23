# Credal review report

reviewer: src/yuka/credal.py v0.2.0 (schema yuka.credal.round-record/1)

## Round `w2-btc-native-f58-th0.5-h24`

**Verdict: REJECT**

| field | value |
|---|---|
| point_sharpe | -1.48399 |
| S_worst (credal lower) | -10.009394 |
| credal upper | 5.927287 |
| effective_hypotheses | 363 |
| deflated_sharpe_probability | 0.0 |
| adjusted_p_value | 1.0 |
| minimum_detectable_sharpe | 1.897629 |
| cost_break_even_multiple | None |
| stability_fraction_profitable | 0.125 |
| oos_bars | 19074 |

### Checks

| check | verdict | null hypothesis | proves / does not prove |
|---|---|---|---|
| `deflated_sharpe` | fail | H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise) | **proves:** if it passes: the reported Sharpe exceeds the expected maximum of N_eff noise trials by enough that selection bias alone is unlikely to explain it — **does not prove:** it does not prove the edge is causal, will persist, or is free of data snooping beyond the counted trials; N_eff is only as honest as the declared trial counts |
|  | statistic | `{"adjusted_p_value": 1.0, "deflated_sharpe_probability": 0.0, "effective_hypotheses": 363, "effective_hypotheses_basis": "declared n_trials=363", "expected_max_` |  |
| `credal_sharpe_bounds` | fail | H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0) | **proves:** if it passes: every distribution of true Sharpe consistent with the observed moments, sample size and selection bias still implies a positive worst case (S_worst > 0) — **does not prove:** it does not bound model risk, execution drift, or any bias absent from the record (e.g. unreported trials widen the set further) |
|  | statistic | `{"credal_sharpe_lower": -10.009394, "credal_sharpe_lower_name": "S_worst", "credal_sharpe_upper": 5.927287, "oos_bars": 19074, "point_sharpe": -1.48399, "se_ann` |  |
| `credal_win_rate` | warn | H0: the win rate is <= 0.5 for every Beta prior in the ambiguity set (the edge's sign is an artefact of a few large wins) | **proves:** if it passes: even under the most diffuse prior in the set the win rate is above 50%, so the sign of the edge survives prior imprecision — **does not prove:** it says nothing about the *size* of the edge (that is S_worst) and nothing about why the wins occur; a high win rate can coexist with a Sharpe that collapses to zero after costs |
|  | statistic | `{"credal_level": 0.95, "observations": 19074, "prior_set": [{"posterior_lower": 0.493219, "posterior_upper": 0.50741, "prior_alpha": 0.5, "prior_beta": 0.5}, {"` |  |
| `sample_size_adequacy` | fail | H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power | **proves:** if it passes: the OOS window is long enough for the claimed Sharpe to be distinguishable from zero at the stated confidence and power — **does not prove:** it says nothing about whether the Sharpe is genuine (that is the deflation/credal checks) — only that the sample could reveal it |
|  | statistic | `{"minimum_detectable_sharpe": 1.897629, "oos_bars": 19074, "oos_bars_needed_for_80pct_power": null, "t_statistic_sharpe_vs_zero": -2.190905}` |  |
| `purged_embargo_integrity` | pass | H0: the IS and OOS windows overlap within the declared purge + embargo horizon (labels near the boundary leak into the test window) | **proves:** if it passes: the actual timestamps leave at least purge+embargo bars between the end of IS and the start of OOS — no boundary label leakage at the declared horizons — **does not prove:** it does not prove the horizon itself is long enough for the label length (that is the caller's modelling choice), nor that features, not just labels, avoid the boundary |
|  | statistic | `{"bar_count_drift_fraction": 5.2e-05, "declared_oos_bars": 19074, "derived_oos_bars": 19073.0, "embargo_horizon_bars": 24, "is_end": "2024-10-07T11:00:00+00:00"` |  |
| `cost_sensitivity` | pass | H0: the net edge is zero or negative at a modest multiple of the declared base costs (the gross-to-net gap is the whole story) | **proves:** if it passes: the reported net Sharpe survives at least 2x the declared base costs and the gross->net drop is under 50% — **does not prove:** it cannot prove the declared costs are realistic (fee schedule, slippage and impact modelling belong to the producer of the record) |
|  | statistic | `{"break_even_cost_multiple": null, "break_even_display": "> 3.0x (edge survives every tested multiple)", "cost_multiples_tested": [0.5, 1.0, 1.5, 2.0, 3.0], "gr` |  |
| `stability` | fail | H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge) | **proves:** if it passes: the strategy is profitable in at least 2/3 of its sub-windows, so the result is not one lucky regime — **does not prove:** sub-windows are still drawn from the same sample; a strategy can be stable and still overfit to the whole period |
|  | statistic | `{"fraction_profitable": 0.125, "mode": "declared_subwindows", "n_subwindows": 8, "subwindow_values": [0.084096, -0.045224, -0.069517, -0.006356, -0.035612, -0.0` |  |
| `look_ahead_red_flags` | warn | H0: the observed turnover/behaviour is inconsistent with the declared signal lag and change rate (the signal layer peeks at the future) | **proves:** if it passes: the declared lag, execution price and turnover are mutually consistent — no free lunch visible in the reported trading pattern — **does not prove:** it cannot prove the absence of look-ahead inside feature construction; it only cross-checks the declared parameters against the observed trading statistics the record reports |
|  | statistic | `{"execution_price": "next_open", "problems": ["signal_lag_bars=0: only defensible with next_open execution; verify fills manually"], "signal_change_rate_per_bar` |  |
| `regime_transfer` | pass | H0: the OOS regime statistics are shifted beyond tolerance relative to IS (volatility ratio outside [0.6, 1.67], or mean shift z > 2.5) | **proves:** if it passes: the in-sample and out-of-sample regime statistics agree within tolerance, so the IS fit is not obviously regime-specific — **does not prove:** with few bars per regime the mean-shift z has low power; the check is mainly sensitive to volatility/shape shifts, and cannot rule out unseen future regimes (crypto regimes differ from the original Chinese-futures sample — that transfer risk is NOT covered here) |
|  | statistic | `{"regimes": [{"is_bars": 22185, "mean_shift_z": 0.836275, "oos_bars": 9453, "regime": "low_vol", "vol_ratio_oos_over_is": 0.801805}, {"is_bars": 22185, "mean_sh` |  |
| `data_snooping_reuse` | warn | H0: the same bars were reused for selection across rounds without the reuse being counted in the hypothesis budget (the OOS window has quietly become part of the training set) | **proves:** if it passes: the record declares no cross-round reuse of the same bars and no selection on the OOS window — **does not prove:** it audits only what the record declares; undeclared reuse cannot be detected from a JSON record — pair it with the effective-hypotheses deflation, which at least prices the declared search |
|  | statistic | `{"effective_hypotheses": 363, "n_rounds_on_same_data": 2, "same_bars_reused_across_rounds": true, "selection_used_oos": false}` |  |
| `hyperparameter_load` | pass | H0: the number of hand-selected features and thresholds is too large relative to the OOS sample for the reported fit to be distinguishable from selection noise | **proves:** if it passes: the OOS window carries at least ~100 bars per feature/threshold knob that was selected, so per-knob selection noise is small — **does not prove:** it is a crude load ratio, not a formal degrees-of-freedom correction; correlated features make the real load smaller, hand-tuning on IS makes the effective load larger |
|  | statistic | `{"n_features_selected": 60, "n_thresholds_tuned": 1, "oos_bars": 19074, "oos_bars_per_tuned_parameter": 307.645161}` |  |

### Blocking reasons
- deflated_sharpe: check failed — H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise)
- credal_sharpe_bounds: check failed — H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0)
- sample_size_adequacy: check failed — H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power
- stability: check failed — H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge)

### Required next actions
- audit the signal layer: declare signal_lag_bars and signal_change_rate_per_bar, execute at next_open, and explain any turnover above 1.0 per bar
- report every trial (expressions, thresholds, rounds) and re-estimate the Sharpe with multiple-testing deflation, or pre-register the strategy before touching new data
- extend the OOS window to >= None bars (or lower the claimed Sharpe) so the claim is detectable at 5% significance / 80% power
- report per-sub-window (half-year / vol-regime) performance; a strategy profitable in < 2/3 of sub-windows is regime luck
- stop reusing the same bars for selection across rounds without counting each round in the hypothesis budget; hold out a truly untouched final window

### Provenance
- code_version: 0.2.0
- created_at: 2026-12-13T09:32:07.435406Z
- record_path: spec/rounds/wave2_btc_native.json
- record_sha256: 4a42275f9191e61a0f5e098fb7a819d35b5392f1f1634d00679d8992b1618877
- round_id: w2-btc-native-f58-th0.5-h24
- schema_version: yuka.credal.round-record/1
- source: harness
