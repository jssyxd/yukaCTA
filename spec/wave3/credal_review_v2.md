# Wave 3 D3 — Credal Transformer mapping and review v2

**Status:** accepted scheme for Wave 3. `credal.py` remains the single reviewer; additive
vacuity fields are implemented in `src/yuka/credal.py` (v0.2.1) and covered by
`src/yuka/test_credal.py`. No CAM transformer is trained or claimed.

**Sources read (2026-12-22):**
- arXiv:2510.12137v1, *Credal Transformer: A Principled Approach for Quantifying and Mitigating Hallucinations in Large Language Models* (Ji, Song, Huang; 14 Oct 2025; NeurIPS 2025 Workshop Reliable ML from Unreliable Data), full PDF.
- `docs/08_credal.md`, `spec/credal_review_contract.md`, `src/yuka/credal.py`.

## 1. What the paper actually proposes

The paper replaces Softmax attention with a **Credal Attention Mechanism (CAM)**:

1. Attention logits `s_ij` become evidence `e_ij = exp(s_ij)`.
2. Dirichlet concentration parameters are `alpha_ij = e_ij + 1` (Eq. 2).
3. The credal set is the set of attention distributions `Dir(p_i | alpha_i)`; a diffuse
   Dirichlet means low/conflicting evidence.
4. Expected attention is `alpha_ij / alpha_i0` (Eq. 3).
5. **Vacuity** is the lack-of-evidence signal `U_i = L / alpha_i0` (Eq. 4).
6. The model abstains when evidence is insufficient; experiments show ID/OOD/nonsense
   uncertainty separation and fewer confident errors on unanswerable questions.
7. Reported overhead: +4.4% inference, +11.6% training step time; GFLOPs unchanged.

The paper has no released weights or code, evaluates LLM hallucination on discriminative
tasks, and has no financial backtest, multiple-testing correction, purged CV, cost model,
or transaction-cost semantics. Reproducing CAM would not answer our question: whether a
trading claim is supported by OOS evidence.

## 2. D3 decision

Use the paper's **statistical paradigm**, not its architecture:

- report a set/interval instead of a point estimate;
- drive decisions from the worst endpoint, not the point estimate;
- carry an explicit vacuity / lack-of-evidence signal;
- abstain (`insufficient_evidence`) when evidence is too thin;
- use distribution shift as OOD evidence (`regime_transfer`, later `feature_drift`);
- never call the result "Credal Transformer implemented" without naming the substitution.

`src/yuka/credal.py` is the canonical reviewer. The existing 11 checks are retained. v2
is additive and schema-compatible with `yuka.credal.round-record/1`.

## 3. Paper-component to reviewer mapping

| Paper component | Wave 3 reviewer component | Implementation | Status |
|---|---|---|---|
| Credal set of attention distributions | Credal interval over true annualised Sharpe (`S_worst`..`S_best`) | `src/yuka/credal.py:623` (`check_credal_bounds`) | implemented |
| Evidence `e_ij` / Dirichlet `alpha_ij` | Per-bar OOS returns are evidence about mean/variance; selection-bias deflation is the worst-case shift | `src/yuka/credal.py:407` (`_sharpe_stats`), `:492` (`_selection_bias_sharpe`), `:525` (`_deflated_sharpe`) | substituted |
| Dirichlet over categorical outcomes | Beta/Dirichlet over `{win, loss}` with imprecise prior set `{(0.5,0.5),(1,1),(2,2)}` | `src/yuka/credal.py:264` (`beta_credal_interval`), `:683` (`check_credal_win_rate`) | implemented |
| Vacuity `U_i = L / alpha_i0` | Binary analogue `U = 2 / (a + b)` from each Beta posterior; `win_rate_vacuity_min/max` in the check statistic | `src/yuka/credal.py:264` and `:683` | implemented v0.2.1 |
| Abstain when evidence insufficient | `verdict = insufficient_evidence` when >=2 evidence gaps or OOS bars < minimum; blocking reasons cleared | `src/yuka/credal.py:1147` (`review_record`) | implemented |
| OOD detection from uncertainty | IS vs OOS volatility/mean shift check | `src/yuka/credal.py:1015` (`check_regime_transfer`) | implemented |
| OOD detection, feature level | PSI / KS drift on model features vs training fold | `src/yuka/credal.py:1094` (`check_feature_drift`, advisory) | implemented v0.2.1 |
| Uncertainty gates the loop | Rejected rounds do not become incumbent; failed trials stay in the trial budget | `spec/selection_rule.md`, global trial ledger, `tools/review_round.py --fail-on-reject` | implemented |
| Differentiable, per-layer CAM | Not reproduced; reviewer is post-hoc JSON audit | n/a | explicitly out of scope |
| Trained CAM checkpoint | Not needed and not available | n/a | not claimed |

## 4. v2 additions

### 4.1 Vacuity (implemented)

For each prior `(a0, b0)`, posterior `a = a0 + wins`, `b = b0 + n - wins`, and:

```
vacuity(prior) = 2 / (a + b)        # K=2 categories, alpha_0 = posterior total evidence
```

`beta_credal_interval` returns per-prior `vacuity` plus `vacuity_min` / `vacuity_max`.
`check_credal_win_rate` exposes `win_rate_vacuity_min` / `win_rate_vacuity_max`.
Vacuity falls as `n` grows, matching Eq. 4's "lack of total evidence"; it is a diagnostic
and does not by itself turn `accept` into a rejection.

### 4.2 Abstention

`insufficient_evidence` is the paper's abstention analogue. Conditions (unchanged):
two or more evidence gaps, or OOS bars below `MIN_OOS_BARS_DEFAULT = 2190`. The output
lists `evidence_gaps` and `required_next_actions`; `blocking_reasons` is empty because
abstention is not an accusation. A producer must resubmit with full evidence rather than
treating abstention as a pass.

### 4.3 OOD / feature drift (implemented v0.2.1, advisory)

Requested optional record block:

```json
"data": {
  "feature_drift": [
    {"feature": "f0", "psi": 0.08, "ks_pvalue": 0.42, "window": "fold_3_oos_vs_train"}
  ]
}
```

`check_feature_drift` (advisory/warn, not an integrity failure):
- `warn` if any `psi > 0.20` or `ks_pvalue < 0.01` on a material feature;
- `accept_with_caution` at minimum; if drift is extreme or widespread, require retrain /
  recalibration before claiming the same edge;
- absent block => `insufficient` but **advisory**, so existing records do not gain an
  evidence gap.
- PSI/KS must be computed on the training fold only and against the OOS fold, with the
  exact bin edges recorded; never fitted on holdout.

This is the financial analogue of the paper's ID/OOD uncertainty separation. Implemented
in `src/yuka/credal.py` (`check_feature_drift`) with a negative test in
`src/yuka/test_credal.py` (inject PSI/KS drift -> warn -> `accept_with_caution`).
`feature_drift` remains advisory; W2 `ml-pipeline` must populate the block per fold.

### 4.4 Required evidence for every Wave 3 round

In addition to existing schema fields, each round record must provide:
`performance.oos_returns` (or skew/kurtosis), `wins_oos`, `cost_sensitivity` (0.5x..3x),
`subwindows`, `is_regime_stats`, `oos_regime_stats`, full `hypothesis_search` including
Wave 2's 363 inherited trials (`n_rounds_on_same_data`, `same_bars_reused_across_rounds`),
and `signal_lag_bars` / `execution_price` / `signal_change_rate_per_bar`. Missing fields
produce evidence gaps; two or more => abstention.

## 5. Gate and negative tests

- Gate: `verdict == accept` only; `accept_with_caution` requires human review; `reject`
  blocks incumbent promotion; `insufficient_evidence` is reported, not promoted.
- Negative tests must keep passing: `spec/examples/overfit.json` rejects with
  `blocking_reasons`; `spec/examples/insufficient_evidence.json` abstains with
  `evidence_gaps`; deterministic JSON across runs; CLI `--fail-on-reject` returns 3 on
  overfit and 0 on honest.
- Vacuity test added in `src/yuka/test_credal.py`: more observations lower vacuity; the
  win-rate check exposes both min and max.

## 6. Explicit unresolved gaps

1. No CAM checkpoint or per-layer attention; no claim of exact paper reproduction.
2. Paper addresses LLM hallucination, not P&L overfitting; `deflated_sharpe`,
   `purged_embargo_integrity`, `cost_sensitivity`, `data_snooping_reuse`, and
   `hyperparameter_load` are our additions, not paper equations.
3. `feature_drift` is advisory and depends on producer-reported PSI/KS; W2 must compute it
   from actual fold distributions and never from holdout.
4. `credal_win_rate` remains advisory; win-rate is not a P&L edge and must not gate alone.
5. Vacuity is a diagnostic on the Beta/Dirichlet win-rate model, not a full credal set
   over all model parameters. `S_worst` remains the binding lower bound.
