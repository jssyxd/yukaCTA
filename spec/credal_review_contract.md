# Credal review contract

**Status:** normative. **Schema version:** `yuka.credal.round-record/1`
**Reviewer:** `src/yuka/credal.py` (v0.2.1) · **CLI:** `tools/review_round.py`

This document is the contract between *producers* of optimisation rounds
(RD-Agent factor/model co-optimisation, AlphaGPT factor mining, our own harness) and
the *reviewer* that gates them.

Two contracts are specified:

1. **Input contract** — the JSON every optimisation round must emit so the reviewer
   can consume all three producers' output uniformly.
2. **Output contract** — the verdict JSON the reviewer emits.

The reviewer's job is not to decide whether a strategy is good. It is to decide
**whether the claim is trustworthy** and **what the worst case consistent with the
evidence is** (the credal set). A round that is rejected is not "a bad strategy" —
it is "a claim this evidence cannot support". `docs/08_credal.md` explains the
statistics behind every field.

---

## 1. Input contract — `yuka.credal.round-record/1`

A round record is a single JSON **object**. Unknown extra keys are allowed (producers
may attach their own diagnostics); the reviewer ignores them.

### 1.1 Top level

| field | type | required | meaning |
|---|---|---|---|
| `schema_version` | string | **yes** | must equal `"yuka.credal.round-record/1"` |
| `round_id` | string | **yes** | unique, non-empty identifier of the round |
| `source` | string | **yes** | one of `"rd-agent"`, `"alphagpt"`, `"harness"`, `"other"` |
| `created_at` | string | **yes** | ISO-8601 timestamp of record creation |
| `strategy` | object | **yes** | see 1.2 |
| `data` | object | **yes** | see 1.3 |
| `performance` | object | **yes** | see 1.4 |
| `hypothesis_search` | object | **yes** | see 1.5 |
| `notes` | string | no | free text for humans; ignored by the reviewer |

`source` and `round_id` are the provenance keys of the verdict; `round_id` must be
unique across rounds because the batch comparison table is keyed by it.

### 1.2 `strategy`

| field | type | required | meaning |
|---|---|---|---|
| `name` | string | **yes** | non-empty strategy identifier |
| `bar_interval_minutes` | number > 0 | **yes** | bar size; sets the annualisation factor (60 → 8766 bars/yr for 24/7 crypto) |
| `signal_lag_bars` | integer ≥ 0 | **yes** | bars between signal observation and order placement |
| `execution_price` | string | **yes** | one of `"next_open"`, `"close"`, `"vwap"` |
| `description` | string | no | free text |
| `signal_change_rate_per_bar` | number ≥ 0 | no | fraction of positions that change every bar; used to cross-check turnover |

`signal_lag_bars = 0` is only defensible with `execution_price = "next_open"`.
With `"close"` or `"vwap"` a zero lag is same-bar execution and is treated as
look-ahead by the `look_ahead_red_flags` check.

### 1.3 `data`

| field | type | required | meaning |
|---|---|---|---|
| `is_period.start` / `is_period.end` | ISO-8601 string | **yes** | in-sample window |
| `oos_period.start` / `oos_period.end` | ISO-8601 string | **yes** | out-of-sample window |
| `n_bars_is` | integer > 0 | **yes** | bars in the IS window |
| `n_bars_oos` | integer > 0 | **yes** | bars in the OOS window |
| `purge_horizon_bars` | integer ≥ 0 | **yes** | bars purged around the split (label horizon) |
| `embargo_horizon_bars` | integer ≥ 0 | **yes** | bars embargoed after the split |
| `purge_applied` | boolean | no | producer's own claim that the purge was applied (the reviewer checks the timestamps, not this flag) |
| `symbols` | string[] | no | instruments covered |
| `oos_returns` | number[] | no | per-bar OOS returns (period returns, not P&L) |

**Timestamps are the ground truth.** `purge_applied` is only a claim; the
`purged_embargo_integrity` check recomputes the actual gap between `is_period.end`
and `oos_period.start` in bars and compares it with `purge_horizon_bars +
embargo_horizon_bars`. A record whose flag says `true` but whose timestamps show a
one-bar gap is rejected. `oos_period.start` must be strictly after `is_period.end`
(the validator enforces this).

`oos_returns` is optional but strongly recommended: when present the reviewer
recomputes skewness and kurtosis from it (and uses it for the sub-window stability
slice). When absent, `performance.oos_skew` / `performance.oos_kurtosis_excess`
must be supplied or the sampling error of the Sharpe is estimated under the
conservative assumption of zero skew and excess kurtosis.

### 1.4 `performance`

| field | type | required | meaning |
|---|---|---|---|
| `sharpe_is_annual` | number | **yes** | annualised IS Sharpe (reported, for reference) |
| `sharpe_oos_annual` | number | **yes** | annualised OOS Sharpe — **the claim under review** |
| `gross_sharpe_annual` | number | no | before costs; needed for the gross→net collapse |
| `net_sharpe_annual` | number | no | after costs |
| `oos_skew` | number | no | skewness of per-bar OOS returns |
| `oos_kurtosis_excess` | number | no | **excess** kurtosis (0 = Gaussian) |
| `wins_oos` | integer | no | number of profitable OOS bars (for the Beta/Dirichlet win-rate credal interval) |
| `turnover_per_bar` | number ≥ 0 | no | fraction of the portfolio traded per bar |
| `cost_sensitivity` | object[] | no | `[{cost_multiple, net_sharpe}, ...]` — the cost ladder |
| `subwindows` | object[] | no | `[{label, net_return}, ...]` — half-year / regime slices |
| `is_regime_stats` | object[] | no | `[{name, vol_per_bar, mean_return_per_bar, n_bars}, ...]` |
| `oos_regime_stats` | object[] | no | same shape, for the OOS window |

`cost_sensitivity` entries need at least `cost_multiple` and one of `net_sharpe` /
`net_return_annual`. `subwindows` entries need a `label` and one of `net_return` /
`sharpe`.

### 1.5 `hypothesis_search` — the honesty block

This is the block that most often reveals an overfit. Under-reporting it is the
single most damaging thing a producer can do, because the reviewer's deflation is
only as strong as this block.

| field | type | required | meaning |
|---|---|---|---|
| `n_trials` | integer ≥ 1 | **yes** | total trials on the same data (expressions × thresholds × rounds) |
| `n_factor_expressions_tried` | integer ≥ 0 | no | distinct factor expressions evaluated |
| `n_thresholds_tuned` | integer ≥ 0 | no | threshold knobs tuned per candidate |
| `n_rounds_on_same_data` | integer ≥ 0 | no | optimisation rounds that re-used the same bars |
| `n_features_selected` | integer ≥ 0 | no | hand-derived features entering the final model (60 in this project) |
| `same_bars_reused_across_rounds` | boolean | no | cross-round reuse of the same bars |
| `selection_used_oos` | boolean | no | whether selection ever looked at the OOS window (**`true` ⇒ automatic reject**) |
| `preregistered` | boolean | no | whether the strategy was frozen before the OOS window opened |
| `trial_sharpes` | number[] | no | the per-trial Sharpe distribution (strongly recommended) |
| `trial_sharpe_std_annual` | number | no | dispersion of the trial Sharpes, if the list is not available |

**Effective number of hypotheses.** The reviewer uses

```
N_eff = max(n_trials, n_factor_expressions_tried × (1 + n_thresholds_tuned) × max(1, n_rounds_on_same_data))
```

so under-reporting `n_trials` cannot make the deflation look better than the
declared search space. The realised `N_eff` and which term won are reported as
`effective_hypotheses` and `effective_hypotheses_basis`.

**Trial dispersion.** `trial_sharpes` (or `trial_sharpe_std_annual`) is the scale
that turns the multiple-testing adjustment into a number. If neither is given, the
reviewer falls back to the estimator's own standard error — a deliberately
conservative, larger bias allowance — and says so in
`expected_max_noise_sharpe_annual`.

### 1.6 Validator

`yuka.credal.validate_record(record) -> list[str]` returns a list of violations
(empty ⇒ valid); `yuka.credal.load_record(path)` raises
`yuka.credal.RecordValidationError` with the same messages. The CLI prints every
violation and marks the record `invalid_record` (exit code 1).

Example violations:

```
round_id: missing required field (a non-empty string)
performance.sharpe_oos_annual: must be a number, got str
data.oos_period.start: must be strictly after data.is_period.end (use the purge/embargo horizons for the required gap)
hypothesis_search.n_trials: must be an integer >= 1, got 0
```

### 1.7 Example records

| file | what it is | expected verdict |
|---|---|---|
| `spec/examples/honest.json` | pre-registered strategy, 3 trials, 4 years of hourly OOS, full evidence | `accept` |
| `spec/examples/overfit.json` | RD-Agent best-of-5000: IS Sharpe 5.4, OOS 2.9 on a **29-day** window, gross 6.1 → net 1.35, purge declared but not applied, lag-0 close execution, 1.35/bar turnover | `reject` |
| `spec/examples/insufficient_evidence.json` | schema-valid but evidence-free: 720 OOS bars, no cost ladder, no sub-windows, no regime stats | `insufficient_evidence` |

The overfit example is deliberately the kind of record a naive reviewer passes:
high IS Sharpe, positive OOS Sharpe, "OOS" window present. The test suite proves
the reviewer rejects it.

---

## 2. Output contract — the verdict

`yuka.credal.review_record(record)` returns a JSON object with exactly these
top-level fields (the CLI writes it verbatim, sorted and indented).

| field | type | meaning |
|---|---|---|
| `verdict` | string | `"accept"` \| `"accept_with_caution"` \| `"reject"` \| `"insufficient_evidence"` (plus `"invalid_record"` for a contract violation, emitted by the CLI) |
| `credal_sharpe_lower` | number \| null | the **worst case** consistent with the evidence (named `S_worst`) |
| `credal_sharpe_upper` | number \| null | the best case consistent with the evidence |
| `credal_sharpe_lower_name` | string | the name of the lower bound: `"S_worst"` |
| `credal_sharpe_lower_description` | string | what the lower bound means, in words |
| `point_sharpe` | number | the reported OOS Sharpe, unadjusted |
| `effective_hypotheses` | integer | `N_eff` (see 1.5) |
| `effective_hypotheses_basis` | string | which term of the `N_eff` formula won |
| `adjusted_p_value` | number \| null | multiple-testing adjusted p-value (max of the deflated-Sharpe p and the Bonferroni floor) |
| `deflated_sharpe_probability` | number \| null | `P(true SR > expected best-of-N noise SR)` |
| `minimum_detectable_sharpe` | number \| null | smallest Sharpe the OOS window could have detected |
| `cost_break_even_multiple` | number \| null | multiple of base costs at which the net edge hits zero (`null` = survives every tested multiple) |
| `stability_fraction_profitable` | number \| null | fraction of sub-windows that were profitable |
| `oos_bars` | integer | OOS sample size actually used |
| `evidence_gaps` | string[] | what the record failed to provide (non-blocking) |
| `checks` | object[] | one record per check (see 2.1) |
| `blocking_reasons` | string[] | why the verdict is `reject` (empty otherwise, and empty for `insufficient_evidence` — abstention is not rejection) |
| `required_next_actions` | string[] | what the producer must do to make the claim reviewable |
| `provenance` | object | `round_id`, `source`, `created_at`, `record_sha256`, `record_path`, `code_version`, `schema_version` |

### 2.1 Per-check record

Every entry of `checks` has the same shape:

| field | meaning |
|---|---|
| `name` | machine name (e.g. `deflated_sharpe`) |
| `title` | human name |
| `statistic` | the numbers the check computed (check-specific) |
| `null_hypothesis` | the H0 the check tests, in words |
| `verdict` | `"pass"` \| `"warn"` \| `"fail"` \| `"insufficient"` |
| `advisory` | `true` for checks that can never block a record and never create an evidence gap |
| `proves` | what a `pass` does establish |
| `does_not_prove` | what a `pass` does **not** establish |

The twelve checks: `deflated_sharpe`, `credal_sharpe_bounds`, `credal_win_rate`
(advisory), `sample_size_adequacy`, `purged_embargo_integrity`, `cost_sensitivity`,
`stability`, `look_ahead_red_flags`, `regime_transfer`, `feature_drift` (advisory;
optional `data.feature_drift` block with PSI/KS), `data_snooping_reuse`,
`hyperparameter_load`.

`feature_drift` is **advisory**: when `data.feature_drift` is supplied, it reports
PSI/KS per feature and warns (downgrading `accept` to `accept_with_caution`) if any
`psi > 0.20` or `ks_pvalue < 0.01`; absence is advisory insufficient and does not
create an evidence gap. See `spec/wave3/credal_review_v2.md`.

`credal_win_rate` is **advisory**: it reports a credal interval for the OOS win rate
under an imprecise Beta-prior set (the paper's Dirichlet, restricted to two
categories) and checks whether the *sign* of the edge survives prior imprecision. It
never blocks and never creates an evidence gap, but an advisory warning downgrades
`accept` to `accept_with_caution`. Its statistic also reports the paper-Eq.4 binary
vacuity analogue `win_rate_vacuity_min` / `win_rate_vacuity_max = min/max 2/(a+b)`
over the posterior concentration parameters; lower means more evidence. This is a
diagnostic, not a separate gate (see `spec/wave3/credal_review_v2.md`).

### 2.2 How the verdict is decided

The decision is a set of lanes, in order:

1. **Integrity lane** — `purged_embargo_integrity` or `look_ahead_red_flags` failed
   ⇒ `reject`, regardless of everything else. A claim produced by a leaking split
   or a peeking signal cannot be rehabilitated by a good-looking Sharpe.
2. **Selection lane** — `N_eff ≥ 10` and `adjusted_p_value > 0.10` while the point
   Sharpe is positive ⇒ `reject`: the reported edge is what the best of `N_eff`
   noise trials would have produced.
3. **Abstention lane** — two or more evidence gaps, or fewer OOS bars than
   `--min-oos-bars` (default 2190 ≈ 3 months of hourly bars) ⇒
   `insufficient_evidence`. `blocking_reasons` is cleared: abstaining is not an
   accusation.
4. **Any other failed check** ⇒ `reject`.
5. **`S_worst ≤ 0`** ⇒ `reject`: the worst case consistent with the evidence is a
   non-positive edge.
6. Otherwise: `accept` if there are no warnings (blocking or advisory), the deflated
   Sharpe probability ≥ 0.95 and the adjusted p-value ≤ 0.05; else
   `accept_with_caution`.

**The verdict is driven by the lower bound of the credal set, never by the point
estimate.** A record can have an excellent point Sharpe and still be rejected.

### 2.3 Determinism

`review_record` is a pure function of the record: stdlib only, no RNG, no clock,
no network. `provenance.record_sha256` is the SHA-256 of the canonical JSON of the
record. Reviewing the same file twice yields byte-identical output; the test suite
asserts this.

### 2.4 Batch output

With more than one input the CLI writes

```json
{ "schema_version": "yuka.credal.verdict-batch/1", "count": N, "verdicts": [ ... ] }
```

and the report gains a **Comparison** table (round, verdict, point Sharpe,
`S_worst`, `S_best`, DSR, adjusted p, `N_eff`, number of blockers) so a
multi-round improvement claim can be checked at a glance.

---

## 3. Using the contract

```bash
# one round
python tools/review_round.py --input spec/examples/overfit.json \
        --out /tmp/verdict.json --report /tmp/verdict.md

# every round of a campaign, with a comparison table
python tools/review_round.py --batch rounds/ --out /tmp/campaign.json \
        --report /tmp/campaign.md

# CI gate: fail the build when a round is rejected
python tools/review_round.py --batch rounds/ --out /tmp/campaign.json --fail-on-reject
```

Exit codes: `0` all reviewed · `1` a record violated the contract · `2` usage error
· `3` `--fail-on-reject` triggered · `4` `--fail-on-caution` triggered.
