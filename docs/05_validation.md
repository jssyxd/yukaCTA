# 05 — Validation methodology (yukaCTA → crypto)

> Owner: `backtest` worker. Files: `src/yuka/metrics.py`, `src/yuka/backtest.py`,
> `src/yuka/validation.py`, `tools/run_backtest.py`, `src/yuka/test_backtest.py`.
> Every number that reaches a decision must come out of this harness. A result
> produced by a harness that has not been validated is not a result.

This document states, for every test in the battery: the **null hypothesis**, the
**statistic**, the **pass criterion**, and **what a failure means**. The code
docstrings repeat the null hypothesis so a reader never has to leave the source
to interpret a `passes` flag.

---

## 1. Timing and execution model

This is the part that decides whether the harness can lie to you.

| Rule | Definition |
|---|---|
| Bar index | `bars` is indexed by **bar close** time in UTC. Bar `t` covers `(t-1h, t]`; `open[t]` is the price at `t-1h`. |
| Signal lag | `signal[t]` is the model output **as known at the end of bar `t`**. The TDX model already applies its own `REF(x,1)` lag, so the harness adds **no** second lag to the signal. |
| Position formation | `target[t] = f(signal[t], vol[t])` is formed at the close of bar `t`. |
| Execution | The position is filled at the **open of bar `t+1`** (market order). `positions[t+1] == target[t]` — enforced structurally, asserted in `test_positions_are_lagged_one_bar`. |
| Holding period | A position held over bar `i` earns `open[i+1]/open[i] - 1`; the last bar is marked to `close[-1]`. |
| Costs | Charged on the traded notional `|Δposition|` at the fill: `(fee_bps + slippage_bps)/1e4` per unit of notional, in the same bar as the trade. |
| Funding | `position × funding_rate` per bar, deducted from the return. Positive rate = longs pay shorts. |
| Equity | `equity[t] = equity[t-1] × (1 + net_return[t])`, self-financing, starting at `notional` (default 1.0). |

**No look-ahead is possible inside the harness** because the position for bar
`t+1` can only depend on data available at the close of bar `t`. Look-ahead *in
the signal* is a different failure and is what the white-hat battery (§7) is
for.

### 1.1 Sizing

Default `sizing="vol_target"`:

```
target[t] = side[t] × conf[t] × target_vol / realised_vol[t]
```

* `target_vol` — annualised (default **10% p.a.**).
* `realised_vol[t]` — annualised rolling standard deviation (`ddof=1`) of the
  60-minute log returns of `close` over `vol_window` bars (default **720 bars
  ≈ 30 days**), scaled by `sqrt(365×24)`. Requires at least `vol_window/4`
  observations; the position is **zero** while the estimator warms up and
  whenever realised vol is degenerate.
* The result is clipped to `±max_leverage` (default **1.0**).

Alternatives: `sizing="fixed"` (`side × conf`) and `sizing="full"` (`side`).
Sizing is a parameter because the sizing scheme is itself an assumption that
has to be falsifiable.

### 1.2 Where the model's own lag sits, and how it is declared

The parsed model (`docs/01_parse.md`, `spec/yuka_model.json`) reproduces
`SCORE/SIDE/CONF` by summing the tree leaves and applying `REF(..., 1)` when
`READY`. So the **published** value at bar `t` is a function of the data up to
bar `t-1`: the model already carries a one-bar lag.

The harness contributes **one further bar of its own**: it always forms the
position from `target[i-1]` and fills at `open[i]`. The total staleness is
therefore:

| Delivered signal | Information available at | Executed by the harness at | Effective staleness |
|---|---|---|---|
| already `REF`-lagged (`sig[t] = f(data ≤ t-1)`) | close of bar `t-1` | open of bar `t+1` | **2 bars** |
| not lagged (`sig[t] = f(data ≤ t)`) | close of bar `t` | open of bar `t+1` | **1 bar** |

`signal_lag_bars` **declares** which of the two applies. It is
**informational**: it does *not* change the execution timing (the harness
always trades `target[i-1]` at `open[i]`). It exists because the white-hat
battery has to place its look-ahead probe **relative to the model's
information set** and not relative to the harness's own conservatism
(§9.2).

* `signal_lag_bars = 0` (the default) — "computed from bar `t`'s data, usable
  at bar `t+1`'s open". This is what the synthetic unit tests assume.
* `signal_lag_bars = 1` — the model already applies `REF(x,1)` (the yukaCTA
  TDX head does). **Use this for the real port.**

The CLI flag is `--signal-lag-bars` (default 0) and the value is recorded in
`meta.params.signal_lag_bars` of every report.

> The harness is deliberately conservative by one bar relative to a live
> trader who acts on the `REF`-lagged value the moment it is published. That
> is the safe direction — a harness that is too generous is worse than one
> that is too strict — but it must be *known*, not accidental. The
> `shift_forward` white-hat test (§9.1) measures the cost of that extra bar:
> delaying the signal by one more bar and comparing the Sharpes says how much
> of the edge survives an extra bar of staleness.

### 1.3 Multi-instrument (panel)

`run_panel_backtest(panels)` runs each symbol independently and combines the
net return series with equal capital weights. Because every symbol is scaled to
the same annualised target volatility, equal capital weights give **equal risk
contribution** — *assuming uncorrelated instruments*. Correlations are **not**
modelled; a panel of correlated perpetuals will have concentrated risk and the
panel Sharpe must not be read as a portfolio Sharpe without that caveat.

---

## 2. Cost models

| Model | Fee | Slippage | Fill rule |
|---|---|---|---|
| `taker` (default) | 5 bps one-way | 2 bps one-way | market order at the next open |
| `maker` | 1 bps (passive) / 5 bps (crossed) | 0 | passive limit at `close[t]`, filled only if the next bar trades through it (`low ≤ L` for a buy, `high ≥ L` for a sell); an untouched limit expires and is re-posted at the next bar close |
| `none` | 0 | 0 | market order at the next open (gross counterfactual) |

The **headline metric is always net**. Gross numbers are reported next to it,
never instead of it.

### 2.1 What the maker model does *not* do (stated, not faked)

* It cannot know **queue position**: a touch is assumed to be a full fill.
* It ignores **partial fills** and the size distribution of resting orders.
* It ignores **adverse selection asymmetry**: in reality a passive order is
  filled mostly when the market moves *against* it. The OHLC rule does produce
  that asymmetry (a passive buy only fills if the price comes down to the
  limit), but the fill size is not modelled.
* It charges the **taker** fee when the market opens already through the limit
  (the order would have crossed the spread).
* Funding, borrow and the exchange's own latency are not part of the fill
  model.

Therefore: the maker scenario is a *lower bound on costs* and an *upper bound
on fill quality*, never a way to make a strategy look good. When maker fills
cannot be modelled honestly the honest answer is to say so — which is why this
model exists in this conservative shape and why the report prints which model
produced the numbers.

---

## 3. The battery at a glance

| # | Test | Statistic | Pass criterion (summary) |
|---|---|---|---|
| 1 | Rolling walk-forward with purge + embargo | per-window OOS Sharpe, aggregate OOS metrics | windows respect the purge gap and the embargo; OOS metrics reported per window and in aggregate |
| 2 | Chronological IS/OOS split | IS vs OOS Sharpe | both legs reported; an IS materially better than OOS is **flagged**, not hidden |
| 3 | Multi-regime stability | per half-year and per vol-tercile metrics | reported (diagnostic, no binary pass) |
| 4 | Fee + slippage simulation | net vs gross metrics, cost total | net reported as headline; maker scenario modelled honestly |
| 5 | Cost sensitivity sweep | net Sharpe at 0.5/1/2/5× cost | sweep reported + break-even multiple |
| 6 | Monte Carlo | distribution of Sharpe / terminal equity / max DD | P(Sharpe ≤ 0) and P(drawdown worse than observed) reported |
| 7 | White-hat battery | 7 diagnostics | see §9 |

The white-hat battery is the part that decides whether the *number* can be
trusted at all: the look-ahead probe (§9.2), the turnover-matched null
(§9.3), the dead-feature audit (§9.4) and the cost-illusion checks
(§9.5–§9.7).

---

## 4. Walk-forward with purge + embargo

**Implementation.** `walk_forward(bars, signal, train_window_bars, test_window_bars,
step_bars, purge_bars=24, embargo_bars=24)`.

Window layout (bar indices, half-open `[start, end)`):

```
test_start_k  = k × step_bars
train_end_k   = test_start_k − purge_bars          ← the purge gap
train_start_k = train_end_k − train_window_bars    (pushed forward by the embargo)
test_end_k    = test_start_k + test_window_bars
```

* **Purge** — the `purge_bars` bars between the end of the training window and
  the start of the test window are excluded from both. The purge must cover the
  strategy's longest label/holding horizon: the model lags its inputs by one
  bar, and the default of **24 bars (≈ 1 day)** is deliberately conservative.
  If the port ever holds positions for more than a day, the purge **must** be
  raised to the holding horizon.
* **Embargo** — the `embargo_bars` bars directly after a test window may not
  enter the training set of a later window. A training window that reaches into
  the embargo zone is pushed forward (and shortened — the window is flagged
  `short_train_window`); a training window that ends *before* the previous test
  window never touches the embargo bars and is left untouched.
* Overlapping test windows are skipped (they would double-count OOS PnL).

**Null hypothesis.** The strategy's edge does not depend on the training
window; the OOS windows are samples of the same distribution as the IS window.
Formally: the per-window OOS Sharpe has no systematic relationship with the
position of the window in time.

**Statistic.** Per window: IS Sharpe/CAGR/max-DD and OOS Sharpe/CAGR/max-DD/
hit-rate/turnover/trades/cost (`is_oos` DataFrame). Aggregate: the metrics of
the concatenated OOS net return series (`summary`), plus
`profitable_window_fraction` (the share of windows with OOS Sharpe > 0) and
`mean_window_sharpe` / `std_window_sharpe`.

**Pass criterion.** (a) Every window satisfies
`test_start − train_end == purge_bars` and `train_end ≤ test_start`
(structural; asserted in `test_purge_and_embargo_boundaries`); (b) the embargo
constraint holds for every consecutive pair of windows; (c) the OOS series
contains returns *only* inside test windows and matches a direct backtest of
each test slice (asserted in `test_walk_forward_oos_matches_direct_run`).

**What a failure means.** A structural failure is a bug in the harness — stop
and fix it before reading any number. A *content* failure (few or no
profitable windows, a negative aggregate OOS Sharpe) means: **no edge
demonstrated in the OOS windows**. It does not mean "tune more"; it means the
edge has to be found elsewhere or not at all.

> The harness does **not** refit the model inside the training window: the
> signal is an input. The training window is reported for information and for
> the purge/embargo geometry. Model selection is the job of the upstream
> workers, and every selection must be judged by this harness.

---

## 5. Chronological IS/OOS split

**Implementation.** `is_oos_split(bars, signal, split_ratio=0.7)` — the first
70% of the bars are in-sample, the rest is out-of-sample. **No shuffling**, ever.

**Null hypothesis.** The in-sample and out-of-sample performance are drawn from
the same distribution (the strategy generalises; it is not fitted to the IS
period).

**Statistic.** `is_sharpe` vs `oos_sharpe`, the ratio `oos_sharpe / is_sharpe`,
and a verdict:

| Verdict | Condition |
|---|---|
| `consistent` | not materially worse |
| `is_materially_better_than_oos` | `is_sharpe > 0` and (`oos_sharpe < 0` or `oos_sharpe < 0.5 × is_sharpe`) |
| `oos_nonpositive` | `is_sharpe > 0` and `oos_sharpe ≤ 0` |

**Pass criterion.** The verdict is `consistent`.

**What a failure means.** The classic overfit signature: the strategy was
fitted to the IS period and does not survive out of sample. Any optimisation
round that produces this verdict is rejected by the reviewer regardless of how
good the IS number looks.

---

## 6. Multi-regime stability

**Implementation.** `regime_stability(bars, returns)` — metrics per calendar
half-year and per realised-volatility tercile (the tercile edges are the
1/3 and 2/3 quantiles of the realised-vol distribution over the sample; a bar
belongs to the tercile of its own realised vol).

**Null hypothesis.** The edge is not concentrated in a single regime (one half
of the year, one volatility third); the strategy's behaviour is stable across
regimes.

**Statistic.** Sharpe, CAGR, max drawdown, hit rate, n_bars per half-year and
per vol tercile; plus `profitable_half_years` / `profitable_regimes`.

**Pass criterion.** Diagnostic — no binary verdict. The rule applied by the
reviewer is: an edge that exists in one regime only is a *regime bet*, and must
be reported as such (with the regime named), not as a general edge.

**What a failure means.** Concentrated edge. Either trade it as a conditional
strategy with the regime stated up front, or discard it.

---

## 7. Cost realism

### 7.1 Fee + slippage simulation

**Null hypothesis.** The strategy's reported edge survives the cost of
actually trading it.

**Statistic.** `returns_gross` and `returns_net` over the same path,
`costs = {total, fee, slippage, funding, mean_per_bar}`, plus the gross and
net metric sets (`metrics_gross`, `metrics`).

**Pass criterion.** The net metrics are reported as the headline; the maker
scenario is only reported if its fill model (§2) is used as documented.

**What a failure means.** If gross Sharpe is positive and net Sharpe is not,
the strategy is a **cost illusion** — it does not exist at executable prices.
This is the single most common way a crypto CTA dies, and the harness makes it
impossible to miss: the two numbers are always printed side by side.

### 7.2 Cost sensitivity sweep

**Implementation.** `cost_sensitivity(...)` runs the backtest at
0.5× / 1× / 2× / 5× the base fee **and** slippage and additionally scans a
0.25× grid from 0 to 20×, refined to 0.01× around the first crossing, to find
the **break-even multiple** at which the net Sharpe crosses zero.

**Null hypothesis.** The net Sharpe is not a knife-edge artefact of the
assumed cost level: it stays positive over a plausible range of costs.

**Statistic.** `sharpe_by_multiple` (net Sharpe per multiple),
`gross_sharpe`, `net_sharpe`, `breakeven_multiple`.

**Pass criterion.** The net Sharpe stays positive at 1× and ideally at 2×; the
break-even multiple should be comfortably above 1 (a break-even multiple of
1.1 means a 10% cost error kills the strategy — that is not a tradeable edge).

**What a failure means.** The edge is smaller than the uncertainty in the cost
estimate. Do not trade it.

---

## 8. Monte Carlo

**Implementation.** `monte_carlo(returns, n_sims=2000, method="block_bootstrap",
block_size=24, seed=0)`. The net return series is resampled in **circular
moving blocks of 24 bars** (1 day), which preserves short-horizon
autocorrelation that an i.i.d. bootstrap destroys. Alternatives: `bootstrap`
(i.i.d.) and `parametric` (Gaussian, same mean/σ). For every path the harness
recomputes the terminal equity, the annualised Sharpe and the maximum
drawdown.

**Null hypothesis.** The observed Sharpe (and the observed drawdown) is what the
strategy produces on *any* ordering of the same return blocks; there is no
path-dependent luck in the sample.

**Statistic.** `p5_sharpe`, `p50_sharpe`, `p95_sharpe`, `prob_positive`
(P[Sharpe > 0]), `prob_sharpe_nonpositive` (P[Sharpe ≤ 0]),
`prob_terminal_above_1` (P[terminal equity > 1]) and
`prob_drawdown_worse_than_observed` (P[a simulated drawdown is deeper than the
observed one]), plus the percentile tables for terminal equity and drawdown.

**Pass criterion.** `prob_sharpe_nonpositive` should be small (≤ 0.05 for a
result that will be traded) and `p5_sharpe` should stay above 0 — the 5% tail
is the number a risk committee will look at. A strategy whose median Sharpe is
positive but whose 5th percentile is deeply negative is a strategy that will
be shut out.

**What a failure means.** The result is luck or a path artefact, not an edge.
The same seed always reproduces the same numbers (asserted in
`test_monte_carlo_reproducible`).

---

## 9. White-hat battery

`white_hat_tests(bars, signal, ...)` returns a list of entries with
`{'name', 'statistic', 'null_hypothesis', 'passes', 'detail'}`. All stochastic
parts take the explicit `seed`.

### 9.1 `shift_forward` — the signal is used one bar late

*Convention:* `sig_shift[t] = sig[t − shift_bars]` (pandas `shift(+k)`).

**Null hypothesis.** A signal with no look-ahead and a real bar-level edge
loses that edge when it is applied one bar late; an edge that survives the
delay is not about timing at all.

**Statistic.** `baseline_sharpe`, `shifted_sharpe`, `delta`.

**Pass criterion.** `shifted_sharpe < baseline_sharpe`.

**What a failure means.** The edge is insensitive to bar alignment. Either the
"edge" is a slow structural drift, or the signal carries information that was
not available when it was supposed to be. Investigate before trading.

### 9.2 `shift_backward` — injecting look-ahead relative to the model

*Convention:* `sig_shift[t] = sig[t + L]` with **L = `signal_lag_bars` + 1**
(pandas `shift(−L)`).

**Why the offset is `signal_lag_bars + 1`.** The harness trades `target[i-1]`
at `open[i]`, i.e. it adds one bar of conservatism of its own on top of the
model's lag. If the delivered signal already carries `signal_lag_bars` bars
of lag, then `out[t] = sig[t + L]` reflects the data through the close of bar
`t + L − 1 − signal_lag_bars`, and it is executed at `open[i]`:

| L | information used at the fill | verdict |
|---|---|---|
| `signal_lag_bars` | through the close of bar `i-1` | **honest** — this is the live-trading timing |
| `signal_lag_bars + 1` | through the close of bar `i` | **look-ahead** — the close of bar `i` is after the fill |

So `L = signal_lag_bars + 1` is the *smallest* look-ahead injection, and
`L = signal_lag_bars` is the last honest offset. Probing with
`L = signal_lag_bars` measures the harness's extra conservatism, not
look-ahead, and any "improvement" it produces is a **false positive** — this
was a real defect (see §14.1).

**Null hypothesis.** A signal whose features are free of look-ahead does not
profit from information it could not have had: injecting `L` bars of future
information destroys the edge (or at least does not improve it).

**Statistic.** `baseline_sharpe`, `shifted_sharpe`, `delta`, `shift_bars`,
`signal_lag_bars`, `look_ahead_probe_offset_bars` (= `signal_lag_bars + 1`).

**Pass criterion.** `shifted_sharpe < baseline_sharpe`; in particular the
strategy must **not** still be profitable. A probe that injects zero bars of
look-ahead is vacuous and cannot fail (it reports `skipped`).

**What a failure means.** "Still profitable after the look-ahead injection →
look-ahead in the feature layer suspected." This is the signature of a
**centred** feature (a centred moving average, a centred z-score, a
full-sample standardisation): such a feature contains the future at *every*
alignment, so the strategy survives any shift. A look-ahead baked into the
features cannot be removed by the harness; the feature layer must be fixed.

> Honest limitations of the shift tests:
> * they detect *feature-level* look-ahead (the kind that survives
>   misalignment); they cannot detect a signal that peeks exactly one bar
>   ahead, because such a signal is perfectly aligned with the harness and
>   looks like a very good strategy. That is what the feature permutation
>   test (§9.4) and the upstream fidelity audit are for;
> * they are only meaningful for signals whose content is *tied to a target
>   bar*. For a pure momentum signal (`sig[t] = sign(ret[t-1])`) the probe
>   aligns the forecast with the bar it was computed from and produces an
>   artificial oracle — the verdict then means "the signal is a one-step
>   forecast", not "the features peek".

### 9.3 `sign_flip` — turnover-matched null

**Null hypothesis.** The strategy's directional edge is indistinguishable from
a null that keeps the baseline's run-length structure — and therefore its
trading frequency and its turnover — but randomises the direction of each run.

**Why the null must be turnover-matched.** A per-bar sign flip is *not* a
valid null for a low-turnover strategy: it flips ~50% of the bars instead of
the baseline's few percent, so the null pays an order of magnitude more
costs. The comparison then measures the **cost difference**, not directional
skill, and it hands out a spurious p-value. Measured on the real port
(BTCUSDT, 63 652 bars, the real model):

| null | mean turnover | net Sharpe mean | gross Sharpe mean | empirical p |
|---|---|---|---|---|
| per-bar flip (invalid) | 0.149 (17× the baseline) | −11.13 | +0.008 | 0.0196 ← spurious |
| run-preserving (used) | 0.0059 (0.67× the baseline) | −0.44 | +0.004 | 0.196 ← honest |

The per-bar null "certified" a strategy with no edge; the matched null shows
the edge is not significant.

**How the null is generated.** Each maximal run of equal `side` values is
flipped with probability 0.5 (`_flip_runs`). The number of sign changes, the
run lengths and hence the turnover of the baseline are preserved.

**Statistic.** `baseline_sharpe` (the **gross** Sharpe — the verdict
statistic), `null_mean_sharpe`, `null_p95_sharpe`, `null_std_sharpe`,
`empirical_p_value`, `n_draws`, `null_model`; plus the net comparison
(`baseline_net_sharpe`, `null_net_mean_sharpe`, `null_net_p95_sharpe`,
`empirical_p_value_net`) and the turnover evidence (`baseline_turnover`,
`null_mean_turnover`, `null_turnover_ratio`); plus the per-bar flip as a
separate diagnostic (`per_bar_flip_diagnostic`).

**Pass criterion.** The baseline **gross** Sharpe must exceed the matched
null's 95th percentile **and** the empirical p-value must be ≤ 0.05. The gross
comparison is used because the matched null pays the same costs as the
baseline, so the gross Sharpe isolates the directional edge from the cost
effect.

**What a failure means.** The direction of the signal carries no information
beyond what its magnitude (`conf`) says. The turnover is reported next to the
verdict so a reader can check that the comparison was fair.

### 9.4 `feature_permutation` — dead weight

**Null hypothesis.** Every input feature carries information: permuting it
changes the strategy metric. Features whose permutation changes nothing are
dead weight (they cost compute and buy nothing).

**Statistic.** Per feature: `sharpe_gross`, `sharpe_net`, `sharpe_drop` (the
**gross** drop = the information effect), `sharpe_drop_net`, `avg_turnover`,
`turnover_change`, `dead`. Aggregated: `n_features_tested`,
`n_dead_features` (a feature is dead when `|sharpe_drop| ≤ 0.02`),
`baseline_gross_sharpe`, `baseline_avg_turnover`, `most_influential`,
`least_influential`.

**Why the gross drop is the verdict statistic.** Permuting a feature usually
makes the signal flip more often: the permutation changes the *turnover*, and
the turnover changes both the costs and the compounding path. The net Sharpe
of a permuted run is therefore contaminated by a cost effect that has nothing
to do with the feature's information content — measured on the real port,
permuting `f44` moves the turnover from 0.0089 to 0.0499 (5.6×) and the net
Sharpe drops by 3.09 while the gross drop is only 0.106. The gross drop
isolates the information; the net drop and the turnover change are reported
next to it so a reader can see the difference.

**Pass criterion.** `n_dead_features == 0`.

**How it is run.** The harness needs to *recompute* the signal after shuffling
a feature, which requires the model. Two supported inputs:

* `feature_model=callable(features) -> DataFrame(side, conf)` — the features
  worker (or the CLI) passes a callable that re-evaluates the parsed tree
  ensemble on the (permuted) feature frame and re-assembles the TDX head
  (including its `REF(x,1)` lag). The harness shuffles one column of the
  feature frame and re-evaluates the model. `NaN`s are permuted *within* the
  valid entries, so the warm-up pattern is preserved.
* `feature_signals=DataFrame` — one ablation signal per column (the strategy
  driven by that feature alone); the harness shuffles that column and re-runs.

`feature_columns=[...]` selects exactly which columns are permuted. It must
be the model's *inputs* (`f0..f59` for the yukaCTA port): permuting a derived
column that the model never reads (e.g. `tssum`, `ready`) would flag it as
dead weight for no reason.

**Wiring in the CLI.** `tools/run_backtest.py` builds the callable from the
ported model: it re-runs `yuka.trees.evaluate_trees(spec, features)` and
`yuka.signal_builder.assemble_head(...)` on the permuted frame — exactly the
path `yuka.signal_builder.build_signal` takes — and passes
`feature_columns = f0..f59`. Use `--skip-feature-permutation` to skip it (each
permutation re-evaluates 943 + 423 trees over the whole sample, so the test
costs minutes on a long history) and `--max-permutation-features N` to
restrict it to the first N inputs.

**When neither input is available the test reports `skipped`** with the
reason. It does **not** permute columns the backtest never consumes and call
the result "no dead features" — that would be a fake pass. The skipped state
is visible in the report (`white_hat.tests[i].statistic.status`).

**What a failure means.** Dead features (remove them) or, worse, a feature
whose permutation *improves* the result — the model is using it in the wrong
direction.

### 9.5 `turnover_sanity` — is it a flip machine?

**Null hypothesis.** The strategy does not re-trade the whole book on every bar;
a per-bar flip machine is a cost illusion, not an edge.

**Statistic.** `avg_turnover_per_bar` (mean traded notional as a fraction of
the book per bar), `p99_turnover_per_bar`, `turnover_per_year`, `n_trades`.

**Pass criterion.** `avg_turnover_per_bar ≤ 0.5` (`TURNOVER_SANITY_MAX`).

**What a failure means.** The gross edge is smaller than the cost of
harvesting it. Check the net Sharpe before anything else.

### 9.6 `signal_persistence` — is the signal flipping noise?

**Null hypothesis.** The side is persistent: it does not flip on more than half
of the bars.

**Statistic.** `flip_fraction`, `n_runs`, `mean_run_length`,
`median_run_length`, `max_run_length`.

**Pass criterion.** `flip_fraction ≤ 0.5` (`FLIP_FRACTION_MAX`).

**What a failure means.** Excessive flipping → cost death. Combine with §9.5:
if both fail, the strategy has no chance regardless of its gross Sharpe.

### 9.7 `exposure_concentration` — where does the money sit?

**Null hypothesis.** The exposure is spread over the clock and the week; a
single hour or weekday carrying most of the exposure means the result is a
regime artefact.

**Statistic.** `max_hour_exposure_share`, `max_weekday_exposure_share`, the
full `exposure_by_hour` and `exposure_by_weekday` tables (mean absolute
position per UTC hour / weekday).

**Pass criterion.** Both shares ≤ 0.5 (`EXPOSURE_CONCENTRATION_MAX`).

**What a failure means.** The "edge" is really a bet on one hour of the day (or
one weekday). That is allowed — but it must be stated as the strategy, and the
sample must contain enough of that regime for the OOS numbers to mean
anything.

---

## 10. Metrics

`compute_metrics(returns, equity=None, periods_per_year=365*24, turnover=None,
positions=None)` returns exactly the keys `total_return`, `cagr`, `ann_vol`,
`sharpe`, `sortino`, `max_drawdown`, `calmar`, `hit_rate`, `profit_factor`,
`avg_turnover`, `n_bars`, `exposure`.

Conventions (deliberate, because silent conventions are how harnesses lie):

* `total_return` and `cagr` are computed from the **return series**; the
  optional `equity` argument is used for the drawdown path only, so the first
  bar is never dropped.
* `max_drawdown` is non-positive and includes the account's starting value
  (1.0) in the running peak — a loss on the very first bar is visible.
* Zero (or numerically degenerate) volatility → `sharpe = 0.0`, not `inf`. A
  constant return series has a standard deviation of ~1e-19 rather than 0, and
  is treated as zero-volatility.
* `hit_rate` is over **non-zero** bars only.
* `profit_factor = gains / |losses|`; `+inf` when there are no losses and
  positive gains, `NaN` when there are no losses and no gains.
* `avg_turnover` and `exposure` are `NaN` when the caller does not supply the
  turnover / position series (`run_backtest` does).
* `NaN` means "undefined" and is written as `null` in the JSON report.

---

## 11. Determinism

Every stochastic test takes an explicit `seed` (CLI default `--seed 0`):

| Test | Seed usage |
|---|---|
| Monte Carlo | `numpy.random.default_rng(seed)` → identical arrays for identical seeds |
| Sign flip | the same generator: one run-preserving (turnover-matched) draw and one per-bar diagnostic draw per iteration |
| Feature permutation | the same generator, one permutation per feature (the `NaN` pattern is preserved) |

`test_monte_carlo_reproducible` asserts that the same seed reproduces the run
exactly and that different seeds differ.

---

## 12. Running it

```bash
# end-to-end (uses synthetic data + synthetic signal until the data/signal
# workers land; the report states which source was used)
python tools/run_backtest.py --symbol BTCUSDT

# with real data and the real (REF-lagged) model
YUKA_DATA_DIR=/path/to/data python tools/run_backtest.py --symbol BTCUSDT \
    --fee-bps 5 --slippage-bps 2 --target-vol 0.10 --n-sims 2000 \
    --signal-lag-bars 1

python tools/run_backtest.py --symbol BTCUSDT --skip-monte-carlo --out reports/x.json
```

| flag | default | meaning |
|---|---|---|
| `--symbol` | `BTCUSDT` | instrument to validate |
| `--data-dir` | `$YUKA_DATA_DIR` or `<repo>/data` | bar files (`<symbol>_1h.parquet` or `<symbol>/1h.parquet`) |
| `--spec` | `<repo>/spec/yuka_model.json` | parsed model spec (signal + feature model) |
| `--signal-lag-bars` | `0` | bars of lag the delivered signal already carries (**1** for the yukaCTA port) |
| `--fee-bps` / `--slippage-bps` | `5` / `2` | taker cost model |
| `--target-vol` / `--vol-window` | `0.10` / `720` | vol-target sizing |
| `--cost-model` | `taker` | `taker` / `maker` / `none` |
| `--n-sims` / `--mc-method` / `--mc-block` | `2000` / `block_bootstrap` / `24` | Monte Carlo |
| `--n-sign-flips` | `50` | draws for the turnover-matched null |
| `--skip-feature-permutation` | off | skip the (slow) per-feature model re-evaluation |
| `--max-permutation-features` | `0` (all) | permute only the first N model inputs |
| `--skip-monte-carlo` | off | skip the Monte-Carlo block |
| `--seed` | `0` | seed for every stochastic test |

The signal is taken from, in order: a signal file in the data directory, then
the ported model (`yuka.signal_builder.build_signal`), then a **clearly
labelled synthetic** momentum signal. `meta.signal_source` and
`meta.data_source` always say which one was used.

The report is written to `reports/<symbol>_backtest.json` with the sections
`meta`, `data`, `backtest`, `walk_forward`, `is_oos`, `regimes`,
`cost_sensitivity`, `monte_carlo`, `white_hat` and `round_record`.

`round_record` follows the shared Credal schema (`docs/PLAN.md`): `metrics`
(`gross_sharpe`, `net_sharpe`, `max_drawdown`, `turnover`, `n_trades`,
`hit_rate`, `cagr`), `costs` (`fee_bps`, `slippage_bps`, `base_cost_multiple`,
`cost_sensitivity` keyed `"0.5"/"1.0"/"2.0"/"5.0"`), `windows`, `dataset` and
`sub_window_profit_fraction`.

The self-checking test suite:

```bash
python src/yuka/test_backtest.py      # 24 checks, plain asserts
```

---

## 13. Decision rule

A candidate strategy is reported as **an edge** only if **all** of the
following hold, and the report says so explicitly:

1. net (after stated costs) Sharpe > 0 on the **OOS** legs of the walk-forward,
   and the aggregate OOS Sharpe is positive;
2. the chronological IS/OOS verdict is `consistent`;
3. the net Sharpe survives the 2× cost multiple (break-even multiple ≫ 1);
4. `prob_sharpe_nonpositive` is small and `p5_sharpe > 0`;
5. the sign-flip test passes against the **turnover-matched** null (the
   direction carries information beyond what a randomisation of the same
   trading pattern achieves);
6. the shift tests pass (no look-ahead signature) and the turnover / persistence
   sanity tests pass;
7. the edge is not confined to a single half-year / volatility regime (or the
   regime is stated as part of the strategy);
8. the feature-permutation test reports no dead weight (or the dead features
   are named and the strategy is re-fitted without them).

Otherwise the honest output is **"no edge demonstrated, and here is the
evidence"** — which is a successful outcome of the harness, not a failure.

---

## 14. Known limitations (read before trusting a number)

1. **The harness measures, it does not select.** No model is refitted inside
   the walk-forward training window; the purge/embargo geometry is what the
   training window is used for here.
2. **The maker fill model is OHLC-only** (§2.1): no queue position, no partial
   fills, no latency.
3. **Equal risk contribution assumes uncorrelated instruments**; the panel
   does not model correlations.
4. **The white-hat battery cannot prove the absence of look-ahead**; it can
   only detect the signatures it looks for. A one-bar-ahead peek is aligned
   with the harness and looks like an excellent strategy — that is what the
   upstream fidelity audit and the feature permutation test are for.
5. **The purge default (24 bars) assumes a short holding horizon.** Raise it
   to the strategy's real holding horizon, otherwise the training and test
   windows leak into each other.
6. **Funding must be supplied by the caller** as a per-bar rate; the default
   is zero, which flatters long-perp strategies in a positive-funding regime.
7. **Sharpe annualisation** uses `sqrt(365×24)` for 1h crypto bars and assumes
   roughly IID returns; the block bootstrap (§8) is what handles the
   autocorrelation in the *distribution*.
8. **Taxes, borrow, liquidation and exchange-specific rules** are out of scope.
9. **The shift probes are only meaningful for signals tied to a target bar**
   (§9.2). For a pure one-step momentum signal the look-ahead probe aligns
   the forecast with the bar it was computed from and produces an artificial
   oracle; the verdict then describes the signal's construction, not the
   feature layer's honesty.

---

## 15. Defects found and fixed (audit trail)

### 15.1 `shift_backward` reported look-ahead where there was none

**Found by:** the captain, running the harness against the real model on real
BTCUSDT data (63 652 bars, 2019-09-08 → 2026-12-12).

**Symptom.** `baseline net Sharpe −0.028`, `shift_backward +0.048` → the test
concluded "look-ahead in the feature layer suspected".

**Cause.** The probe used `L = 1` bar (`out[t] = sig[t+1]`). For a signal
that already carries the model's `REF(x,1)` lag, `L = 1` is the *honest*
live-trading timing (act at the next open on the last closed bar) and not
look-ahead at all. The probe therefore measured the harness's own extra bar
of conservatism, and the resulting Sharpe *improvement* was misread as
evidence of a peeking feature layer.

**Evidence.** With `out[t] = sig[t + k]` on the same data and model:

| k | net Sharpe | gross Sharpe | meaning |
|---|---|---|---|
| 0 | −0.028 | +0.640 | baseline (2 bars stale) |
| 1 | +0.048 | +0.717 | honest live timing — **not** look-ahead |
| 2 | −0.462 | +0.207 | **true look-ahead** (1 bar of future information) |
| 3 | −0.518 | +0.151 | true look-ahead |

A genuine look-ahead injection *destroys* this strategy: it has no peeking
feature layer.

**Fix.** `signal_lag_bars` (default 0, **1** for the yukaCTA port) declares
how many bars of lag the delivered signal carries; the probe now injects
`signal_lag_bars + 1` bars of look-ahead. The parameter is informational: the
execution timing is unchanged (`target[i-1]` filled at `open[i]`). With the
fix the probe injects 2 bars, the Sharpe falls to −0.458, and the test
correctly reports **no look-ahead**.

### 15.2 The `sign_flip` null was not turnover-matched

**Symptom.** `empirical p-value = 0.0196` for a strategy with no edge.

**Cause.** The null flipped the sign of every bar independently, so the null
signal flipped on ~50% of the bars instead of the baseline's 2.3%. The null
therefore paid 17× the baseline's turnover and 17× the costs, and the
comparison measured the cost difference rather than directional skill.

**Evidence.** The per-bar null has a mean turnover of 0.149 (17× the
baseline's 0.0089) and a mean net Sharpe of −11.13; the run-preserving null
has a mean turnover of 0.0059 and a mean net Sharpe of −0.44. Against the
matched null the edge is **not** significant (p ≈ 0.14–0.20) while the
unmatched null produced the spurious p = 0.0196.

**Fix.** The null now flips the sign of random *runs* of the baseline signal
(turnover-matched), the verdict is taken on the **gross** Sharpe (the matched
null pays the same costs, so gross isolates the directional edge), and the
per-bar flip is kept as a labelled diagnostic only.
