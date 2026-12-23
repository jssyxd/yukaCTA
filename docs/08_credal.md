# 08 — The Credal Transformer as our anti-overfitting review layer

> **Scope of this document.** What the paper actually proposes, how much of it is
> reproducible offline, what we substituted for the parts that are not, and the
> precise reasoning (and limitation) of every check in `src/yuka/credal.py`.
>
> **Deliverables:** `src/yuka/credal.py` (reviewer) · `tools/review_round.py` (CLI) ·
> `spec/credal_review_contract.md` (input + output contract) ·
> `spec/examples/{honest,overfit,insufficient_evidence}.json` ·
> `src/yuka/test_credal.py` (38 self-checking tests).

---

## 1. What the paper says (read, not assumed)

**Paper:** *Credal Transformer: A Principled Approach for Quantifying and Mitigating
Hallucinations in Large Language Models* — Shihao Ji, Zihui Song, Jiajie Huang.
**arXiv:2510.12137v1 [cs.CL], 14 Oct 2025.** Accepted at the *NeurIPS 2025 Workshop:
Reliable ML from Unreliable Data*. Fetched 2026-12-13 from
<https://arxiv.org/abs/2510.12137> and <https://arxiv.org/pdf/2510.12137>
(PDF text extracted with `pdftotext -layout`).

### 1.1 The argument

The paper's thesis is architectural: hallucination is not only a data problem but a
property of the Transformer itself. Its opening claim, from the abstract:

> "We posit that a fundamental cause lies within the Transformer architecture itself,
> specifically in the Softmax function of the attention mechanism. We argue that
> Softmax induces **Artificial Certainty** by collapsing latent, potentially ambiguous
> attention scores into a single normalized probability distribution. This process,
> which discards information about model uncertainty at each layer, propagates and
> amplifies, leading to overconfident predictions on fabricated content."

The remedy is to replace Softmax attention with a **Credal Attention Mechanism (CAM)**:

> "Grounded in evidential theory, CAM does not produce a single attention vector but a
> **credal set**, a convex set of distributions. The size of this set serves as a
> direct, differentiable measure of the model's epistemic uncertainty."

And the mechanism for making that tractable is Evidential Deep Learning (Sensoy et al.,
2018): attention scores are re-read as evidence masses for a Dirichlet.

### 1.2 The definitions that matter (quoted from §3, Methods)

Standard attention (their Eq. 1):

> "ai = Softmax(si) where aij = exp(sij) / Σ_{k=1..L} exp(sik)"
> "This forces the model to make a definitive choice, even when the scores are ambiguous."

CAM (their Eqs. 2–4):

> "In CAM, we re-conceptualize these attention scores as evidence. Specifically, we use
> a non-negative function (e.g., an exponential) to convert the raw scores sij into
> evidence eij = exp(sij). This evidence is then used to parameterize a Dirichlet
> distribution, which is the conjugate prior for the categorical distribution. The
> concentration parameters αij of the Dirichlet distribution for the i-th query are set
> as: **αij = eij + 1**."
>
> "This formulation models a distribution over all possible attention distributions
> Dir(pi | αi). A high amount of evidence for a particular target leads to a large
> posterior, resulting in a Dirichlet distribution sharply peaked around a specific
> probability vector. This effectively recovers the standard attention mechanism when
> confidence is high. Conversely, when the evidence is low or conflicting across all
> targets, the concentration parameters are small, and the resulting Dirichlet
> distribution is diffuse. **This entire set of distributions is the credal set.**"
>
> "For computational tractability, we do not sample from this distribution. Instead, we
> use the expected value of the Dirichlet distribution as the final attention weights
> âij = E[pij] = αij / α_i0, where α_i0 = Σ_{k=1..L} αik. Crucially, the total
> uncertainty (also called **vacuity**) of this distribution can be directly and
> differentiably calculated as the lack of total evidence: **Ui = L / α_i0**, where L is
> the sequence length."

### 1.3 What was demonstrated

* **OOD detection** (§4.1): a classifier trained only on in-distribution synthetic
  sequences; average final-layer uncertainty was **0.0415 (ID)**, **0.1378 (OOD)**,
  **0.1953 (nonsense)** — the uncertainty signal separates the three.
* **Ambiguity quantification** (§4.2): larger credal sets on inherently ambiguous
  inputs, where a standard Transformer is "forced to make a single, often arbitrary,
  choice".
* **Abstention** (§4.2): on question-answering data containing unanswerable questions,
  the Credal Transformer "can significantly reduce these confident errors" by
  "abstaining from prediction when it lacks sufficient evidence".
* **Cost** (§4.3): identical GFLOPs, **+4.4 % inference**, **+11.6 % training-step**
  overhead.

### 1.4 The paper's own limitations (§6)

> "our empirical validation has primarily focused on discriminative tasks … The
> effectiveness of our approach in open-ended, long-form generative tasks … is yet to be
> fully explored."
>
> "in our current framework, the uncertainty signal Ui is mainly used as an observable
> metric for decision-making at the output layer."
>
> "the scalability of this approach to extremely large models (e.g., 100B+ parameters)
> under distributed training settings needs further investigation".

---

## 2. What is (and is not) reproducible offline

### 2.1 The honest answer

**The paper's mechanism is not reproducible here, and we did not pretend otherwise.**
Concretely:

| What the paper needs | Available offline? |
|---|---|
| A trained Credal Transformer checkpoint | **No.** The paper releases no weights and no code link; the only artifacts on arXiv are the PDF (39 pages, 5 numbered) and the abstract page. |
| CAM inside attention (per-layer, per-head vacuity `Ui = L/αi0`) | **No.** It is a property of a trained network's internals, not of a record of numbers. |
| Evidence masses `eij` per attention target | **No.** These are attention logits of a model we do not have. |
| The *statistical idea* — a set of plausible values instead of one, with the set's width as the uncertainty signal, and abstention when the set is too wide | **Yes.** This is a paradigm, and it is implementable with a statistics library and a record of numbers. |

**And the domain does not match.** The paper is about *LLM hallucination* — a language
model confidently asserting falsehoods. Our problem is *quantitative overfitting*: a
search procedure confidently asserting a Sharpe that selection artefacts alone
explain. The failure modes rhyme (confident claim from insufficient evidence), but the
paper contains **no** multiple-testing correction, **no** purged cross-validation,
**no** cost model, and **no** notion of a financial backtest. Anyone claiming to
"implement the Credal Transformer" for a trading backtest without saying what was
substituted is doing exactly the hallucination the paper warns about. So this document
says precisely what was substituted.

### 2.2 The mapping we actually implemented

| Paper component | Our offline analogue | Status |
|---|---|---|
| Credal set = convex set of attention distributions | **Credal set of the true Sharpe**: the union of intervals obtained over an ambiguity set of inferential choices (confidence level 90 %/95 %, with/without selection-bias subtraction). Reported as `S_worst` … `S_best`. | **implemented** (binding) |
| Dirichlet parameterisation of the categorical | **Beta/Dirichlet prior over {win, loss}** with an *imprecise* prior set {(0.5,0.5), (1,1), (2,2)}; the credal set is the union of the credible intervals. Beta is the 2-category Dirichlet — the paper's parameterisation, restricted to two outcomes. | **implemented** (`credal_win_rate`, advisory) |
| Vacuity `Ui = L/αi0` (how much evidence is missing) | **Evidence gaps**: which of the required statistics the record failed to supply. A record with many gaps has high vacuity. | **implemented** (proxy) |
| Abstention on unanswerable questions | **Abstention on records without evidence**: verdict `insufficient_evidence`, `blocking_reasons` cleared ("abstention is not an accusation"). | **implemented** |
| Attention scores re-read as evidence | Per-bar OOS observations (returns) re-read as evidence about the Sharpe's mean and variance. | **substituted** |
| Uncertainty modulates the model's behaviour | The verdict gates the optimisation loop: a rejected round does not enter the champion set, and its trials stay counted in the next round's hypothesis budget. | **substituted** (the gate is the loop, not a decoder) |
| Trained CAM checkpoint | Not needed — we never run a transformer. | n/a |

The one thing we could not carry over is the *differentiability* and the *per-layer*
granularity. Our reviewer is a **post-hoc auditor of a record**, not a component of the
model being audited. That is a real limitation, stated again in §6.

---

## 3. The checks: reasoning, thresholds, and limits

Twelve checks run per record (v0.2.1 added advisory `feature_drift`). Each returns a
statistic, a null hypothesis, a verdict (`pass`/`warn`/`fail`/`insufficient`), and —
non-negotiably — an explicit statement of what it does **not** prove. The binary
Beta/Dirichlet win-rate check also reports the paper-Eq.4 vacuity analogue
`2/(a+b)`; see `spec/wave3/credal_review_v2.md` for the D3 mapping. The wording of each is in the code and echoed in the
verdict JSON, so a reader never has to guess the scope of a green tick.

### 3.1 `deflated_sharpe` — multiple testing

*Null hypothesis:* the reported edge is what pure noise, selected as the best of
`N_eff` trials, would produce.

*Statistic.* Bailey & López de Prado (2014): the expected maximum Sharpe of `N` noise
trials is

```
E[max SR] ≈ σ_SR · [ (1−γ)·Z⁻¹(1−1/N) + γ·Z⁻¹(1−1/(N·e)) ],   γ = 0.5772
```

with `σ_SR` the dispersion of the per-trial Sharpes (from `trial_sharpes` /
`trial_sharpe_std_annual`; **fallback: the estimator's own standard error**, which is
deliberately conservative). The deflated Sharpe is then
`Φ((SR − E[max SR]) / SE(SR))` with `SE` from the Mertens/Lo correction
`√((1 − γ₃·SR + γ₄/4·SR²)/T)`. A **Bonferroni floor** `min(1, N_eff · p_raw)` is
combined with it, and `adjusted_p_value = max(1 − DSR, p_bonferroni)`.

*Effective hypotheses.* `N_eff = max(n_trials, n_expr × (1+n_thr) × max(1,n_rounds))`.
The second term is a lower bound on the search space implied by the record's own
metadata, so **under-reporting `n_trials` cannot shrink the deflation**. This is
deliberately adversarial towards the producer: the record's `hypothesis_search` block
is the one part of the record most likely to be understated.

*Proves:* selection bias alone is unlikely to explain the reported Sharpe.
*Does not prove:* that the edge is causal, that it persists, or that undeclared trials
do not exist. `N_eff` is exactly as honest as the search log.

### 3.2 `credal_sharpe_bounds` — the credal set on the Sharpe

*Null hypothesis:* 0 lies in the credal set of true Sharpes consistent with the
evidence (equivalently `S_worst ≤ 0`).

The credal set is the union of intervals over the ambiguity set:

```
lower candidates = { SR − E[max SR] − z₉₅·SE,  SR − E[max SR] − z₉₀·SE,  SR − z₉₅·SE }
upper candidates = { SR + z₉₅·SE,  SR + E[max SR] }
```

`S_worst = min(lower candidates)`, `S_best = max(upper candidates)`. The lower
endpoint is the **named** quantity `S_worst` (`credal_sharpe_lower_name` in the output)
and it — never the point estimate — drives the verdict.

*Proves:* every distribution of the true Sharpe consistent with the observed moments,
the sample size and the selection bias still implies a positive worst case.
*Does not prove:* anything about model risk, execution drift, or biases absent from the
record. `S_worst` is a heuristic worst case over a small, declared ambiguity set — it
is **not** a rigorous lower confidence limit, and it is not a Kanai-style credal
interval (see §4).

### 3.3 `credal_win_rate` — the Dirichlet/Beta analogue (advisory)

*Null hypothesis:* the win rate is ≤ 0.5 for every Beta prior in the ambiguity set.

The two-category Dirichlet of the paper becomes a Beta prior over {win, loss}; the
prior itself is imprecise ({(0.5,0.5) Jeffreys, (1,1) uniform, (2,2)}); the credal set
is the union of the equal-tailed 95 % credible intervals of the Beta posteriors
`Beta(a₀+w, b₀+n−w)`. Implemented with a stdlib-only regularised incomplete beta
function (Lentz continued fraction) and a bisection inverse — no SciPy, so the module
has no third-party dependency and stays deterministic.

*Proves:* the **sign** of the edge survives prior imprecision.
*Does not prove:* the *size* of the edge, or why the wins occur. A 90 % win rate can
coexist with a Sharpe that collapses to zero after costs.

It is marked `advisory: true`: it never blocks and never creates an evidence gap
(so a record that simply does not report a win count is not penalised), but an
advisory warning downgrades `accept` to `accept_with_caution`.

### 3.4 `sample_size_adequacy` — is the claim even detectable?

*Null hypothesis:* with this OOS length, the claimed Sharpe is statistically
indistinguishable from 0 at 5 % significance / 80 % power.

Reported: the **minimum detectable Sharpe** `MDS = (z_{0.975} + z_{0.80}) · SE`,
the t-statistic of the Sharpe against zero, and the number of bars needed for the
claimed Sharpe to reach 80 % power.

This check is where the project gets its most uncomfortable number — see §5.

### 3.5 `purged_embargo_integrity` — timestamps, not flags

*Null hypothesis:* the IS and OOS windows overlap within the declared purge +
embargo horizon.

The reviewer recomputes the gap between `is_period.end` and `oos_period.start` **in
bars** (from the timestamps and the bar size) and compares it with
`purge_horizon_bars + embargo_horizon_bars`. The record's own `purge_applied` flag is
recorded as a *claim* and ignored for the decision. It also cross-checks the declared
`n_bars_oos` against the number of bars implied by the OOS timestamps (a >20 %
discrepancy is a warning: the record's bar count and its dates disagree).

*Proves:* no boundary leakage at the declared horizons.
*Does not prove:* that the declared horizon is long enough for the label length (a
modelling choice), nor that *features* — not just labels — avoid the boundary.

### 3.6 `cost_sensitivity` — gross vs net

*Null hypothesis:* the net edge is zero or negative at a modest multiple of the
declared base costs.

From the record's cost ladder the reviewer interpolates the **break-even multiple**
(the cost multiple at which the net Sharpe crosses zero) and computes the
gross→net Sharpe drop fraction. `fail` if the base net Sharpe ≤ 0, if break-even is
below 1×, or if the gross→net drop exceeds 80 %; `warn` if break-even is below 2× or
the drop exceeds 50 %.

*Proves:* the edge survives (or does not) the declared cost model.
*Does not prove:* that the declared costs are realistic. Fee schedules, slippage and
market impact are the producer's model, not the reviewer's; a reviewer can only
detect the *collapse*, never certify the *fee*.

### 3.7 `stability` — is it one lucky regime?

*Null hypothesis:* the strategy is profitable only in a minority of sub-windows.

Fraction of sub-windows (declared `subwindows`, or eight equal slices of
`oos_returns`) with positive net return. `pass` ≥ 0.67, `warn` ≥ 0.50, else `fail`.
The contract asks for half-year and vol-regime slices; the example records use
half-years.

*Proves:* the result is not one lucky regime.
*Does not prove:* independence of the sub-windows — they are slices of one sample, so a
strategy can be perfectly stable *and* overfit to the whole period.

### 3.8 `look_ahead_red_flags` — the signal layer

*Null hypothesis:* the observed turnover/behaviour is inconsistent with the declared
signal lag and change rate.

Cross-checks: `signal_lag_bars = 0` with execution at `close`/`vwap` is same-bar
execution (fail); `turnover_per_bar > 1.0` means the whole portfolio is replaced more
than once per bar (fail); `turnover_per_bar > 2 × signal_change_rate_per_bar` means
the observed trading is faster than the declared signal can legally change (fail);
turnover reported without a change rate is a warning.

*Proves:* the declared lag, execution price and turnover are mutually consistent.
*Does not prove:* the absence of look-ahead *inside* feature construction — a
scaler that uses the whole sample's mean, or a threshold fitted on the OOS window,
leaves no turnover signature. This check catches sloppiness, not malice.

### 3.9 `regime_transfer` — non-stationarity

*Null hypothesis:* the OOS regime statistics are shifted beyond tolerance relative to
IS.

Per regime (matched by name between `is_regime_stats` and `oos_regime_stats`): the
volatility ratio OOS/IS must stay inside [0.60, 1.67] (warn) / [0.40, 2.50] (fail),
and the mean shift is tested with `z = |m_oos − m_is| / √(v_is²/n_is + v_oos²/n_oos)`
(warn > 2.5, fail > 3.5).

*Proves:* the IS fit is not obviously regime-specific.
*Does not prove:* transfer to a regime that appears in neither window. **The biggest
uncovered risk in this project — Chinese-futures-trained model on crypto — is not
addressed by this check**, because it compares IS with OOS *within* the crypto sample.
A separate "origination-domain" check would be needed (e.g. re-fit on crypto IS and
compare the factor's sign correlation with the futures-sourced factor).

### 3.10 `data_snooping_reuse` — the quiet leak

*Null hypothesis:* the same bars were reused for selection across rounds without the
reuse being counted in the hypothesis budget.

`selection_used_oos = true` ⇒ automatic reject. Cross-round reuse with ≥2 rounds ⇒
warning (and the reuse is priced into `N_eff`).

*Proves:* only what the record declares.
*Does not prove:* undeclared reuse — undetectable from a JSON record. This is why
`N_eff` prices the *declared* search rather than trusting it.

### 3.11 `hyperparameter_load` — the 60 hand-derived features

*Null hypothesis:* the number of hand-selected features and thresholds is too large
relative to the OOS sample.

OOS bars per tuned knob = `n_bars_oos / (1 + n_features + n_thresholds)`;
pass ≥ 100, warn ≥ 20, else fail. With our 60 hand-derived features plus thresholds,
this demands ≈ 6 000+ OOS bars before the selection load stops being the dominant
noise source.

*Proves:* a crude load ratio, that per-knob selection noise is small relative to the
sample.
*Does not prove:* a degrees-of-freedom correction. Correlated features reduce the real
load; hand-tuning on IS increases it. It is a load *indicator*, not a penalty.

---

## 4. What we rejected, and why

The brief offered several candidate checks; not all survived contact with the data.

* **Kanai / Genest-Schiellhorn credal interval on the mean.** Rejected as the primary
  construction. KS intervals require a specified reference measure and weighting
  function over the ambiguity set; the choice is arbitrary and the resulting interval
  is hard to defend to a reviewer who asks "which KS weighting did you pick?". The
  normal-approximation interval with the Mertens/Lo skew-kurtosis correction is
  standard in the literature, computable from the moments the record declares, and
  has a transparent meaning: "±1.645 standard errors". The KS-style *spirit* is kept
  by making the ambiguity set explicit and reporting the union's endpoints.
* **The full Bayesian Deflated Sharpe Ratio (hierarchical Gamma prior on the true
  Sharpe).** Not implemented. The DSR's Bayesian form needs a prior on the true SR;
  we use the *expected-maximum-of-N-noise* construction instead, which is the
  conservative half of the same idea and needs only the declared trial dispersion.
  A Bayesian DSR would additionally need a prior on `SR*` that the record does not
  carry, and inventing it would be exactly the kind of unstated modelling choice this
  reviewer exists to catch.
* **A "credal Sharpe" in the DSR sense of a hierarchical model over trials.** Would
  need per-trial return series, not per-trial Sharpes. The contract asks for the
  latter; the former would be 1 000× the data volume for a marginal gain.
* **A learned hallucination detector for factors (a classifier over factor
  expressions).** Rejected: it needs labels we do not have, it would be a black box
  (the thing we are auditing), and it would break the determinism requirement.
* **A cross-round "campaign" statistic** (e.g. deflate across the whole
  optimisation campaign rather than per round). Not implemented, but the machinery is
  there: `N_eff` already includes `n_rounds_on_same_data`, and the batch mode emits a
  comparison table. A campaign-level deflation is the natural next step and should be
  added when the campaign log (not just per-round records) is available.
* **A crypto-vs-futures regime-transfer check.** Not implemented — it needs the
  futures-sourced factor series, which is not in the shared data directory yet. Named
  as an open item in §7.

---

## 5. The finding that matters most for this project

With 60-minute crypto bars, `bars_per_year = 8766`, so the standard error of an
annualised Sharpe estimate is

```
SE(SR_annual) ≈ √(8766 / T)          (T = OOS bars)
```

| OOS window | bars (T) | SE(SR_annual) | smallest Sharpe distinguishable from 0 (95 % one-sided) | Sharpe needed to survive best-of-120 selection* |
|---|---|---|---|---|
| 1 month | 720 | 3.49 | 5.74 | ≈ 14.8 |
| 3 months | 2 190 | 2.00 | 3.29 | ≈ 8.5 |
| 1 year | 8 766 | 1.00 | 1.64 | ≈ 4.2 |
| 2 years | 17 532 | 0.71 | 1.16 | ≈ 3.0 |
| 4 years | 35 064 | 0.50 | 0.82 | ≈ 2.1 |

\* `SR ≈ 4.24 · SE`, i.e. `z₉₅·SE` (sampling error) plus `σ_SR·2.59` (expected maximum
of 120 noise trials, with `σ_SR ≈ SE`).

**Consequence:** with hourly bars, *no* realistically-sized OOS window inside a normal
research iteration can distinguish a plausible Sharpe from zero, and none can
distinguish it from the best of a hundred trials. A round with a "good" 2.9 Sharpe on
a 29-day window — the `spec/examples/overfit.json` case — is not merely suspicious, it
is **arithmetically incapable** of being evidence of anything. That is the
quantitative reason this reviewer is strict: the bar is not "is the Sharpe high",
it is "could this sample have told us anything at all".

The practical consequence for the loop: **the OOS window has to be long and
pre-committed, or the review will (correctly) keep abstaining.** If the project wants
a real champion strategy rather than a research artefact, the options are (a) many
years of hourly OOS, (b) daily bars with a longer calendar span, (c) a much smaller
declared search budget (pre-registration), or (d) accepting that the loop produces
*research candidates* whose value is judged on a final untouched window, not on the
per-round OOS. Options (c) and (d) are the cheapest and are what the contract's
`hypothesis_search` block is designed to make honest.

---

## 6. Limitations of this reviewer (stated, not buried)

1. **It audits a self-reported record.** The reviewer cannot see the return series it
   was not given, the trials that were not logged, or the features that were tried
   and discarded. A dishonest producer can pass it. The defence is structural, not
   statistical: the harness should *generate* the record so that `n_trials` is counted
   automatically rather than typed in, and `n_bars_oos` is derived from the actual
   index rather than copied.
2. **`S_worst` is a heuristic worst case**, not a rigorous lower confidence limit, and
   not a Kanai/Genest-Schiellhorn interval. It is as good as its ambiguity set.
3. **`σ_SR` is taken on trust.** If the trial dispersion is misreported small, the
   deflation is too weak. The fallback (use the estimator's own SE) is conservative,
   but a producer who reports `trial_sharpes` can still mislead.
4. **Sub-windows are not independent**, so the stability fraction over-states the
   evidence for consistency.
5. **The verdict is a gate on a claim, not a simulation.** A rejected round may still
   be a good strategy — it is a bad *claim*. The next actions in the verdict say what
   would have to change, not "stop".
6. **Model risk is out of scope.** The reviewer sees statistics, not the 1366-tree
   ensemble: it cannot tell whether the trees encode a spurious correlation with the
   futures sample that will not transfer to crypto.
7. **No defence against a doctored return series.** If `oos_returns` were fabricated,
   the skew/kurtosis would be fabricated too. The only mitigation is to re-run the
   backtest inside the reviewer (a future version: accept a `qlib` experiment URI
   instead of a summary).

---

## 7. Open items

* Campaign-level deflation across the whole RD-Agent/AlphaGPT run (needs the
  campaign log, not just per-round records).
* An origination-domain check (Chinese futures → crypto transfer), which needs the
  futures-side factor series in `data/`.
* Cost realism is still the producer's model; a shared fee/slippage/impact schedule
  would let the reviewer check the *level* of costs, not just the *sensitivity*.
* The `oos_returns` path in the reviewer is exercised only by synthetic examples; the
  real records should carry the return series so that skew/kurtosis are computed
  rather than declared.

---

## 8. Reproducing the numbers in this document

```bash
# the paper's text (what §1 quotes)
curl -sL --max-time 40 https://arxiv.org/pdf/2510.12137 -o /tmp/paper.pdf
pdftotext -layout /tmp/paper.pdf /tmp/paper.txt

# the reviewer
python src/yuka/test_credal.py                       # 38 tests
python tools/review_round.py --input spec/examples/honest.json \
        --out /tmp/v.json --report /tmp/v.md
python tools/review_round.py --batch spec/examples/ \
        --out /tmp/campaign.json --report /tmp/campaign.md
```

The reviewer's own arithmetic is stdlib-only (no NumPy/SciPy), so the verdicts do not
depend on the numerical stack and are byte-reproducible across machines.
