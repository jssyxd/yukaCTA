# 13 — Wave 2: a crypto-native model on the ported feature template

**Round id:** `w2-btc` · **Instrument:** BTCUSDT 1h (Binance USDT-M perp)
**Outcome:** **Credal verdict = `reject`.** No tradable edge was found.

---

## 1. What this round did

Round 2 showed that the ported yukaCTA weights do not transfer to crypto: 85–93 %
of the ensemble's leaf mass sits behind `F56`, a *product-id* membership gate,
and `F57` is a days-to-delivery feature with no crypto analogue. Marginalising
`F56` gives gross +0.26 / net −0.50, and the export is a distillation student of
an unexported Chinese-futures teacher. So the weights were abandoned.

Wave 2 kept only the two things that *do* transfer — the 60-feature TDX-faithful
template (`yuka.features`) and the tooling — and ran an honest, pre-registered
factor search on top of them.

Deliverables, in order:

| # | file | what it is |
|---|---|---|
| 1 | `spec/selection_rule.md` | the pre-registered rule, committed **before** any candidate was evaluated |
| 2 | `tools/lookahead_guard.py` + `tools/test_lookahead_guard.py` | mechanical look-ahead prover |
| 3 | `tools/trial_ledger.py` + `tools/test_trial_ledger.py` | append-only trial ledger + reviewer-facing summary |
| 4 | `tools/wave2_search.py`, `tools/wave2_build_record.py`, `spec/rounds/wave2_btc_native.json`, `spec/rounds/wave2_btc_native.verdict.json` | the round itself |

---

## 2. The pre-registered rule

Full text in `spec/selection_rule.md`. Its machine-readable JSON block is
imported at runtime by `tools/wave2_search.py`, so the code cannot drift from
the document.

| item | value |
|---|---|
| train (IS) window | bars `[0, 44538)` — 2019-09-08T18:00Z → 2024-10-07T11:00Z |
| sealed OOS window | bars `[44586, 63660)` — 2024-10-09T12:00Z → 2026-12-13T05:00Z (19 074 bars) |
| purge / embargo | 24 / 24 bars, gap 48 bars |
| **objective** | **annualised NET Sharpe on the train window** after 5 bps fee + 2 bps slippage one-way (7 bps per unit traded notional; 14 bps for a full flip) |
| candidate space | 58 features (`f0..f55`, `f58`, `f59`) × 2 thresholds (`0.0`, `0.5`) × 3 hold horizons (`1`, `6`, `24`) = **348 trials, hard cap** |
| signal | causal 720-bar rolling z-score of feature `f_k`, thresholded at ±θ, sampled-and-held `H` bars, `conf = 1`, `signal_lag_bars = 0`, `execution_price = "next_open"` |
| filters | F1 train ≥ 20 000 bars · F2 finite z on ≥ 90 % of train · F3 coverage ≥ 0.30 · F4 non-flat bars ≥ 5 000 · F5 turnover/bar ≤ 0.15 · **F6 train net Sharpe > 0** |
| tie-break | net Sharpe desc → turnover asc → hold asc → feature index asc |
| no-incumbent | explicitly permitted; a fallback candidate is recorded but **never promoted** |
| exhaustion | round is over; a new search needs a new round id, a new ledger, and `n_trials` = union over all rounds on the same bars |

`f56` (product id) and `f57` (days-to-delivery) were excluded *a priori* on
structural grounds, before any data was touched.

---

## 3. Look-ahead: proven, not argued

```
$ python tools/lookahead_guard.py --symbol BTCUSDT --cut 40000
look-ahead guard — BTCUSDT  (63660 bars, 2019-09-08 18:00:00+00:00 -> 2026-12-13 05:00:00+00:00)

== cut at bar 40000 (bar close 2024-04-01 09:00:00+00:00); comparing 40000 overlapping rows
   features: 64/64 causal
   signal:   5/5 causal
     [ok  ] side
     [ok  ] conf
     [ok  ] score
     [ok  ] tssum
     [ok  ] tmsum

VERDICT: CAUSAL — all 69 feature/signal columns are bit-identical up to every cut (1 cut(s)).
$ echo $?
0
```

The comparison is `np.array_equal(..., equal_nan=True)` — never `allclose`. A
tolerance would let a slow leak through, and `equal_nan` means a NaN appearing or
disappearing is also flagged.

`tools/test_lookahead_guard.py` (plain asserts, no pytest in the venv) covers the
comparator, the NaN-pattern case, and — most importantly —
`test_guard_detects_injected_leak`, which injects a column that is a function of
the *last* row of whatever series it is handed and asserts the guard names it
and flips the verdict. **A guard that cannot fail proves nothing.**

`tools/wave2_search.py` additionally re-runs the same truncated-vs-full test on
the *native* signal pipeline (z-score → threshold → sample-and-hold), not just
on the feature frame: truncated at bar 22 269, `f58/th0.5/H24`, `H6` and `H1` are
all bit-identical. The search aborts with exit 3 if that check ever fails.

---

## 4. The trial ledger

`spec/trials/w2-btc.jsonl` — 349 lines = **348 trial rows + 1 promotion row**.

```
$ python tools/trial_ledger.py --summary spec/trials/w2-btc.jsonl
trial ledger: spec/trials/w2-btc.jsonl
  rows in file        : 349
  trial records       : 348   <- n_trials
  promotion records   : 1
  passing filters     : 128
  promoted            : ['w2-btc-0341']
  trial net Sharpe    : mean -1.0245  sd +2.5081  (n=348)
  trial gross Sharpe  : mean +0.2433  sd +0.5576  (n=348)
  best trial          : w2-btc-0341  net +1.3837  gross +1.4296  turnover +0.0007  coverage +0.7753  pass_filters=True  promoted=True
                        params={"feature": 58, "hold": 24, "theta": 0.5, "z_window": 720}
```

Every candidate is there, passing or failing, with its `filter_failures` list.
Because the file is strictly append-only, promotion is a separate appended row
applied at read time; `n_trials` counts **trial** rows and the summary prints
the row arithmetic so it is checkable.

**The dispersion is the story.** Mean trial *gross* Sharpe is +0.24 with sd 0.56;
mean trial *net* Sharpe is −1.02 with sd **2.51**. The cost layer, not the
signal, dominates the cross-section — an independent confirmation of the round-2
diagnosis that turnover is what kills this family at 7 bps.

---

## 5. The incumbent

Selected by the frozen rule, not by "highest train Sharpe" — though in this case
the two coincide, because the rule's objective *is* train net Sharpe.

| | |
|---|---|
| trial | `w2-btc-0341` |
| feature | **`f58`** = `local_delivery_sin` → in the crypto port, `sin(2π · UTC_month / 12)` |
| threshold | θ = 0.5 (rolling z) |
| hold | H = 24 bars |
| train net Sharpe | **+1.3837** (gross +1.4296) |
| train turnover / bar | 0.0007 |
| train coverage | 0.775 |
| eligible candidates | 128 of 348 |

**This is the least plausible winner the grid could have produced, and that is
the finding.** The selected "factor" is a pure calendar-month seasonality bet:
long in some months, short in others, changing its mind roughly once a quarter
(turnover 0.0007/bar). It was fitted on five years of data, i.e. about five
observations per calendar month. That is not an edge; it is the shape of a
five-sample artefact, and the pre-registered rule selected it because nothing
else in 348 trials scored higher.

The runner-up family is more economically sensible — `f54` / `f55`, the 20-day
daily-close channel position (a classic trend-following construction), at train
net +1.14 / +1.04 — but it too fails out of sample.

---

## 6. IS / OOS numbers

OOS window opened **once**, after the freeze.

| measure | value |
|---|---|
| train (IS) net Sharpe | **+1.384** |
| **OOS net Sharpe** | **−1.484** |
| full-series gross Sharpe | +0.591 |
| full-series net Sharpe | +0.541 |
| turnover per bar | 0.00076 |
| signal change rate per bar | 0.0027 |
| OOS bars | 19 074 |
| IS bars | 44 538 |

Cost ladder (full series): 0.5× → +0.566 · 1.0× → +0.541 · 1.5× → +0.517 ·
2.0× → +0.492 · 3.0× → +0.442. Costs are almost irrelevant here — turnover is
tiny — so the collapse is a **signal** failure, not a cost failure.

OOS sub-windows (net return): +8.4 %, −4.5 %, −7.0 %, −0.6 %, −3.6 %, −1.4 %,
−9.1 %, −13.9 %. **1 of 8 profitable** (`stability_fraction_profitable = 0.125`).

Market-neutral diagnostics: alpha Sharpe **+0.4674** against a turnover-matched
run-preserving random-sign null whose p95 is +0.7188 → **p = 0.195**. The alpha
is inside the null.

Post-freeze transfer check on ETHUSDT (same frozen parameters, not used for
selection): gross +0.184, **net +0.146** over 61 750 bars. No edge.

---

## 7. The Credal verdict

```
$ python tools/review_round.py --input spec/rounds/wave2_btc_native.json \
      --out spec/rounds/wave2_btc_native.verdict.json \
      --report spec/rounds/wave2_btc_native.verdict.md
```

Verbatim from `spec/rounds/wave2_btc_native.verdict.json`:

```json
"verdict": "reject",
"point_sharpe": -1.48399,
"credal_sharpe_lower": -10.009394,
"credal_sharpe_upper": 5.927287,
"effective_hypotheses": 363,
"effective_hypotheses_basis": "declared n_trials=363",
"adjusted_p_value": 1.0,
"deflated_sharpe_probability": 0.0,
"minimum_detectable_sharpe": 1.897629,
"cost_break_even_multiple": null,
"stability_fraction_profitable": 0.125,
"oos_bars": 19074,
"evidence_gaps": []
```

Blocking reasons (verbatim):

```
deflated_sharpe: check failed — H0: the reported edge is what pure noise, selected as the best of N_eff trials, would produce (best-of-N noise)
credal_sharpe_bounds: check failed — H0: 0 lies in the credal set of true Sharpes consistent with the evidence (equivalently S_worst <= 0)
sample_size_adequacy: check failed — H0: with this OOS length the claimed Sharpe is statistically indistinguishable from 0 at 5% significance / 80% power
stability: check failed — H0: the strategy is profitable only in a minority of sub-windows (profits are regime luck, not an edge)
```

Per-check: `deflated_sharpe` **fail** · `credal_sharpe_bounds` **fail** ·
`sample_size_adequacy` **fail** · `stability` **fail** · `credal_win_rate` warn
(advisory) · `look_ahead_red_flags` warn · `data_snooping_reuse` warn ·
`purged_embargo_integrity` **pass** · `cost_sensitivity` **pass** ·
`regime_transfer` **pass** · `hyperparameter_load` **pass**.

`effective_hypotheses = 363` = 348 ledger trials + the 14 trials round 2 already
ran on these same bars + 1 post-freeze ETHUSDT transfer check. The expected
maximum Sharpe of 363 pure-noise trials is **7.41** annualised; the incumbent's
*train* Sharpe was 1.38. The search never had a chance, and the deflation says so
before the OOS number is even looked at.

---

## 8. Honest statement

**This round produced no tradable edge.** The single candidate that the
pre-registered rule promoted lost money out of sample (OOS net Sharpe −1.484,
1 of 8 sub-windows profitable), does not transfer to ETHUSDT (net +0.146), has
an alpha that sits inside a turnover-matched null (p = 0.195), and is rejected
by the Credal gate on four independent grounds. Nothing was tuned after the
fact; the incumbent was chosen by a rule committed before the first backtest;
the OOS window was opened once.

The round is a **success as a round**: the gate did its job, the trial count is
honest, and the negative result is clean and reproducible from the repo.

What the round does establish positively:

* the ported feature template is **causally clean** — 64/64 feature columns and
  5/5 signal columns bit-identical under truncation, mechanically proven;
* a 348-trial search over a causal single-feature family on real BTCUSDT data
  produces a best train net Sharpe of only +1.38, against an expected
  best-of-363 noise Sharpe of 7.41 — i.e. **the whole family is inside the noise
  band**;
* turnover, not signal quality, explains the cross-section (net sd 2.51 vs gross
  sd 0.56).

What it does **not** establish: that no crypto-native edge exists on this
feature template. The grid was deliberately narrow (single feature, fixed
thresholds, no fitted weights, no cross-sectional or funding inputs) and the
`oi` / `funding` columns are NaN for 83 % / 87 % of the bar history, so five
features (`f28`, `f29`, `f31`, `f50`, `f51`) were effectively unavailable (all
30 of their trials failed the F2 validity filter, and they are in the ledger as
failures). A
future round should fetch full OI/funding history before concluding anything
about those features.

---

## 9. Reproducing this round

```bash
PY=/home/da/.cache/venvs/yuka/bin/python      # see §10, quirk 1

$PY tools/lookahead_guard.py --symbol BTCUSDT --cut 40000      # exit 0
$PY tools/test_lookahead_guard.py                              # all pass
$PY tools/test_trial_ledger.py                                 # all pass
$PY tools/wave2_search.py --round-id w2-btc                    # 348 trials -> ledger
$PY tools/trial_ledger.py --summary spec/trials/w2-btc.jsonl
$PY tools/wave2_build_record.py --round-id w2-btc \
    --out spec/rounds/wave2_btc_native.json --transfer-symbol ETHUSDT
$PY tools/review_round.py --input spec/rounds/wave2_btc_native.json \
    --out spec/rounds/wave2_btc_native.verdict.json
```

---

## 10. Surprises, quirks and things that looked right and failed

**Environment**

1. **The system `python` has no numpy/pandas at all.** The working interpreter is
   `/home/da/.cache/venvs/yuka/bin/python` (numpy 2.5.5, pandas 3.1.2, scipy
   1.18.1, pyarrow 26.0.1), which is the interpreter `docs/00_forensics.md` also
   uses. `python` / `python3` on `PATH` resolve to a shim under
   `~/.pi/agent/git/.../agent-stuff/intercepted-commands/`, which has no
   scientific stack.
2. **`uv venv` cannot create a venv inside the worktree**: `failed to symlink
   ... Operation not supported (os error 95)`. The repo-root `.venv/` exists but
   its `bin/` is empty. Use the cached venv above.
3. **The worktree has no `data/`** (gitignored), so every tool would need an
   explicit `--data-dir`. `tools/lookahead_guard.py` now walks up from the repo
   root to the nearest ancestor `data/` that actually contains `*/1h.parquet`,
   which makes the required bare invocation
   `python tools/lookahead_guard.py --symbol BTCUSDT --cut 40000` work from a
   worktree.
4. **No pytest in the project venv.** The existing `src/yuka/test_*.py` files are
   plain-assert scripts; the two new test files follow that convention.
5. **`ctx_execute` was avoided as instructed, but context-mode still intercepted
   plain `bash` output** and replaced long results with `ctx_search` pointers.
   For exact source text, the `read` tool (offset/limit) is the reliable path.

**Tooling**

6. **`tools/review_round.py` takes no positional argument.** The invocation form
   given in the wave-2 brief (`python tools/review_round.py <record.json> --out
   <verdict.json>`) fails with an argparse error; the real form is
   `--input <record.json>`.
7. **`tools/build_round_record.py` hard-wires the signal source to the ported
   ensemble** (`spec/yuka_model.json`), which is precisely what wave 2 is not
   using. Rather than edit a tool other components depend on, wave 2 adds
   `tools/wave2_build_record.py`, which emits the same verified record shape.
8. **Bug in `src/yuka/credal.py` (reported, not patched).** When the claimed OOS
   Sharpe is negative, `check_sample_size_adequacy` computes
   `oos_bars_needed_for_80pct_power = None` (the `se_needed > 0` guard at
   ~line 756), so `required_next_actions` renders the string *"extend the OOS
   window to >= None bars"*. Cosmetic, but it is user-facing text in a gate.
   Also note `sample_size_adequacy` **fails even with 19 074 OOS bars** because
   `minimum_detectable_sharpe` is 1.90 — a positive-Sharpe claim on this window
   needs Sharpe ≥ 1.90 to be detectable at 5 %/80 %.

**Method**

9. **The pre-registered rule selected the least plausible candidate in the
   grid** — `f58`, a calendar-month sinusoid. This is the strongest evidence in
   the round that the grid is noise-dominated: had the rule been "highest train
   Sharpe", the same artefact would have been promoted and the same OOS loss
   would have followed. The pre-registration did not change the answer here; it
   changed how confidently the answer can be *reported*.
10. **The `oi` and `funding` columns are NaN for 52 885 / 55 707 of 63 660 bars**
    (OI history starts 2025-06-28). Features `f28`, `f29`, `f31`, `f50`, `f51`
    were therefore near-empty on the train window and failed the F2 validity
    filter. Those trials are in the ledger as failures — they were not silently
    dropped — but this round says nothing about them.
11. **Cost sensitivity is flat (0.44 at 3× costs) yet the OOS still loses.**
    Because the incumbent's turnover is 0.0008/bar, the cost ladder cannot
    explain the OOS collapse. The failure is in the signal, not the execution
    model — worth stating explicitly, since "it was the fees" is the obvious
    wrong conclusion here.
12. **The selection rule's JSON block is parsed at runtime.** `wave2_search.py`
    reads its grid, filters, costs and split straight out of
    `spec/selection_rule.md`, so "the rule is what the search actually used" is
    mechanically true rather than a claim a reviewer has to take on trust.
