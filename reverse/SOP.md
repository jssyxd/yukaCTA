# Reverse-Engineering Trading Strategy SOP

Version: 2.0 (Wave 4 generalisation). This document is the operating procedure for any strategy reverse-engineering project. It is written for a captain/agent that must leave a trail another engineer can rerun.

## 0. Definition of done

A research line is done only when it has:

- a source record (URL, license, SHA-256, access evidence);
- a causal port with tests (prefix invariance, no-repaint/HTF alignment, next-open execution);
- a governed dataset contract with sealed holdout and timestamp-based splits;
- a matrix result (strategy × asset × timeframe × rolling fold);
- Nautilus execution plus independent ledger reconciliation;
- cost ladder, funding/OI stress and a statistical verdict;
- an append-only trial ledger and decision log;
- an observation note naming the next hypothesis or a kill decision.

A strategy with a good Sharpe but no source record, no reconciliation or no trial accounting is not done.

## Phase 1 — Frame the hypothesis

1. Write the hypothesis as one sentence: *instrument, timeframe, direction rule, regime condition, expected edge source, expected decay*.
2. Name the alternative hypothesis: *what would make this look profitable by accident?* (trend luck, survivorship, exchange availability, funding sign, data revision, bar-close repaint).
3. Classify the strategy family: momentum/trend, mean-reversion, breakout/volatility, regime, carry/funding, cross-section or microstructure.
4. Pre-register the evaluation shape before looking at results:
   - universe (symbols, spot/perpetual, quote currency);
   - native timeframe and test timeframes;
   - rolling train/validation/test lengths and step;
   - gap/purge/embargo bars;
   - cost model and cost ladder;
   - primary metric and kill criteria.
5. Add the hypothesis to `spec/trials/` (or the repo's trial ledger) with a unique trial id. Never reuse a trial id.

**Gate 1:** the pre-registration exists and no OOS/holdout data has been inspected.

## Phase 2 — Prepare the governed environment

1. Resolve the data lake path; never fall back silently to a legacy folder. In this repo the canonical path is `YUKA_LAKE_DIR` or `src/yuka/data.py:DEFAULT_LAKE_DIR`.
2. Load bars through the boundary function (`load_governed_bars`) so the index is UTC **bar close**, sorted, unique and only closed bars are visible.
3. Verify:
   - column schema and dtypes;
   - timestamp alignment: `ts_init == bar_close`, `ts_event == bar_open`, `ts_init - ts_event == timeframe`;
   - no duplicate timestamps, no future bars, no zero-fill of missing rows;
   - symbol coverage window and auxiliary coverage (funding, OI, open interest, borrow, basis).
4. For 4h or higher bars, annualisation must be timeframe-aware. `365*24*60 / bar_minutes`; a 4h bar has 2,190 bars/year, not 8,760.
5. Freeze the data contract JSON and SHA-256s.

**Gate 2:** data contract passes and a negative test (legacy path or wrong timestamp) fails loudly.

## Phase 3 — Source capture (TradingView and other public scripts)

1. Search open-source strategies, not investor-only or protected scripts. Record the page URL, author, source endpoint status and license.
2. Save each strategy as:

```text
strategies/<source>/<slug>/
  <slug>.pine      # exact fetched source, no edits
  meta.json        # url, author, license, source_sha256, fetched_at, access evidence
```

3. If source is not publicly available (401, `has_access=false`, paid subscription), store the evidence and mark `status=unavailable`. Do not bypass access controls. Find an open equivalent and record why it is a substitute.
4. Extract three layers separately:
   - **pure indicators/features** (`compute_signals`);
   - **execution state machine** (`run`: pending orders, stops, ratchet, pyramiding);
   - **chart/render-only** code (labels, colours, alerts). Do not port rendering into signals.
5. Port with an explicit timing contract:
   - HTF values must use only completed higher-timeframe bars and the declared shift;
   - no `security()` lookahead, no `repaint`;
   - next-bar open fill, intrabar stops modelled only if the source uses them;
   - `position` is causal and must satisfy prefix invariance.
6. Tests before matrix entry:
   - prefix invariance: adding future bars cannot change past signals;
   - bar-timing/visibility: `ts_init` is bar close, no future bar visible;
   - next-open execution path;
   - no symbol-ID/sector-ID shortcut unless the source explicitly requires it and the model has no cross-sectional leak;
   - parameter defaults match the Pine inputs.

**Gate 3:** every port passes unit tests; every inaccessible source is documented; no license-violating source is committed.

## Phase 4 — Build the feature and label boundary

1. Features are computed from closed bars only. For multi-timeframe features, align completed HTF bars forward, never backward.
2. Labels are forward-looking and timestamp-exact:
   - horizon `H` returns over the next `H` bars;
   - labels at `t` read bars `(t, t+H]` only;
   - gaps produce `NaN`, never positional shifts.
3. The information span is `L = execution_lag + max(label_horizon, max_holding, triple_barrier)`.
4. Every train/val/test boundary requires `L + embargo` bars of gap. The split validator must fail on a short gap.
5. For symbol-aware models: prefer no symbol ID. If the strategy is explicitly cross-sectional, encode the universe by a stable contract and never leak future constituents.
6. Run feature coverage and drift checks per fold; never zero-fill missing features unless the strategy explicitly models zero as a signal and the choice is pre-registered.

**Gate 4:** a deliberately shortened gap or shifted label fails the split validator.

## Phase 5 — Matrix design (strategy × asset × timeframe × fold)

1. Define the minimum matrix:
   - **rule strategies:** every implemented source strategy across all target symbols and timeframes;
   - **ML strategies:** rolling retrained models on the same fold schedule;
   - **baselines:** buy-and-hold, long/short sign baseline, and a random-sign permutation control;
   - **ablations:** each feature family removed with the same folds and costs.
2. Use one fold schedule per timeframe so rule and ML slices are comparable.
3. Rolling schedule rules:
   - fixed training window or explicitly declared expanding window;
   - validation window used only for early stopping/thresholds;
   - purge/embargo gap at both train→val and val→test;
   - test windows non-overlapping and advancing;
   - later folds may reuse prior *test* bars as historical training data in a rolling retrain, but the current fold's test bars are never used before the fold ends;
   - holdout is excluded from the fold artifact physically.
4. Minimum statistical power target:
   - pooled OOS per strategy/asset should be at least 2,190 bars for 1h or a timeframe-equivalent bar count for the declared metric;
   - per-fold output alone is not enough for a Credal `accept`; pool OOS across folds and report both per-fold and pooled;
   - if a fold has fewer than ~100 OOS bars per tuned parameter, report it as underpowered.

**Gate 5:** the fold artifact validates; the holdout check fails on any overlap; the matrix config is committed before results.

## Phase 6 — Execution and reconciliation

1. Use the event-driven adapter (`NautilusTrader` here) as the execution authority.
2. The independent ledger must implement the same share-accounting model (base-asset quantity, target fraction, fees, slippage, funding events).
3. Reconciliation layers:
   - **unit tape:** fee + slippage arithmetic on fills and funding ledger vs reference; tolerance ~1e-6;
   - **full strategy:** net return, Sharpe, turnover, trade count, funding cost; tolerances are frozen in code.
4. Legacy fraction-engine differences remain visible as `legacy_diffs`; never hide them by tuning tolerances.
5. A non-reconciled slice is an error, not a warning.

**Gate 6:** all promoted slices reconcile; residuals are explained in the observation note.

## Phase 7 — Cost, funding and stress testing

1. Baseline cost schedule is venue-specific and one-way: taker fee + slippage. This repo uses Bybit linear taker 5.5 bps + 2.0 bps slippage.
2. Run the cost ladder `[0.5, 1.0, 1.5, 2.0, 3.0]`; funding is exchange data and is not scaled.
3. Report:
   - net Sharpe at 1x;
   - break-even cost multiple;
   - gross-to-net Sharpe drop;
   - slot/funding cost in quote currency;
   - fee/slippage/funding decomposition.
4. Additional stresses when data exists: 2h/8h funding timing, multi-settlement bars (e.g. SOL 2h settlement), borrow cost, OI liquidity cap, minimum notional, max participation.

**Gate 7:** edge must survive at least 2x costs or be explicitly labelled fragile.

## Phase 8 — Factor mining and model retraining

1. Factor mining (RD-Agent / AlphaGPT / manual) runs only inside the registered trial budget.
2. Every expression is logged with:
   - formula, variables, window, direction, source hypothesis;
   - fold, data snapshot, cost model, metrics;
   - whether it was used for selection; if yes, increment `n_trials`.
3. Use purged walk-forward CV for model selection. Hyperparameters are tuned on validation only; early stopping on validation only; test is read once per fold.
4. Rolling retraining:
   - fit a fresh model per fold (same features, same preprocessing fitted on train only);
   - sample weights (e.g. D1 decay) are computed from train timestamps and normalized on train only;
   - save model, predictions, feature importance and a golden probe per fold;
   - do not tune on pooled OOS.
5. Ablations:
   - feature-group removal;
   - permutation importance / SHAP;
   - stability of top-20 features across folds;
   - collinearity/VIF pruning only on train.
6. A mined factor that only works in one fold or one symbol is a hypothesis, not an edge.

**Gate 8:** model artifacts reproducible from a clean environment; trial ledger updated; no holdout rows used.

## Phase 9 — Credal / anti-overfitting review

Run the repository's Credal review (`src/yuka/credal.py`) on every pooled strategy/asset record. The review is made of independent checks:

- deflated Sharpe with effective hypothesis count;
- credal worst-case Sharpe `S_worst` (point minus selection bias minus sampling error);
- imprecise Beta win-rate interval;
- minimum sample size / power;
- purge/embargo integrity;
- cost sensitivity;
- sub-window stability;
- look-ahead red flags (lag, execution price, turnover vs signal change);
- IS→OOS regime transfer;
- feature drift (advisory);
- data-snooping / reuse;
- hyperparameter load.

Verdict interpretation:

| Verdict | Meaning | Action |
|---|---|---|
| `accept` | Worst-case and DSR pass with no warnings | Eligible for independent holdout protocol; not live. |
| `accept_with_caution` | Positive worst case but some warnings | Fix warnings; re-test on new data or reduce scope. |
| `insufficient_evidence` | Sample too short or evidence missing | Extend OOS / roll more folds; do not promote. |
| `reject` | Integrity failure, selection-bias failure or negative worst case | Kill or redesign; record lesson. |

**Gate 9:** a strategy with `reject` or `insufficient_evidence` cannot be promoted. Pooled OOS must be reported with per-fold stability; a single winning fold is not a result.

## Phase 10 — Observe, decide, iterate

1. Write a short observation note with:
   - what changed since the last wave;
   - new evidence, including failures;
   - per-family and per-asset patterns;
   - next hypothesis, owner and trial id.
2. If the result is rejected, record why and whether the premise or the implementation failed.
3. If the result is promising, the next step is **out-of-sample control**, not hyperparameter search:
   - alternative asset class;
   - higher/lower timeframe;
   - longer holding horizon;
   - different execution venue;
   - untouched holdout protocol.
4. Periodically prune dead strategies; keep the registry honest.

## Phase 11 — Release

Before pushing code or results:

1. Run the full unit suite for touched modules and the data contract check.
2. Run `tools/check_no_secrets.py` (or the repository equivalent) and confirm zero findings.
3. Confirm the holdout boundary and trial ledger diff.
4. Update the README/report with only observed results; label inferences.
5. Commit and push clean snapshots; never push credentials, local envs, raw driver logs or giant ungoverned data.

**Gate 11:** all checks green, no secrets, holdout untouched, trial ledger committed.

## Command map for this repository

```bash
# environment
python -m pip install -r requirements.txt   # or the repo's env file
export YUKA_LAKE_DIR=/path/to/governed/lake
export YUKA_AUX_DIR=/path/to/aux

# data contract
python tools/check_data_contract.py

# build rolling dataset + folds
python tools/build_wave4_dataset.py

# Kaggle rolling retrain (where LightGBM is required)
env -u KAGGLE_API_TOKEN kaggle datasets create -p kaggle/wave4_4h/dataset -t -r zip
env -u KAGGLE_API_TOKEN kaggle kernels push -p kaggle/wave4_4h/kernel
env -u KAGGLE_API_TOKEN kaggle kernels output opclown1/yukacta-wave4-4h-train -p reports/wave4/kaggle

# rolling rule + ML matrix, cost ladder and Credal
python tools/run_wave4_rolling.py

# tests
python -m pytest -q src/yuka/ml
python src/yuka/test_nautilus.py
python src/yuka/test_credal.py
python tools/test_split_guard.py
python tools/test_lookahead_guard.py
python tools/check_no_secrets.py
```

## Anti-patterns

- Running a wider parameter grid and calling it "more evidence".
- Measuring Sharpe on 4h bars with a 1h annualisation factor.
- Treating a validation-selected model's test result as independent.
- Dropping a slice because it lost money, or keeping a slice because it won once.
- Using a symbol ID or calendar feature to memorise the asset.
- Reading the holdout "just to check" before the protocol is opened.
- Letting a paid/protected Pine script into the repository.
- Calling a strategy "profitable" without cost break-even and reconciliation.
- Retrying a failed backtest many times without incrementing the trial count.
- Writing new docs instead of encoding the repeated correction as a check.
