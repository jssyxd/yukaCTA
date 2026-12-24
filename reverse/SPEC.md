# Strict Specification and Acceptance Rules

These rules are not suggestions. A run that violates one is invalid even if its metrics look good.

## 1. Data contract

- Index is timezone-aware UTC **bar close** time, strictly increasing, unique, no NaT.
- Only completed bars are visible. `ts_init == bar_close`, `ts_event == bar_open`, `ts_init - ts_event == timeframe`.
- The canonical crypto lake is Bybit linear perpetual governed lake. Legacy `data/` Binance OHLCV is forbidden for model training.
- Missing bars are not forward-filled, interpolated or zero-filled; gaps are explicit.
- Auxiliary data (funding, OI, open interest, basis) is point-in-time, never joined on future timestamps.
- Multi-settlement funding (e.g. SOL 2h settlements inside a 4h bar) must be summed by event timestamp.
- Every dataset artifact records SHA-256, row count, symbol list, timeframe, holdout bounds, rule hash and max timestamp.

## 2. Holdout and leakage

- The sealed holdout starts at the frozen timestamp (`2025-12-20T00:00:00Z` in Wave 3/4) and ends at the next frozen timestamp.
- Holdout rows are physically excluded from train/val/test artifacts. They are not "masked".
- A fold timestamp check raises on any split ending at or after the holdout start.
- No feature may use a timestamp after its row's close; no label may use a timestamp before its row's close.
- Multi-timeframe features use completed higher-timeframe bars only; no `request.security` repaint equivalents.
- A prefix invariance test must pass: appending future bars cannot change any past signal.

## 3. Labels and purge

- Forward label at `t` uses bars `(t, t+H]` only.
- Information span: `L = execution_lag + max(label_horizon, max_holding, triple_barrier)`.
- Required gap at every train→val and val→test boundary: `L + embargo`.
- For 1h crypto bars in this repo the frozen gap is 49 bars: `1 + max(24,24) + 24`.
- For a different timeframe, convert the gap in bars consistently; never compare 49 *hours* on 4h bars as if it were 49 bars (Wave 4 fixed this).
- Test windows are non-overlapping and advance in time. In a rolling retrain, later folds may include prior test bars in their training history, but the current fold's test bars are always in the future of its training data.
- Report the fold reuse policy explicitly (`rolling_history_reuse=true`).

## 4. Strategy ports

- Keep source `.pine` exact and immutable under `strategies/<venue>/<slug>/`.
- Store `meta.json`: URL, author, license, `source_sha256`, `fetched_at`, `script_access`, and access evidence.
- Protected/paid scripts are marked `unavailable`; do not bypass login or paywall. Use open substitutes and document the substitution.
- Pure indicators and execution state are separate layers.
- Default parameters must match the source; any deviation is a new strategy variant and a new trial.
- Port tests must cover: prefix invariance, HTF alignment, no repaint, next-open fill, position bounds [-1,1] or declared leverage, and state-machine fill consistency.
- Never add a symbol identifier as a model feature (`f56`/`pid`/`symbol`). Generalization across assets is tested, not memorized.

## 5. Execution and reconciliation

- Event-driven execution is the authority (NautilusTrader here).
- Signals are formed at bar `t` close and filled at the next open; on a continuous crypto bar grid `close[t] == open[t+1]`, and the adapter must still verify the timing assertion.
- Quantities are base-asset quantities in the Nautilus model; the independent share ledger must mirror this, not the legacy continuous-fraction model.
- Unit-tape reconciliation tolerance: `1e-6` for fee/slippage/funding arithmetic.
- Full-strategy reconciliation compares net return, Sharpe, turnover, trade count and funding cost against frozen tolerances.
- Legacy engine differences are reported separately; never hide them by loosening tolerance.
- A failed reconciliation slice is `status=error`, never silently included in a pooled average.

## 6. Metrics

- Annualisation is timeframe-specific: `365*24*60 / bar_minutes` (4h → 2,190; 1h → 8,760). Using the wrong factor invalidates the result.
- Every result reports: n_bars, net Sharpe, total return, max drawdown, profit factor, turnover, trade count, fees, slippage, funding, gross Sharpe, and reconciliation status.
- Pooled OOS across folds must be reported separately from per-fold results. Pooled returns are concatenated in fold order; per-fold stability is reported as subwindows.
- Ratios computed on fewer than two observations are `0.0` or `NaN` with an explanation, never fabricated.
- Cost ladder must include 0.5x, 1.0x, 1.5x, 2.0x, 3.0x and report break-even.

## 7. Model training

- LightGBM training for the required pipeline runs through the Kaggle CLI kernel when the project requires Kaggle; local training is only a smoke-test/reference and must match the same data contract.
- The kernel validates dataset hash, row count, holdout exclusion, feature whitelist and fold ordering before fitting.
- Early stopping uses validation only. Test is evaluated once per fold.
- Sample weights (e.g. D1 exponential decay) are computed from training timestamps and normalized on train only.
- Each fold saves model, val/test predictions, feature importance and a deterministic golden probe.
- No hyperparameter search on pooled OOS. Any tuning attempt increments the trial ledger.

## 8. Trial accounting and Credal review

- The trial count inherits all prior trials (e.g. 363 baseline + prior waves). Wave 4 uses `n_trials=457` (429 prior + 24 rule combos + 4 ML symbols) and records this in every record.
- Every running of a new hypothesis, parameter set, strategy×asset combination or ablation increments the ledger.
- A Credal round record must satisfy `yuka.credal.round-record/1` validation and contain observed OOS returns, cost sensitivity, subwindows, regime stats and honest trial count.
- Verdict mapping:
  - `accept`: eligible for a separate untouched holdout protocol; never live directly.
  - `accept_with_caution`: fix warnings or test on new data; no promotion.
  - `insufficient_evidence`: extend OOS/folds; no promotion.
  - `reject`: kill or redesign; record the failed premise.
- Manual editing of verdicts is forbidden. Re-run the reviewer code instead.
- Pooled OOS bar count must meet the minimum (`min_oos_bars=2190` here, or its timeframe equivalent where the protocol says so). If a single fold is below the minimum, pool OOS and report the fold-level power gap.

## 9. Documentation and code

- Every strategy has a card and every wave has an observation note.
- New rules get a test; repeated corrections get a lint/check, not more prose.
- Code comments explain non-obvious invariants; no comments that restate code.
- No dead compatibility layers; migrate callers and delete obsolete APIs.
- Root `README.md` links the current wave results and the `reverse/` SOP.

## 10. Security and release

- No API keys, tokens, cookies or credentials in tracked files, logs, notebooks or HTML exports.
- `tools/check_no_secrets.py` must pass before every commit/push.
- Use environment variables or untracked `~/.config` files; strip stale env tokens when calling CLIs.
- Do not commit lake data, virtualenvs, raw third-party data or driver logs containing credentials.
- Do not force-push shared branches; do not rewrite other contractors' work.
- A GitHub push must contain a clean tree or a documented clean snapshot; old local history with stale credentials must be rotated by the owner.
