# Standard Workflow

This workflow is the runnable companion to `SOP.md`. It is written so one captain can run it with agents or a single engineer can run it locally.

## Roles

| Role | Owns | Does not own |
|---|---|---|
| Captain / research lead | framing, contracts, fold design, trial budget, merge, promotion decision | hidden parameter search |
| Data steward | lake, schema, timestamp contract, auxiliary funding/OI, data contract report | strategy selection |
| Port engineer | Pine→Python causal port, state machine, port tests, source metadata | matrix promotion |
| Feature/model engineer | features, labels, rolling dataset, model retrain, ablations | holdout access |
| Execution engineer | Nautilus adapter, share ledger, cost model, reconciliation | strategy choice |
| Reviewer | independent Credal/repro/lookahead review, red-team checklist | editing the result to pass |

Use one owner per writable tree. Review must be done by a different agent or a different model family; self-review is not an independent verdict.

## Stage A — Intake

Input: strategy URL, paper, formula, or hypothesis.

1. Record source metadata and license.
2. If TradingView: capture page, open-source status, source SHA-256, author, and license.
3. Classify strategy family and native timeframe.
4. Write a one-page strategy card using `skills/reverse/templates/strategy-port.md`.
5. Create the trial id and register the hypothesis.

Deliverable: `strategies/<venue>/<slug>/` plus `spec/trials/<trial>.jsonl` entry.

## Stage B — Port and test

1. Split pure indicators from execution state.
2. Implement `compute_signals(bars, params)` as pure functions.
3. Implement `run(bars, params)` as a causal state machine if the source has stops/fills/pyramiding.
4. Add tests:
   - prefix invariance: truncate at many cut points and assert identical prefix signals;
   - HTF alignment / no repaint;
   - execution timing: fill at next open, not signal close;
   - default params match source.
5. Run a latest-fold smoke test on one liquid asset.

Deliverable: unit tests green; port spec committed.

## Stage C — Data and fold contract

1. Resolve governed lake; never read legacy `data/` for OHLCV.
2. `load_governed_bars(symbol, timeframe)` gives bar-close index; validate timestamps.
3. For each timeframe, calculate annualisation from bar minutes.
4. Build the rolling split artifact:
   - `tools/rolling_splits.py` for Wave 4-style rolling folds;
   - keep gap = `execution_lag + max(horizon, holding) + embargo`;
   - annotate with half-open `[start, end)` timestamps;
   - validate no holdout row and no overlapping test windows.
5. Write data-contract report.

Deliverable: `reports/wave4/folds_4h.json`, `reports/wave4/data_contract.json`, dataset manifest with SHA-256.

## Stage D — Model training (Kaggle when required)

1. Build physical train/val dataset with holdout excluded.
2. Package dataset + kernel under `kaggle/<wave>/`.
3. Dry-run kernel locally (`--dry-run`) before upload.
4. Upload dataset and kernel via Kaggle CLI using the credentials file, stripping any stale env token.
5. Wait for completion; download output; verify `results.json` status and fold count.
6. Never tune on test; early stopping only on validation.

Deliverable: `reports/<wave>/kaggle/results.json` and per-fold predictions/models.

## Stage E — Matrix run

Run independent slices in parallel only when they do not write the same files. Each slice writes its own directory and appends to a single stage table through the runner (not by concurrent file append).

Command:

```bash
python tools/run_wave4_rolling.py \
  --symbols BTCUSDT ETHUSDT BNBUSDT SOLUSDT \
  --strategies $(python -c 'from yuka.strategies import list_strategies; print(" ".join(list_strategies(status="fetched")))') \
  --folds-json reports/wave4/folds_4h.json \
  --out-dir reports/wave4/matrix \
  --records-dir reports/wave4/rounds
```

For one slice while iterating:

```bash
python tools/run_wave4_rolling.py --symbols BTCUSDT \
  --strategies bitcoin-momentum-strategy-zenandtheartoftrading \
  --skip-ml --out-dir /tmp/w4-smoke --records-dir /tmp/w4-smoke/rounds
```

Each slice must report:

- fold train/val/test timestamps and bar counts;
- reference and Nautilus net Sharpe;
- total return, max drawdown, profit factor, trades, turnover;
- funding/fee/slippage costs;
- cost ladder 0.5x..3x and gross;
- reconciliation flag;
- Credal verdict, `S_worst`, DSR, adjusted p.

## Stage F — Cost ladder and Credal

1. Per-fold cost ladder is written to the stage table.
2. Pool returns across rolling folds per strategy/asset; recompute Sharpe with the correct bar annualisation.
3. Build a Credal round record (`yuka.credal.round-record/1`) with:
   - IS period, OOS period, purge/embargo bars;
   - actual OOS returns;
   - cost sensitivity points;
   - per-fold subwindows;
   - IS/OOS regime stats;
   - honest `n_trials`.
4. Run `review_record(record)`.
5. Write `verdicts.json` and `verdicts.md`. Never edit a verdict by hand.

## Stage G — Observation and next-wave plan

Write `reports/<wave>/matrix/observation.md`:

- what changed vs previous wave;
- slice-level winners/losers by strategy, asset and timeframe;
- reconciliation/cost/statistical failures;
- which premise failed and which survived;
- next hypothesis and trial id.

Then choose one of:

- **continue** with a new registered hypothesis;
- **generalize** to another asset class/timeframe;
- **kill** and archive;
- **promote** only after an independent holdout/prospective protocol.

## Parallelisation boundaries

Safe parallel work:

- different strategies writing different slice directories;
- different symbols/timeframes writing different directories;
- docs/review reading committed results.

Unsafe parallel work:

- two workers editing the same fold artifact or stage table;
- two workers changing the same strategy module;
- concurrent merges of results;
- running Kaggle uploads under the same slug.

Captain should collect results before merging; merge serially.

## Herdr captain pattern

If running inside Herdr with `herdr-dispatch`:

1. Run `herdr-dispatch doctor`; stop if `ok` is false.
2. Dispatch implementation jobs with `assign --worktree`, one deliverable per worker.
3. Dispatch review with a different kind/model from the author.
4. Use `watch` for the whole wave; collect each settled job.
5. Never let a worker dispatch another worker; never target the captain pane.
6. On a blocked worker, inspect the gate; do not blind-send yes.
7. Stop only workers you spawned; leave artifacts in the repository.

## Matrix extension matrix (choose per project)

| Dimension | Minimum set | Why |
|---|---|---|
| Asset class | 2 liquid correlated + 1 diversifier | avoid one-asset overfit |
| Venue | one perpetual + one spot/futures if available | funding and borrow are venue effects |
| Timeframe | native ± one step | decay and cost sensitivity |
| Strategy family | momentum, mean-reversion, breakout, regime, carry/microstructure | avoid family tunnel vision |
| Cost model | base + 2x | robustness |
| Split | rolling and expanding, purged | test stability of retraining |
| Regime | trend up/down, high/low vol | transfer check |
| Execution | Nautilus + independent ledger | catch engine bugs |

## Definition of a reproducible wave

A wave is reproducible when a clean checkout plus the documented environment can rerun:

1. `check_data_contract.py`;
2. dataset build and fold build;
3. Kaggle kernel or local model fit;
4. matrix runner;
5. Credal verdicts;
6. the test suite.

If any step requires a secret from the repository, the wave is not reproducible and must be fixed.
