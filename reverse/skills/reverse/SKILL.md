---
name: reverse-trading-strategy
description: Reverse-engineer a public or private trading strategy into a causal, multi-asset, multi-timeframe research line. Use when asked to port TradingView/Pine scripts, mine or validate factors, design rolling train/backtest folds, run Nautilus/cost reconciliation, or apply Credal anti-overfitting review.
---

# Reverse Trading Strategy

This skill turns an idea into evidence. It is intentionally broad: any asset, any timeframe, any strategy family (momentum, mean reversion, breakout, regime, carry/funding, cross-section, microstructure).

## Before touching data

1. Read `reverse/SOP.md` and `reverse/SPEC.md`.
2. Restate the goal in one sentence and register a trial id.
3. Identify the holdout bounds and the exact data lake. Never use an old/local `data/` folder for OHLCV.
4. Check the source license and access. Paid/protected sources are not fetched or redistributed.

## Step 1 — Capture source

- One strategy per folder: `strategies/<venue>/<slug>/<slug>.pine` + `meta.json`.
- `meta.json` must contain URL, author, license, sha256, fetched time, access evidence.
- If access fails, record 401/`has_access=false` and mark unavailable; find an open substitute.

## Step 2 — Port causally

- Separate `compute_signals()` (pure indicators) from `run()` (state machine).
- Enforce `ts_init == bar_close`, no repaint, completed HTF bars only, next-open fills.
- Add prefix invariance and HTF alignment tests before the strategy enters the matrix.
- Never add symbol ID / calendar memorization features.

## Step 3 — Build data and folds

- Use the governed data boundary (`load_governed_bars` here).
- Build a rolling/expanding fold artifact with purge and embargo:
  `gap = execution_lag + max(horizon, holding, barrier) + embargo`.
- Validate holdout exclusion and non-overlapping test windows.
- Use timeframe-aware annualisation (`365*24*60 / bar_minutes`).
- Create a physical dataset artifact with SHA-256 and manifest; no holdout rows.

## Step 4 — Train if needed

- Use the project's required trainer (Kaggle CLI kernel for LightGBM here when specified).
- Fit one model per fold on train, early-stop on validation, never tune on test.
- Save model, predictions, importance and golden probe.
- Compute sample weights on train only.

## Step 5 — Run matrix

- Slice every strategy × asset × timeframe × fold.
- Run both the event-driven engine (Nautilus) and independent ledger.
- Record reference/net Sharpe, returns, drawdown, trades, turnover and costs.
- Run cost ladder 0.5x–3x and funding/OI stress.
- Keep failed slices visible.

## Step 6 — Review with Credal

- Build a `yuka.credal.round-record/1` record with actual OOS returns, cost sensitivity, subwindows, regime stats and honest trial count.
- Run `review_record()`; never edit the verdict.
- Report pooled OOS alongside per-fold stability.
- Verdict drives next action:
  - `reject`: kill/redesign.
  - `insufficient_evidence`: lengthen sample/add folds.
  - `accept_with_caution`: fix warnings.
  - `accept`: only then plan an untouched holdout/prospective test; never go live.

## Step 7 — Observe and generalize

- Write an observation note: what changed, what failed, what survived, next trial id.
- Test a promising result on another asset, timeframe, regime and cost model before believing it.
- Archive dead strategies and keep the trial ledger append-only.

## Hard rules

- No lookahead; no sealed holdout reads; no hidden trials; no token in repo.
- No single-slice victory claims; no gross-only Sharpe; no unreconciled promotion.
- Prefer deleting a dead abstraction over adding a layer.
- Every repeated mistake becomes a test or a guard.
- Cite the observed artifact for every number you report.
