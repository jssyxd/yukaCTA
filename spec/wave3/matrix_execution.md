# Wave 3 matrix execution plan

**Status:** execution plan under `spec/wave3/selection_rule.md` (D0 B, D1 accepted,
D3 scheme accepted). No matrix result is claimed here.

## 1. Goal

Run the yukaCTA port, the six open-source TradingView strategy ports, LightGBM via
Kaggle, NautilusTrader backtests, and RD-Agent factor proposals across a
strategy x symbol x timeframe matrix, using rolling walk-forward training and
rolling backtests. Each stage writes artifacts; after each wave the captain
inspects per-combination slices and decides the next wave.

## 2. Frozen matrix

| dimension | values |
|---|---|
| strategy programs | 6 fetched TV ports (`bitcoin-momentum`, `btc-4h-volume-breakout`, `smart-trend-candles`, `stair-reversal-ladder`, `btc-mean-reversion-rsi-bollinger`, `market-regime-transition-map`) plus `yuka_lgbm` baseline; `tv_unavailable` recorded but not run |
| symbols | BTCUSDT, ETHUSDT (primary); BNBUSDT, SOLUSDT (auxiliary, only in wave B) |
| timeframe | 1h, 4h governed lake (no other exchange; 4h values visible only at 4h close) |
| folds | per `spec/wave3/selection_rule.md`: 12m train / 2m val / 1m test, step 1m, gap 49 bars (same-timeframe bars), rolling |
| labels | forward log return H in {1, 4, 24} same-timeframe bars; signal at close, fill next open |
| cost | baseline 5.5 bps fee + 2.0 bps slippage one-way; event-driven funding; 0.5x..3x ladder |
| models | rule/TV signal; LightGBM direct; LightGBM meta-label; RD-Agent factor candidate |
| holdout | `[2025-12-20T00:00Z, 2026-12-20T00:00Z)` sealed until final unlock |

### 2.1 Slice identifiers

`<strategy>__<symbol>__<timeframe>__<model>__<fold>`.

Wave A: 6 TV strategies + `yuka_lgbm` on BTCUSDT/ETHUSDT x {1h,4h} = 28 slices.
Wave B: BNBUSDT/SOLUSDT x {1h,4h} = 28 additional slices, only after wave A
reports its stage table.

Each slice is one trial namespace. Every model fit, hyperparameter set, feature
set, threshold, label horizon, strategy parameter, and ablation attempt is appended
to the global trial ledger (`spec/trials/global.jsonl`), including failed/timeout
runs. Wave 3 inherits Wave 2 BTCUSDT 363 hypotheses:
`n_trials = 363 + new_trials` for every round that uses the inherited template;
the matrix count itself is declared in every round record so Credal deflation
sees the search space. No slice is promoted unless its round record passes the
Credal gate; exploratory matrix results stay exploratory.

## 3. Stage pipeline per wave

```mermaid
flowchart LR
  S0[freeze matrix manifest + trials budget] --> S1[prepare slice artifacts]
  S1 --> S2[roll lightgbm fit on Kaggle]
  S1 --> S3[rule/TV signal backtests on Nautilus]
  S2 --> S4[Nautilus backtests per fold]
  S3 --> S4
  S4 --> S5[build round record + monthly cluster bootstrap]
  S5 --> S6[Credal review + negative test]
  S6 --> S7[aggregate stage table + next-wave decision]
```

1. **Slice prepare**: governed loader, physical holdout split, features (yuka
   F0-F59 + TV features + funding/OI), labels, weights, split guard; write
   `reports/wave3/matrix/<slice>/manifest.json` and `fold_*.json`.
2. **Kaggle train**: dataset excludes holdout; kernel metadata `enable_internet:
   false`, owner `opclown1`; kernel writes model + metrics + SHAP/importance +
   predictions; every run/failure/timeout writes ledger.
3. **Rule/TV backtest**: Nautilus adapter with event-driven funding and fees;
   TV state machines where relevant; 4h visibility enforced.
4. **Evaluate**: per fold and aggregate slices: IS/validation/test, costs,
   turnover, trades, subwindows, monthly clustered bootstrap 95% CI (seed
   `20261222`, 5000 resamples), cost ladder, regime stats.
5. **Round record + Credal**: `tools/review_round.py --fail-on-reject`; run one
   negative test per wave; record verdict and blocking reasons.
6. **Observe and plan**: stage table by strategy x symbol x timeframe x fold:
   validation net Sharpe, test net Sharpe, S_worst, DSR, cost break-even,
   trades, drawdown. The captain chooses next wave or stop; no OOS tuning.

## 4. Parallelism and Herdr orchestration

- Captain owns the plan, contracts, trial ledger, matrix manifest, and next-wave
  decisions. Workers own disjoint output paths; no worker edits the ledger or
  contracts.
- W2 preparation workers (already dispatched): `yuka-ml-pipeline`,
  `yuka-strategy-ports`, `yuka-nautilus-adapter`.
- W3 wave workers (cap <=8 concurrently):
  - `yuka-matrix-prep` (slice artifacts; one per strategy group if parallel).
  - `yuka-kaggle-trainer` (one batch of slices; no concurrent writes to same
    Kaggle kernel slug; dataset versions serialized).
  - `yuka-nautilus-evaluator` (one slice group; writes its own report dirs).
  - `yuka-credal-gatekeeper` (read-only audit of completed slices; writes
    `reports/wave3/matrix/audit_<wave>.md`).
  - `yuka-rdagent-factor` (RD-Agent bridge proposals for factor-loop; writes
    `rdagent/runs/<stamp>` and candidate round records).
- All dispatch uses `/home/da/.agents/skills/herdr-dispatch/scripts/herd-dispatch`
  with `assign --kind omp --role worker --name ... --message-file ...`; no worker
  calls herdr. Watch with 30-60s cadence; collect settled; stop only spawned
  workers. Workers share the main tree only where written paths are disjoint;
  otherwise use `--worktree` and let the captain collect/copy.
- Resource caps: Kaggle GPU remaining 30h (refresh 2026-12-26), TPU 20h; CPU
  smoke first; one GPU wave at a time. No more than 8 live `working` workers.

## 5. Stage table (primary observation artifact)

`reports/wave3/matrix/stage_table.csv` columns:
`wave,strategy,symbol,timeframe,model,fold,train_start,val_start,test_start,
val_net_sharpe,test_net_sharpe,test_maxdd,profit_factor,trades,turnover,
cost_break_even,credal_verdict,credal_s_worst,adjusted_p,n_trials,status`.

The captain reads this after each wave. Next-wave rule:
- promote only `credal_verdict == accept`;
- `accept_with_caution` goes to human review; `reject`/`insufficient_evidence`
  stay in the table and count in trials;
- if a strategy x timeframe slice has no positive validation edge across symbols,
  drop that strategy from wave B unless a new pre-registered hypothesis explains
  why; the decision is written in `.audit/wave3.tsv` and
  `.herd-swarm/decisions.md`;
- no holdout unlock until the final incumbent is frozen.

## 6. RD-Agent integration

Use `rdagent/` (yukaCTA bridge, not qlib's own backtest) for factor proposals:
- point its data root at the governed 1h/4h loader adapter and Wave 3 round record
  schema (W2/W3 factor-loop work);
- every proposed factor is evaluated on the same cost/funding harness and counted
  as a trial; its round record enters Credal;
- RD-Agent runs are per symbol x timeframe slice; output directories are disjoint
  per run stamp. Do not use legacy Binance `data/` for Wave 3 proposals.

## 7. Stop conditions

- No holdout row is read until the freeze manifest exists.
- Any slice with `selection_used_oos=true`, holdout leakage, legacy OHLCV, or
  negative test failure is blocked from promotion.
- If the matrix consumes the pre-registered trial budget, stop and report; do not
  reset `n_trials`.
