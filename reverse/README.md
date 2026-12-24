# Reverse-Engineering Trading Strategy SOP

`reverse/` is the repeatable operating system for turning a public or private trading idea into a causal, auditable, multi-asset strategy research line. It is not limited to BTC, 4h bars, or momentum. The same workflow applies to mean-reversion, breakout, regime, volatility, carry/funding, order-flow and cross-sectional strategies on any OHLCV or event dataset.

The workflow is deliberately conservative: every claim is produced by a runnable artifact, every split is physically or timestamp isolated, every candidate is cost-stressed, and every promotion decision passes an independent Credal-style anti-overfitting review.

## What is in this folder

| Path | Purpose |
|---|---|
| `SOP.md` | End-to-end reverse-engineering development SOP with phases and gates. |
| `WORKFLOW.md` | Concrete command-level workflow for this repository. |
| `SPEC.md` | Strict invariants and acceptance rules; a violation blocks the run. |
| `skills/reverse/SKILL.md` | Agent skill: how an AI worker executes the SOP. |
| `skills/reverse/references/` | Deep references for data, TradingView, features, backtesting, rolling training, Credal review and secrets. |
| `skills/reverse/templates/` | Strategy card, experiment card, matrix config and checklist templates. |
| `playbooks/` | Focused playbooks for porting, rolling retrain, factor mining, cost ladder, Credal review and promotion gates. |
| `checklists/` | Short gates to run before and after a wave. |

## Core loop

```text
Idea / public script
        │
        ▼
[1] Source & license capture  ──► one folder per strategy, one .pine file, source hash
        │
        ▼
[2] Causal port + pure signal / state machine split
        │
        ▼
[3] Data contract + feature/label boundary
        │
        ▼
[4] Matrix: strategy × asset × timeframe × fold
        │
        ▼
[5] Execution: Nautilus + independent ledger reconciliation
        │
        ▼
[6] Cost ladder + funding/OI/carry stress
        │
        ▼
[7] Rolling retrain / rolling backtest (purged + embargoed)
        │
        ▼
[8] Factor mining and ablation only inside registered trial budgets
        │
        ▼
[9] Credal review (worst-case Sharpe, DSR, stability, drift, lookahead)
        │
        ▼
[10] Observation note → next hypothesis; promotion only after untouched validation
```

## Non-negotiables

1. **No lookahead, ever.** A signal computed from bar `t` may only be executed at the next bar's open (or the documented equivalent). Features and labels are timestamp-aligned; no positional shift on a gapped series.
2. **Holdout is sealed.** Rows at or after the frozen holdout start are never read by preparation, training, selection or Credal review until a separate explicit holdout protocol is opened.
3. **Trials are counted.** Every hypothesis, parameter set, strategy combination and retrain counts in the trial ledger. Selection without trial accounting is invalid.
4. **Costs are first-class.** Every candidate reports fee, slippage, funding and a 0.5x–3x cost ladder; a gross-only result is not a result.
5. **Execution is reconciled.** The event-driven Nautilus run must reconcile with the independent share-accounting ledger; unexplained residuals block promotion.
6. **Ports are tested against repaint/lookahead.** Prefix invariance, HTF alignment, state-machine causality and next-open fills are tested before a strategy enters a matrix.
7. **Secrets never enter the repository.** Tokens live in environment variables or untracked credential stores; a secret scan runs before every push.
8. **Failures stay visible.** Failed slices, rejected verdicts, missing data and license blocks are recorded, never silently dropped.

## Generalization rule

A strategy is not considered understood after one asset. The matrix must contain at least:

- **Assets:** at least two correlated and one less-correlated liquid instrument; spot vs perpetual differences are explicit.
- **Timeframes:** at least the strategy's native timeframe plus one higher and one lower timeframe (e.g. 1h/4h/1d), unless a timeframe is economically meaningless.
- **Strategy families:** momentum/trend, mean-reversion, breakout/volatility, and at least one microstructure or carry/funding family when data permits.
- **Market regimes:** trend-up, trend-down and high/low volatility slices are reported from the same OOS set.
- **Cost models:** venue-specific fee schedule, funding events, and slippage at minimum 1x and 2x.

## Relationship to this repository

- Governed data: `src/yuka/data.py` (`load_governed_bars`) and the Bybit governed lake.
- Frozen selection rule and trial budget: `spec/wave3/selection_rule.md`, `src/yuka/ml/rule.py`.
- Rolling split builder: `tools/rolling_splits.py`.
- Backtest/reconciliation: `src/yuka/backtest.py`, `src/yuka/nautilus/runner.py`, `src/yuka/nautilus/ledger.py`.
- Credal review: `src/yuka/credal.py`.
- Wave 4 long rolling matrix: `tools/run_wave4_rolling.py` and `reports/wave4/`.
- Wave 4 Kaggle training: `kaggle/wave4_4h/`.
- TradingView ports: `strategies/tradingview/` and `src/yuka/strategies/`.
- RD-Agent/AlphaGPT factor mining: `rdagent/`, `alphagpt/`.

## Read order for a new worker

1. `reverse/SOP.md`
2. `reverse/SPEC.md`
3. `reverse/skills/reverse/SKILL.md`
4. Relevant reference under `reverse/skills/reverse/references/`
5. The specific playbook under `reverse/playbooks/`
6. The checklist for the phase under `reverse/checklists/`
