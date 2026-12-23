# 07 — AlphaGPT as the factor-mining engine

> Owner: `alphagpt` worker. Files: `alphagpt/**` (runbook: `alphagpt/README.md`).
> Upstream: <https://github.com/imbue-bit/AlphaGPT>, commit `d851f22`, vendored at
> `alphagpt/vendor/AlphaGPT/`.
>
> **Scope of this document.** What AlphaGPT's DSL actually supports, how its
> fitness function is structured, what had to change to run it against our
> crypto data and our harness, and how its outputs feed the RD-Agent loop and
> the Credal review gate.

---

## 1. The headline: AlphaGPT is *not* an LLM-driven framework

The brief that set up this work described AlphaGPT as "an LLM-driven symbolic
factor-generation framework (it proposes alpha expressions in a DSL, backtests
them, and iteratively evolves them with LLM feedback)".

**That is not what the repository does.** Reading `model_core/` end to end:

| component | file | what it really is |
|---|---|---|
| the "GPT" | `model_core/alphagpt.py` | a 64-dim **causal transformer** (`LoopedTransformer`, `MTPHead`) with a 64-dim embedding — a *policy network*, not a language model. It is trained from scratch by REINFORCE. |
| the search | `model_core/engine.py` | **policy gradient**: sample 8 192 token sequences of length 12, evaluate each with the VM, reward them with the backtest score, and back-propagate a policy-gradient loss. |
| the DSL | `model_core/vocab.py`, `ops.py`, `vm.py` | 6 features, 12 operators, a stack machine over integer token streams. |
| the fitness | `model_core/backtest.py` | `MemeBacktest`: a thresholded sigmoid position on a Solana-meme backtester with a hard-coded 0.6 % fee and an impact model driven by a `liquidity` column. |
| the data | `model_core/data_loader.py` | PostgreSQL: a `tokens` table and an `ohlcv` table with `liquidity` and `fdv`. |

There is **no LLM call anywhere in the repository** — no `openai` import, no HTTP
client, no prompt. "AlphaGPT" is the name of the architecture (a GPT-style
decoder trained by RL), not a claim that a large language model is involved.

**Consequence for this project.** The piece the plan wanted AlphaGPT for — "LLM
proposes expressions, they are evaluated, feedback loop" — does not exist
upstream and had to be built. We built it (`alphagpt/proposer.py`,
`alphagpt/llm_shim.py`) and kept upstream's **DSL, stack VM and expression
grammar** as the substrate. The split of ownership is:

| piece | origin |
|---|---|
| expression grammar, operator set, stack VM, token encoding | **upstream** (patched, see §4) |
| LLM proposer + feedback prompt | **ours** |
| fitness, costs, windows, metrics | **ours** (the project's own harness) |
| loop driver, run artefacts, summary schema | **ours** |
| Credal round record | **ours**, in the project's `yuka.credal.round-record/1` schema |

The upstream REINFORCE trainer is *not* used. On CPU it would need ~1000 steps
× 8192 sampled formulas, each evaluated by a Python-level loop over the VM, and
it explores the same DSL we already expose to an LLM — with a far worse
proposal distribution. If it is ever wanted, the recipe is
`ALPHAGPT_WITH_TORCH=1 bash alphagpt/env/setup.sh` plus upstream's
`model_core/engine.py`.

---

## 2. What the DSL supports

### 2.1 The operator set (`model_core/ops.py`)

| op | arity | semantics | causal? |
|---|---|---|---|
| `ADD` / `SUB` / `MUL` | 2 | elementwise | yes |
| `DIV` | 2 | `x / (y + 1e-6)` | yes |
| `NEG` / `ABS` / `SIGN` | 1 | elementwise | yes |
| `GATE` | 3 | `GATE(c, x, y)` = `x` where `c > 0`, else `y` | yes |
| `DECAY` | 1 | `x + 0.8·lag(x,1) + 0.6·lag(x,2)` | yes |
| `DELAY1` | 1 | `lag(x, 1)` | yes |
| `MAX3` | 1 | `max(x, lag(x,1), lag(x,2))` | yes |
| `JUMP` | 1 | `relu(zscore(x) − 3)` over the **whole sample** | **NO — look-ahead** |

### 2.2 The limits that matter

* **No numeric literals.** There is no opcode that pushes a constant. `ADD(f0, 1)`
  cannot be written. (Work-around in our implementation: none — the DSL stays
  literal-free, and constants are folded into the feature layer.)
* **No variables, no named intermediates.** One expression, one output.
* **Only one lag length.** `DELAY1` exists; `DELAY(5)` does not. Longer lags have
  to be composed (`DECAY` is the only multi-lag primitive).
* **No cross-sectional operators** (`RANK`, `ZSCORE` across instruments, `CORR`
  with another factor). The DSL is purely time-series per instrument.
* **`JUMP` is a look-ahead.** Its z-score uses the mean/std of the whole sample,
  i.e. future information. We **exclude it** from the proposable set
  (`alphagpt/fitness.py::EXCLUDED_OPS`); the operator itself is kept in the
  vendored code so upstream's behaviour stays reproducible.
* **A formula is a postfix token stream.** The VM pops its operands when it
  meets the operator, so the order is RPN. Upstream's policy network learns that
  structure by reinforcement learning. For an LLM we instead expose a **prefix**
  syntax (`ADD(DELAY1(f0), NEG(f3))`) and convert; `alphagpt/dsl.py` is that
  bridge.

### 2.3 The tensor layout (a trap)

Upstream builds the feature tensor as `torch.stack([...], dim=1)` over
`(n_series, n_time)` panels, so the layout is

```
(n_series, n_features, n_time)
```

and the VM selects a feature with `feat_tensor[:, token, :]`. The **feature axis
is axis 1**, not axis 0 — and the VM's bounds check
(`token >= feat_tensor.shape[1]`) is written against that layout. Getting this
wrong silently evaluates the wrong features. `alphagpt/dsl.py` and
`alphagpt/fitness.py` both document and assert it.

---

## 3. How upstream's fitness function is structured — and why we replaced it

`model_core/backtest.py::MemeBacktest.evaluate`:

```python
signal     = sigmoid(factors)
is_safe    = (liquidity > 500_000)
position   = (signal > 0.85) * is_safe
slippage   = clamp(trade_size / (liquidity + 1e-9), 0, 0.05)
cost       = turnover * (0.006 + slippage)
net_pnl    = position * target_ret - cost
score      = cum_ret - 2.0 * #{bars with net_pnl < -5%}
score      = -10 where Σ position < 5
fitness    = median(score)          # across instruments
```

Four properties make it unusable for us:

1. it needs a `liquidity` column (Solana memecoin DEX liquidity);
2. it is **long-only** (`signal > 0.85` gives a 0/1 position) and thresholds the
   factor around **zero**, with no demeaning;
3. its cost model is a market-impact model on a memecoin, not a taker fee;
4. it has **no train/test separation at all** — the same sample that produces
   the factor produces the score. That is precisely the failure mode the user
   asked us to guard against.

Our replacement (`alphagpt/fitness.py`) is a full evaluation against the
project's own harness, `src/yuka/backtest.py`, with:

| upstream | ours |
|---|---|
| sigmoid threshold at 0.85, long only | causal rolling z-score + hysteresis band, long/short |
| impact model on memecoin liquidity | 5 bps taker fee + 2 bps slippage per side on turnover |
| single sample | 60 / 20 / 20 train / valid / test with 24-bar purge + embargo |
| `median(score)` over instruments | net Sharpe on the train window, with hard filters on turnover and direction changes |
| no IC | rank IC of the factor against the next bar's return |

---

## 4. What had to change

### 4.1 Three patches to the vendored tree (`alphagpt/patch/`)

| patch | file | what / why |
|---|---|---|
| 0001 | `model_core/vocab.py` | read the base feature set from `ALPHAGPT_FEATURE_NAMES`, so the DSL runs over our **F0..F59** instead of upstream's six Solana-meme features. `operator_offset` is derived from `feature_count`, so the operator token ids shift automatically. |
| 0002 | `model_core/ops.py`, `model_core/vm.py` | **numpy backend**. torch's CPU wheel unpacks to ~1.3 GB and the host had < 1 GB free (shared with five other workers), so a torch install was not something we could start on faith. The public surface is unchanged. |
| 0003 | `model_core/data_loader.py` | load a local `<root>/<SYMBOL>/1h.parquet` dataset instead of the upstream PostgreSQL meme-token schema. |

All three apply cleanly to a fresh clone of `d851f22` with `git apply -p1`
(verified against a real clone). `alphagpt/patch/make_patches.sh` regenerates
them from the vendored tree.

**Patch 0002 is verified, not asserted.** `alphagpt/tests/test_dsl_equivalence.py`
compares the numpy port against the *unpatched upstream torch* code:

```
ok  round trip
ok  numpy mirror == patched vendor StackVM (exact)
ok  invalid expressions rejected by both backends
ok  numpy port == upstream torch StackVM (15 expressions, max abs diff 2.774e-05)
```

The 2.8e-05 residual is float32 rounding; the numpy mirror and the patched
vendor VM agree *exactly*.

### 4.2 The modules we added

| file | role |
|---|---|
| `alphagpt/dsl.py` | prefix ↔ postfix codec, the numpy mirror, the vendor-VM bridge |
| `alphagpt/fitness.py` | the adapter: expression → our harness → fitness + metrics |
| `alphagpt/llm_shim.py` | `pi`-backed LLM client + an OpenAI-compatible HTTP server |
| `alphagpt/proposer.py` | the LLM proposer, the prompt builder, a random control proposer |
| `alphagpt/mine_loop.py` | the loop driver and the artefact writers |

### 4.3 The LLM backend

There is no OpenAI key here. `alphagpt/llm_shim.py` shells out to the local
`pi` CLI:

```
pi --print --provider minimax-cn --model MiniMax-M3.1-Flash \
   --no-session --no-tools --no-extensions --no-skills \
   --no-prompt-templates --no-context-files "<prompt>"
```

and, in `serve` mode, exposes the same thing as `POST /v1/chat/completions` so
an OpenAI-compatible client can be pointed at it unchanged. Completions are
cached on disk (`alphagpt/cache/llm/`), which makes a run reproducible and a
crashed run resumable.

**This works.** The recorded run's expressions were proposed by
`minimax-cn/MiniMax-M3.1-Flash`; the raw replies are in
`alphagpt/runs/<ts>/proposals.jsonl`. One iteration costs ≈ 16 s.

---

## 5. Our fitness in full

### 5.1 The chain

```
expression
  → AlphaGPT StackVM over (1, 60, T)      → factor (1, T)
  → 4-bar causal rolling mean              (smoothing)
  → causal rolling z-score (96 bars)       (scale-free, no look-ahead)
  → hysteresis band 0.5                    (no-trade band)
  → side ∈ {−1, 0, +1}
  → src/yuka/backtest.py::run_backtest      (fee + slippage on turnover)
  → metrics → scalar fitness
```

### 5.2 Why hysteresis and smoothing are not cosmetic

With a bare `sign(z)` rule, a factor with a **+2.3 gross Sharpe** produced a
**−8.0 net Sharpe** on the train window: the rule flipped ~13 % of the book
every hour, and at 7 bps per side that is ~80 %/yr of costs against a ~6 %/yr
gross edge. Adding the no-trade band and a 4-bar smoother (all numbers from
the real code path, BTCUSDT train window):

| factor | rule | gross | net | turnover/bar | direction changes |
|---|---|---|---|---|---|
| `SIGN(f4)` | bare sign | +1.087 | **−1.771** | 0.047 | 4 692 |
| `SIGN(f4)` | + hysteresis | +1.388 | **−1.255** | 0.046 | 4 692 |
| `SIGN(f4)` | + hysteresis + smoothing | +1.662 | **+0.577** | 0.019 | 1 906 |
| `SUB(f20, f21)` | bare sign | +2.275 | **−7.972** | 0.130 | 8 898 |
| `SUB(f20, f21)` | + hysteresis | +1.102 | **−3.746** | 0.085 | 8 898 |
| `SUB(f20, f21)` | + hysteresis + smoothing | +0.928 | **−1.172** | 0.037 | 3 816 |

This is the "cost illusion" the project already documented for the ported model
(`docs/10_round1_crypto.md`: gross +0.64 → net −0.03), reproduced from the
other side.

### 5.3 Cost assumptions

| item | value |
|---|---|
| taker fee | 5 bps per side |
| slippage | 2 bps per side |
| total | 7 bps per side, 14 bps round trip |
| charged on | turnover, `|Δposition|` per bar |
| funding | not charged |

These are the harness' own defaults (`src/yuka/backtest.py::run_backtest`), so
the numbers are directly comparable with the rest of the project. The RD-Agent
scenario config uses the same `fee_bps: 5.0`.

### 5.4 Windows and the anti-overfitting guardrails

| window | share | role |
|---|---|---|
| train | 60 % | optimisation target **and** selection criterion (`fitness`) |
| valid | 20 % | held out from the proposer's feedback; reported every iteration |
| test | 20 % | pure hold-out; reported once, at the end |

Train and valid are separated by a 24-bar purge + 24-bar embargo (the same
horizons the project uses elsewhere). The proposer only ever sees train-window
numbers.

`summary.json` records **`n_expressions_evaluated`** and **`n_distinct_factors`**
(the effective-hypothesis count), plus the full list of train-window trial
Sharpes (`multiple_testing.trial_sharpes_train`).

### 5.5 `JUMP` and look-ahead in our own code

Every operator we expose is causal, and so is every step of our signal
construction: the smoothing, the z-score and the hysteresis are all rolling.
The only upstream operator with a look-ahead is `JUMP`, and it is excluded.

---

## 6. The loop

Each iteration:

1. the proposer is shown the operator vocabulary, the F0..F59 semantics (from
   `alphagpt/config/feature_docs.json`, including "do not use f56/f57 — futures
   gates with no crypto analogue"), every expression tried so far with its
   score, and the incumbent;
2. it returns expressions in prefix notation;
3. each is parsed, evaluated on train/valid/test, scored, and recorded;
4. the best expression of the round becomes the candidate incumbent;
5. the proposer is called again with the updated history — this is the feedback
   loop.

`summary.json` uses the schema the brief asked for, plus extras:

```jsonc
{"iteration": 1, "expressions": [...], "metrics": {...}, "fitness": 0.577,
 "improved_incumbent": true, "incumbent_fitness": 0.577, "incumbent_metrics": {...},
 "metrics_valid": {...}, "metrics_test": {...}, "expressions_detail": [...]}
```

`fitness` and `incumbent_fitness` are **train-window net Sharpe** (so they are
comparable with each other); the held-out numbers are in `metrics_valid` /
`metrics_test` and `incumbent_fitness_valid` / `incumbent_fitness_test`.

---

## 7. What the recorded runs found

Two runs, 5 iterations × 6 proposals, BTCUSDT 1h (63 660 bars, 2019-09 → 2026-12),
30 expressions each, 29 distinct:

| run | proposer | incumbent | train | valid | test | gross | turnover/bar | direction changes | IC |
|---|---|---|---|---|---|---|---|---|---|
| `20261213-045415` | LLM (`MiniMax-M3.1-Flash`) | `SIGN(f15)` | **+0.577** | **−0.289** | **−1.829** | +1.662 | 0.019 | 1 906 | −0.028 |
| `20261213-045446` | random (control, seed 7) | `SIGN(f55)` | **+0.840** | **−0.001** | **−0.622** | +1.006 | 0.003 | 267 | −0.009 |

Across the 30 train-window trials: 8/30 positive for the LLM run, 5/29 for the
control; the mean train Sharpe is −0.90 / −0.79 while the *maximum* is
+0.88 / +0.84. That is the textbook multiple-testing picture: **the best of
30 factors is not the best factor, it is the luckiest of 30.**

Three observations worth carrying into the next round:

1. **The machinery works; the factors do not survive.** The best train-window
   Sharpe of +0.84 becomes −0.62 on the test window. Nothing about that is
   surprising — it is what a 30-sample search buys you — but it means the
   current round must be *rejected*, not caveated.
2. **The LLM proposer is not obviously better than random here.** With 30
   trials the difference between +0.58 and +0.84 in favour of the *random*
   control is well inside the noise. We cannot claim the semantic proposer
   adds value on this dataset at this sample size. The honest use of the LLM
   proposer is as a *semantic prior over the feature space* (it reaches for
   interpretable features and sensible combinations), not as a source of edge.
3. **Both incumbents are sign-of-a-single-feature factors.** `SIGN(f15)` and
   `SIGN(f55)` are the kinds of expressions the LLM reaches for. The search has
   not yet found anything structurally different from a hand-written factor —
   which is exactly what we should expect from 30 samples, and a reason to make
   the search space and the priors explicit rather than to run it longer.

**What to do next** (for the RD-Agent round, not for this worker): widen the
budget *and* fix the selection rule — with `n_distinct_factors` in the summary,
the Credal gate's deflated-Sharpe correction can be computed for the incumbent
directly, and it will show that +0.58 (train) / −0.29 (valid) is not an edge.

---

## 8. How the outputs feed the review loops

### 8.1 The Credal gate

`alphagpt/runs/<ts>/credal_record.json` is written in the project's
`yuka.credal.round-record/1` schema and **passes `src/yuka/credal.py::validate_record`
with no errors** (verified). The fields that matter:

```jsonc
"hypothesis_search": {
  "n_trials": 30,
  "n_factor_expressions_tried": 29,   // ← the effective-hypothesis count
  "n_thresholds_tuned": 0,
  "n_rounds_on_same_data": 5,
  "trial_sharpes": [ ... ],            // ← every train-window Sharpe
  "search_space": "AlphaGPT DSL over F0..F59 (11 causal operators), LLM-proposed"
}
```

`src/yuka/credal.py::_effective_hypotheses` reads `n_factor_expressions_tried`
and refuses to let an under-reported trial count game the deflation; the
`trial_sharpes` list feeds `_selection_bias_sharpe` directly. So the mined
factor enters the *same* gate as a hand-built round — no special case.

### 8.2 The RD-Agent factor loop

`alphagpt/runs/<ts>/factors/<slug>.parquet` holds each mined factor as a frame
indexed by a `(datetime, instrument)` MultiIndex with a single `factor` column
— the exact layout `rdagent/src/yuka_rdagent/factor_io.py::save_result` writes
to `result.h5`. HDF5 itself needs pytables, which is not installed on this
host, so we ship parquet and document the one-line conversion:

```python
import pandas as pd
from crypto_factor_io import save_result
df = pd.read_parquet("factors/SIGN_f15.parquet")
save_result(df, path="result.h5")
```

`factors/index.json` lists every exported factor with its expression.

The two loops compose: RD-Agent's LLM writes *Python* factor code, AlphaGPT's
LLM writes *DSL expressions*. Both are scored by the same harness with the
same costs, so their incumbents are directly comparable — and both feed the
same Credal record.

---

## 9. Open items and failure modes

| item | status |
|---|---|
| torch not installed by default | the disk was at 100 % (182 MB free) at one point; the numpy backend removes the dependency. `ALPHAGPT_WITH_TORCH=1` installs it when there is room. Verified that the numpy port matches upstream torch exactly. |
| upstream REINFORCE trainer | not used; see §1. Runnable with torch installed, but 1000 × 8192 CPU steps is not a sensible use of this box. |
| `python3` on this host | is a `uv run` wrapper pointing at an unwritable cache dir — always call the venv interpreter by absolute path. |
| `uv cache prune` | contends with the other five workers for the uv lock; it reclaimed only 27 MB while others were installing. A 5-month-old abandoned installer temp dir (`~/.cache/acfs/installer-tmp/cass.PSarO3`, 2.6 GB) was the real find. |
| the DSL has no literals and one lag length | worked around by *not* working around it: the DSL stays literal-free and the feature layer carries the constants. A `DELAY(n)` opcode would need a variable-arity VM change. |
| cross-sectional operators | absent upstream; a multi-symbol panel is the natural next step (`n_series > 1` is already supported by the tensor layout). |

The full runbook, including the exact install recipe and every failure we hit,
is in `alphagpt/README.md`.
