# AlphaGPT factor mining for the yukaCTA crypto project

This directory wires **AlphaGPT** (<https://github.com/imbue-bit/AlphaGPT>) into the
yukaCTA crypto project as an **automated factor miner**:

```
LLM proposes an expression  ->  AlphaGPT's DSL evaluates it over our F0..F59 features
                             ->  our own backtest scores it net of costs
                             ->  the proposer is told what was tried and how it scored
```

Everything runs against **our** data (`data/<SYMBOL>/1h.parquet`), **our** feature layer
(`src/yuka/features.py`) and **our** validation harness (`src/yuka/backtest.py`).
No qlib, no PostgreSQL, no OpenAI key.

---

## 0. TL;DR

```bash
# 1. environment (isolated venv, ~120 MB, no torch needed)
bash alphagpt/env/setup.sh

# 2. one mining loop: 5 iterations x 6 proposals against BTCUSDT 1h
bash alphagpt/run_loop.sh

# 3. read the result
RUN=$(ls -dt alphagpt/runs/*/ | head -1)
python -m json.tool "$RUN/summary.json" | head -60
```

Output lands in `alphagpt/runs/<UTC timestamp>/`:

| file | content |
|---|---|
| `summary.json` | the run summary (schema below) — **this is the deliverable** |
| `iteration_XXX.json` | one file per iteration (proposals, metrics, incumbent) |
| `proposals.jsonl` | the raw LLM replies (audit trail) |
| `best_factor.json` | the incumbent expression and its metrics |
| `credal_record.json` | the same round in the project's Credal record schema |
| `config.json` | the resolved configuration |
| `factors/` | every mined factor as parquet, indexed by `(datetime, instrument)` — the layout the RD-Agent factor loop expects |

Useful flags:

```bash
bash alphagpt/run_loop.sh --iterations 10 --proposals 8
bash alphagpt/run_loop.sh --symbol ETHUSDT
bash alphagpt/run_loop.sh --proposer random --seed 7      # offline control group
bash alphagpt/run_loop.sh --out /tmp/myrun
```

---

## 1. Install

### 1.1 The working recipe

```bash
bash alphagpt/env/setup.sh
```

which is equivalent to:

```bash
export UV_CACHE_DIR=/home/da/.cache/uv
uv python install 3.11
uv venv --python 3.11 /home/da/.cache/venvs/alphagpt
uv pip install --no-cache --python /home/da/.cache/venvs/alphagpt/bin/python \
    "numpy>=1.24" "pandas>=2.0" "pyarrow>=12" "tqdm>=4.66" "loguru>=0.7"
```

Notes that cost us time:

* **The venv lives outside the repo** (`/home/da/.cache/venvs/alphagpt`). The repo mount
  does not support symlinks and `uv venv` creates symlinks to the interpreter.
* **Python 3.11**, not 3.13: `uv python install 3.13` works, but numpy/pandas wheels
  for 3.13 were not resolvable for every dependency on the first attempt; 3.11 is
  already installed on this host and has wheels for everything we need.
* **`--no-cache`**: the shared uv cache is contended by the other five workers and the
  disk is small. `--no-cache` keeps our packages from being written twice.
* **`--check` mode**: `bash alphagpt/env/setup.sh --check` prints the interpreter version
  and which packages are present without installing anything.

### 1.2 torch: optional, and why it is off by default

Upstream AlphaGPT's `model_core` is written against torch, and upstream's
`requirements.txt` additionally pulls `sqlalchemy`, `asyncpg`, `solana`, `streamlit`,
`psycopg2` — none of which the DSL needs.

`torch`'s CPU wheel unpacks to **~1.3 GB**. On this host the disk had **under 1 GB free**
while the other workers were installing (it later recovered to ~8 GB), so a 1.3 GB
install is not something to start on faith.

Instead, **patch 0002 gives the expression DSL a numpy backend** with *identical*
semantics, and the equivalence test proves it against the real upstream torch code:

```
$ ALPHAGPT_UPSTREAM_TORCH=/tmp/agpt_upstream python alphagpt/tests/test_dsl_equivalence.py
ok  round trip
ok  numpy mirror == patched vendor StackVM (exact)
ok  invalid expressions rejected by both backends
ok  numpy port == upstream torch StackVM (15 expressions, max abs diff 2.774e-05)
```

To install torch anyway (needed only for upstream's **native REINFORCE trainer**, not for
the DSL):

```bash
ALPHAGPT_WITH_TORCH=1 bash alphagpt/env/setup.sh      # needs ~1.5 GB free
```

It installs from the resolved CPU wheel URL rather than `--index-url`, because uv's
"first-index" strategy prefers plain PyPI and resolves `torch==2.9.1+cpu` to
"not found" even though the file *is* on the pytorch index.

### 1.3 What is vendored, and what is patched

`alphagpt/vendor/AlphaGPT/` is a plain copy of upstream commit `d851f22`
(the nested `.git` was removed so the captain's merge carries the code).
The upstream tree in this directory **already has the patches applied**.

`alphagpt/patch/` holds the same changes as re-appliable diffs against a fresh clone:

```bash
git clone https://github.com/imbue-bit/AlphaGPT.git && cd AlphaGPT
git apply -p1 /path/to/alphagpt/patch/0001-vocab-feature-names-from-env.patch \
             /path/to/alphagpt/patch/0002-torch-free-numpy-backend.patch \
             /path/to/alphagpt/patch/0003-local-dataset-loader.patch
```

(verified: `git apply -p1 --check` passes on a fresh clone of `d851f22`).

| patch | file | what / why |
|---|---|---|
| 0001 | `model_core/vocab.py` | take the base feature set from `ALPHAGPT_FEATURE_NAMES` so the DSL can run over our F0..F59 instead of upstream's six Solana-meme features |
| 0002 | `model_core/ops.py`, `model_core/vm.py` | numpy backend, so the DSL runs without a 1.3 GB torch install |
| 0003 | `model_core/data_loader.py` | load a local `<root>/<SYMBOL>/1h.parquet` dataset instead of the upstream PostgreSQL meme-token schema |

`alphagpt/patch/make_patches.sh` regenerates the `.patch` files from the vendored tree.

---

## 2. The LLM backend (no OpenAI key needed)

`alphagpt/llm_shim.py` turns the local `pi` CLI into an LLM endpoint:

* **direct API** (what the mining loop uses) — `PiLLMClient.complete(prompt)` shells out to
  `pi --print --provider minimax-cn --model MiniMax-M3.1-Flash --no-session --no-tools ...`;
* **OpenAI-compatible HTTP server** — `python -m alphagpt.llm_shim serve --port 8123`
  exposes `POST /v1/chat/completions`, so any OpenAI client can talk to `pi`.

Both paths share an on-disk cache (`alphagpt/cache/llm/`, gitignored) keyed by a hash of
the request, so a run is reproducible and a crashed run resumes without re-paying for the
same completions. `--no-llm-cache` disables it.

Smoke test:

```bash
python -m alphagpt.llm_shim ask "Reply with exactly: PONG"
```

**Result: the LLM path works.** A real LLM (`minimax-cn/MiniMax-M3.1-Flash`) proposed the
expressions in the recorded run; the raw replies are in `alphagpt/runs/<ts>/proposals.jsonl`.
One iteration costs ~16 s of wall clock.

If the LLM is unavailable, `--proposer random` runs the identical machinery with a
deterministic random proposer (used as the control group in the recorded runs).

---

## 3. Data and feature wiring (decision (ii))

**We inject the ported yukaCTA feature layer (F0..F59) as AlphaGPT's base feature set.**

Why not (i) — let AlphaGPT evaluate raw OHLCV:

1. upstream's six features (`RET`, `LIQ_SCORE`, `PRESSURE`, `FOMO`, `DEV`, `LOG_VOL`) are
   Solana-memecoin specific and need a PostgreSQL liquidity/FDV schema we do not have;
2. mining over raw OHLCV throws away the feature prior the whole project is built on;
3. factors mined over F0..F59 are directly comparable with the ported model, so the
   Credal reviewer can put them in the same round record.

The chain is:

```
data/<SYMBOL>/1h.parquet
   -> src/yuka/data.py::load_bars          (63 660 closed 1h bars for BTCUSDT)
   -> src/yuka/features.py::compute_features   -> f0..f59
   -> (1, 60, T) tensor                     the layout AlphaGPT's StackVM expects
   -> StackVM.execute(postfix tokens)       -> (1, T) factor
```

`alphagpt/fitness.py` falls back to a self-contained feature builder if
`src/yuka/features.py` cannot be imported, and to a self-contained backtest if
`src/yuka/backtest.py` cannot be imported. Neither fallback was needed for the recorded
runs.

---

## 4. The fitness function

`alphagpt/fitness.py::CryptoFitness.evaluate(expr)` returns a scalar fitness plus a
metrics dict. The chain is:

```
expression -> factor (1, T) -> causal side series -> our harness -> metrics
```

**Factor to side** (all causal, no look-ahead):

1. smooth the factor with a 4-bar rolling mean;
2. z-score it against a **rolling** 96-bar mean/std (never the whole sample);
3. threshold with a **hysteresis** (no-trade) band of 0.5: go long at `z >= 0.5`, short at
   `z <= -0.5`, otherwise keep the current side.

Step 3 matters a lot. With a bare `sign(z)` rule a factor with a **+2.3 gross Sharpe**
still loses money to fees, because it flips ~13 % of the book every hour. Hysteresis and
smoothing are what turn a gross edge into a net edge — on `SIGN(f4)` they move the net
Sharpe from **-1.77** (bare sign) / **-1.26** (hysteresis only) to **+0.58**.

**Cost assumptions** (identical to the project's harness defaults, so the numbers are
comparable with `docs/10_round1_crypto.md`):

| item | value |
|---|---|
| taker fee | **5 bps per side** |
| slippage | **2 bps per side** |
| total | **7 bps per side, 14 bps round trip** |
| applied to | turnover, `|Δposition|` per bar |
| funding | **not charged** (the harness supports it; our 60-minute crypto bars carry a funding column we do not use here) |

**Windows** (the anti-overfitting guardrail):

| window | share | role |
|---|---|---|
| train | 60 % | the optimisation target **and** the selection criterion (`fitness`) |
| valid | 20 % | held out from the proposer's feedback; reported per iteration |
| test | 20 % | pure hold-out; reported once, at the end |

Train and valid are separated by a **24-bar purge + 24-bar embargo** so no label window
straddles a boundary. The proposer only ever sees train-window numbers.

**Fitness scalar** = net Sharpe on the train window, with two hard filters that encode the
project's "cost illusion" guardrail: fewer than 30 direction changes, or turnover above
0.5 per bar, yields `-1000 + sharpe` instead of the Sharpe.

**Metrics returned**: `sharpe`, `gross_sharpe`, `max_drawdown`, `turnover`, `n_trades`,
`n_sign_flips`, `ic` (rank IC of the factor against the next bar's return), `total_return`,
`ann_vol`, `sortino`, `calmar`, `hit_rate`, `profit_factor`, `exposure`, `n_bars`.

> `n_trades` comes from the harness and counts *bars with non-zero turnover* (almost
> every bar, because of volatility targeting). `n_sign_flips` is our honest count of how
> often the factor actually changed its mind, and it is what the `min_sign_flips` filter
> uses.

---

## 5. The loop and the summary schema

`alphagpt/mine_loop.py` runs `N` iterations. Each iteration:

1. the proposer is shown the operator vocabulary, the F0..F59 semantics, the expressions
   tried so far with their scores, and the incumbent;
2. it returns expressions in prefix notation (`ADD(DELAY1(f0), NEG(f3))`);
3. each is parsed, evaluated, scored, and recorded;
4. the best expression of the round becomes the candidate incumbent.

`summary.json` schema (`yuka.alphagpt.mining-summary/1`):

```jsonc
{
  "schema_version": "yuka.alphagpt.mining-summary/1",
  "run_id": "20261213-045026",
  "symbol": "BTCUSDT",
  "proposer": "llm",              // or "random"
  "iterations": [
    {
      "iteration": 1,
      "expressions": ["DECAY(f20)", "SIGN(f15)", ...],
      "metrics": { ... },          // train window, best expression of the round
      "fitness": 0.577,            // train-window net Sharpe of that expression
      "improved_incumbent": true,
      "incumbent_fitness": 0.577,  // train-window net Sharpe of the incumbent
      "incumbent_metrics": { ... },

      // extras
      "metrics_valid": { ... }, "metrics_test": { ... },
      "incumbent_fitness_valid": -0.289, "incumbent_fitness_test": -1.829,
      "n_expressions": 6, "n_valid_expressions": 6,
      "expressions_detail": [ ... ],       // every proposal, with its metrics
      "n_expressions_evaluated_total": 30,
      "n_distinct_factors_total": 29
    }
  ],
  "n_expressions_evaluated": 30,   // every candidate that was scored
  "n_distinct_factors": 29,        // the effective-hypothesis count
  "incumbent": { "expression": "SIGN(f15)", "fitness": 0.577, ... },
  "final_holdout": { "train_fitness": ..., "valid_fitness": ..., "test_fitness": ... },
  "cost_assumptions": { ... },
  "multiple_testing": { "n_expressions_evaluated": 30, "n_distinct_factors": 29,
                         "trial_sharpes_train": [ ... ] },
  "environment": { ... }
}
```

**The two numbers the Credal reviewer needs** are `n_expressions_evaluated` and
`n_distinct_factors`. `src/yuka/credal.py::_effective_hypotheses` reads
`hypothesis_search.n_factor_expressions_tried` and derives the effective hypothesis
count from it, so `credal_record.json` (written next to `summary.json`) carries it in the
exact field the reviewer expects, together with `trial_sharpes` for the deflated-Sharpe
calculation.

---

## 6. Plugging in a different fitness

`CryptoFitness` is the only place that knows how a factor is scored. To change the
objective:

1. edit `_backtest()` / `_fitness_from()` in `alphagpt/fitness.py` (or change the
   `costs`, `signal` and `fitness` blocks in `alphagpt/config/alphagpt.json`);
2. if you want to use a *different* validation module (e.g. `src/yuka/validation.py`'s
   `walk_forward` / `monte_carlo` / `white_hat_tests`), call it from `_backtest()` and
   merge its output into the metrics dict — the summary schema does not change;
3. if you want to score a *portfolio* of factors rather than one, extend `evaluate()` to
   accept a list and keep the same return shape.

---

## 7. Failure modes we hit

| symptom | cause | fix |
|---|---|---|
| `uv pip install torch` pulled ~2.5 GB of `nvidia-*` wheels and died with an I/O error | uv resolved `torch` from PyPI (the CUDA build) | pin the `+cpu` local version **and** install from the resolved wheel URL |
| `torch==2.9.1+cpu` → "no solution found" | uv's first-index strategy prefers PyPI over the pytorch index | install from the wheel URL (`ALPHAGPT_TORCH_WHEEL_URL`) |
| `uv cache prune` hung for 300 s | another worker held the uv lock | wait, or use `--force`; the cache is shared |
| `setup.sh` exited silently after "installing torch" | `set -o pipefail` + `grep \| head -1` → grep died with SIGPIPE | use `grep -m1` |
| the wheel URL was not found | the index encodes `+` as `%2B` | URL-encode the needle |
| disk at 100 % (182 MB free) | a 5-month-old abandoned `cass` installer temp dir held 2.6 GB | removed `/home/da/.cache/acfs/installer-tmp/cass.PSarO3` |
| every mined factor had a good **gross** Sharpe and a catastrophic **net** Sharpe | the bare `sign(z)` rule churns ~13 % of the book per hour | hysteresis band + 4-bar smoothing (see §4) |
| `git add alphagpt/vendor/AlphaGPT` created a gitlink, not files | the vendor tree had its own `.git` | remove the nested `.git`, then add the files |
| `rm` of the nested `.git/objects/pack/*` failed with an I/O error | the repo mount is flaky | retry; it succeeded on the second attempt |
| `python3` on this host is a `uv run` wrapper with a broken cache dir | `UV_CACHE_DIR` points at an unwritable path | always call the venv interpreter by absolute path |

---

## 8. File map

```
alphagpt/
  README.md                 this file
  env/setup.sh              isolated-venv recipe (+ --check, + optional torch)
  run_loop.sh               CLI wrapper for the mining loop
  fitness.py                expression -> our backtest -> fitness + metrics
  dsl.py                    prefix <-> postfix codec, numpy evaluator
  llm_shim.py               pi-backed LLM client (+ OpenAI-compatible server)
  proposer.py               LLM / random proposers, prompt builder
  mine_loop.py              the loop driver
  config/alphagpt.json      mining configuration
  config/feature_docs.json  F0..F59 semantics (fed to the LLM prompt)
  patch/000{1,2,3}-*.patch  minimal, re-appliable upstream patches
  patch/make_patches.sh     regenerates the patches from the vendored tree
  tests/test_dsl_equivalence.py   numpy port vs upstream torch
  vendor/AlphaGPT/          upstream clone (patched)
  runs/<timestamp>/         run artefacts (summary.json is the deliverable)
```

---

## 9. What we found (details in `docs/07_alphagpt.md`)

* **AlphaGPT is not an LLM-driven framework.** Its "GPT" is a small causal transformer
  trained by REINFORCE on a reward from `MemeBacktest` — a policy search, not a semantic
  proposer. The LLM proposer in `alphagpt/proposer.py` is therefore *ours*; the DSL, the
  VM and the expression grammar are upstream's.
* **The DSL has 12 operators and no literals, no variables and no time-series functions
  beyond `DELAY1`.** `JUMP` is a look-ahead (whole-sample z-score) and is excluded.
* **The recorded runs find train-window Sharpes of +0.58 (LLM) and +0.84 (random
  control) that collapse to -0.29 / -0.00 on the validation window and -1.83 / -0.62 on
  the test window.** With 30 expressions tried, that is exactly what the multiple-testing
  correction predicts. The machinery works; the factors do not survive.
