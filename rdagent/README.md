# RD-Agent (qlib factor scenario) on yukaCTA crypto data

This directory wires **microsoft/RD-Agent**'s quant (qlib) *factor* scenario to
this project's crypto dataset, our ported `F0..F59` feature template and our
own validation harness, and defines the machine-readable round record that the
Credal reviewer (`src/yuka/credal.py`) consumes.

* the loop RD-Agent runs: **propose → implement → evaluate → feedback**
* the LLM backend: **any OpenAI-compatible endpoint** (default: DeepSeek
  `deepseek-flash` = DeepSeek-V4.1-Flash)
* the measurement: **our harness** (`src/yuka/backtest.py`), *not* qlib's
  LightGBM-in-docker backtest — see *Why we do not use qlib's own backtest*
* the output: `rdagent/runs/<timestamp>/iteration_<n>.json`, a
  `yuka.credal.round-record/1` document plus RD-Agent extras

---

## 1. TL;DR

```bash
# once: build the environment (clone + patch + venv + deps)
bash rdagent/env/setup.sh

# run: N factor-loop iterations against the crypto dataset
bash rdagent/run_loop.sh --iterations 3

# review: hand the round records to the Credal reviewer
python tools/review_round.py rdagent/runs/<timestamp>/iteration_001.json
```

Useful overrides:

```bash
RDAGENT_DATA_ROOT=/home/da/桌面/iflow/yukaCTA/data   # dataset root
RDAGENT_SYMBOL=BTCUSDT                              # instrument
RDAGENT_VENV=/home/da/.cache/venvs/rdagent          # python env with RD-Agent
bash rdagent/run_loop.sh --iterations 5 --symbol ETHUSDT
```

---

## 2. Environment

### 2.1 What `rdagent/env/setup.sh` does

| step | what | why |
|---|---|---|
| 1 | `git clone --depth 1 https://github.com/microsoft/RD-Agent.git $RDAGENT_SRC` | the framework (v1.0.0, commit `484776c`) |
| 2 | `git apply rdagent/patch/*.patch` in that clone | 1 minimal patch (see §6) |
| 3 | `uv venv --python 3.11 $RDAGENT_VENV` | RD-Agent's `pyproject.toml` says `requires-python = ">=3.10"`; 3.11 is what we tested. **Never** create the venv inside the repo: the repo mount does not support symlinks |
| 4 | `uv pip install -r rdagent/env/requirements-rdagent.txt` | the *minimal* runtime set (see below) |
| 5 | `uv pip install --no-deps -e $RDAGENT_SRC` | RD-Agent itself, editable, **without** its own dependency pins (they pull mlflow / prefect / langchain / selenium / the Azure SDKs / datasets / torch) |
| 6 | smoke test | imports the loop and prints the resolved config |

Defaults: `RDAGENT_SRC=/home/da/.cache/src/rd-agent`,
`RDAGENT_VENV=/home/da/.cache/venvs/rdagent`,
`UV_CACHE_DIR=/home/da/.cache/uv` (the default uv cache points at
`/mnt/iflow-exec/rdagent-env/uv-cache`, which does not exist here).

### 2.2 Why not RD-Agent's `requirements.txt`

`requirements.txt` installs `mlflow`, `prefect`, `langchain`,
`langchain-community`, `selenium`, `datasets`, `azure.*`, `streamlit`,
`plotly`, `docker`, `webdriver-manager`, … and the *torch* extra lives in
`requirements/torch.txt`. The qlib factor loop imports none of them. On this
machine (≈2.7 GB free on `/` at the time of writing) the full set does not fit.
`rdagent/env/requirements-rdagent.txt` is the set that the factor scenario
actually needs.

Two pins matter:

* **`pandas==2.2.3`** — `pandarallel` 1.6.5 imports
  `pandas.core.window.expanding.ExpandingGroupby`, which pandas 3.x removed
  (`ImportError: cannot import name 'ExpandingGroupby'`). RD-Agent's factor
  runner imports `pandarallel` at module level, so *any* pandas ≥ 3 breaks the
  import of the scenario.
* **`litellm>=1.73`** — RD-Agent imports `get_valid_models` from litellm.

### 2.3 The qlib conda env that already exists (surprise, useful)

The machine has a prepared conda env `rdagent4qlib`
(`/home/da/.venvs/conda-envs/rdagent4qlib`, python 3.10, **qlib 0.9.8.dev26 +
torch 2.14.1+cpu**, 2.4 GB). RD-Agent's stock path would use it
(`QlibCondaEnv`), and the qlib worker has already dumped a qlib dataset at
`~/.qlib/qlib_data/crypto_1h` (hourly, `Freq = 60min`). So the *native* qlib
path is available on this machine — see §8 for when to use it. We only need the
env *name* in `$CONDA_DEFAULT_ENV` so that RD-Agent's `CondaConf` validates
(`conda_env_name` is a required string; `None` raises a `ValidationError`).

---

## 3. LLM backend

RD-Agent's LiteLLM backend reads

| what | env var | value we use |
|---|---|---|
| model | `LITELLM_CHAT_MODEL` | `openai/deepseek-flash` |
| key | `OPENAI_API_KEY` | `DEEPSEEK_API_KEY` from the environment (run_loop.sh loads it from `rdagent-crypto/env/90-local.env`) — **never stored in the repo** |
| base URL | `OPENAI_API_BASE` | `https://api.deepseek.com` |

The `openai/` prefix matters: it is what tells litellm to speak the OpenAI
wire format to a non-OpenAI host.

**Proxy gotcha.** The machine exports `ALL_PROXY=socks://127.0.0.1:7897/`.
litellm (httpx) cannot speak socks5 and dies with
`InternalServerError: OpenAIException - Unknown scheme for proxy URL
URL('socks://127.0.0.1:7897/')` — after 10 retries the loop dies with
"Failed to create chat completion after 10 retries". The driver unsets
`ALL_PROXY`/`all_proxy` (the plain `http_proxy`/`https_proxy` stay).

**Swapping the backend** (any OpenAI-compatible host, or a local vLLM):

```bash
export LITELLM_CHAT_MODEL="openai/<your-model>"
export OPENAI_API_BASE="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="whatever"
```

or edit `llm` in `rdagent/config/scenario.json`. `api_key_env` first reads an
environment variable of that name, then falls back to a provider name in
`~/.pi/agent/auth.json`.

Reasoning-style backends need room: `LITELLM_CHAT_MAX_TOKENS` is set to 4096
in the config; a small value can make a thinking model return an empty answer.

---

## 4. Data wiring

### 4.1 The dataset

`rdagent/config/scenario.json` → `data_root` (override: `RDAGENT_DATA_ROOT`).

```
$RDAGENT_DATA_ROOT/
  MANIFEST.json
  BTCUSDT/1h.parquet      # index: UTC bar-close time; columns open/high/low/close/volume/oi/funding
  ETHUSDT/1h.parquet
  SOLUSDT/1h.parquet
```

`data_root` is resolved by `src/yuka/data.py::load_bars` (same code the
harness uses), so the factor loop and the backtest see *the same bars*.

### 4.2 From our bars to RD-Agent's factor data folder

RD-Agent's qlib scenario does not read a dataset directly: it reads a
**factor data folder** that contains

* `daily_pv.h5` — a DataFrame with a `(datetime, instrument)` MultiIndex and
  `$`-prefixed columns (this is qlib's `D.features` layout), and
* `README.md` — the text the LLM sees as "the source data you can use".

Stock RD-Agent builds that folder **inside the qlib docker container**
(`rdagent/scenarios/qlib/experiment/utils.py::generate_data_folder_from_qlib`),
from the qlib binary dataset. We build it locally instead
(`yuka_rdagent.data_prep`):

| column | content |
|---|---|
| `$open $high $low $close $volume $factor` | the raw 1h bars (`$factor` = raw close; crypto has no adjustment factor) |
| `$F0 … $F59` | the **ported yukaCTA feature template**, computed with `src/yuka/features.py` on the same 1h bars |

The folder is written to `factor_data_folder` / `factor_data_folder_debug`
(defaults under `/home/da/.cache/rdagent/`), and RD-Agent is pointed at it
with `FACTOR_CoSTEER_data_folder` / `FACTOR_CoSTEER_data_folder_debug`.
RD-Agent *symlinks* those files into each factor workspace, so the workspace
must live on a filesystem with symlink support — the repo mount does **not**
have it, hence `WORKSPACE_PATH` points at `/home/da/.cache/rdagent/workspace`.

Two traps we hit:

* pandas **cannot store a tz-aware MultiIndex in HDF5**
  (`NotImplementedError: Saving a MultiIndex with an extension dtype is not
  supported`). The folder therefore stores **naive UTC** timestamps (like
  qlib's own `daily_pv_all.h5`), and `yuka_rdagent.factor_io.save_result`
  converts back. The LLM is told to use that helper.
* RD-Agent's data-folder description only understands `.h5` and `.md`; **any
  other file in the folder raises `NotImplementedError`** while building the
  scenario description. The data prep therefore deletes stray files.

### 4.3 What qlib layout RD-Agent expects (for the native path)

If you want RD-Agent's own qlib backtest instead of ours, RD-Agent expects a
**qlib binary dataset** at `~/.qlib/qlib_data/<name>` (the `provider_uri`),
dumpable with `qlib.data.dump_bin`. The qlib worker already produced
`~/.qlib/qlib_data/crypto_1h` (freq `60min`, region `us`, fields
`open/high/low/close/volume/vwap/factor/oi/funding`) plus
`qlib_workflow/dump_crypto_data.py` to rebuild it. The stock RD-Agent path
also wants `conf_baseline.yaml` / `conf_combined_factors.yaml` (shipped in the
clone) and reads metrics out of an **mlflow** recorder.

---

## 5. The factor-expression space

A factor is a **pandas expression over the 1h bars**, evaluated on the same
bars as the ported model, and it is expected to *combine the ported feature
prior with new expressions*.

The ported feature template is exposed as the columns `$F0 … $F59`:

| range | content (see `spec/crypto_feature_map.md`) |
|---|---|
| `$F0..$F6` | ATR-normalised momentum, 1/2/4/8/16/32/64 bars |
| `$F7..$F9` | mean reversion, 4/16/64 bars |
| `$F10..$F12` | channel position, 4/16/64 bars |
| `$F13`, `$F14` | fast/slow trend, acceleration |
| `$F15..$F27` | volatility / oscillator family |
| `$F28..$F55` | daily-close-derived vol-normalised momentum, efficiency ratios, open-interest and volume ratios |
| `$F56` | product id — **no crypto equivalent**; kept NaN and *marginalised* in the tree evaluator (`pid_mode="marginalize"`) |
| `$F57` | days-to-delivery analogue (UTC month end, `f57_mode="month_end"`) |
| `$F58`, `$F59` | month-of-year seasonality (sin/cos) |

So a proposed factor looks like (this is a real one from our run):

```python
# $F7 = 4-bar mean reversion; the factor is its 24-bar rolling mean,
# sign-flipped so that a *positive* value means "cheap vs. its own recent mean"
factor = -df["$F7"].rolling(24).mean()
```

or, in qlib expression syntax (the *formulation* the LLM writes):

```
Mean($F7, 24) * -1
```

Two things are deliberately kept apart:

* **the formulation** (qlib-style text) is what the LLM proposes and what is
  stored in the record;
* **the implementation** is pandas code the CoSTEER coder writes and executes
  locally (`python factor.py` in the workspace → `result.h5`).

The factor is turned into a position by `yuka_rdagent.evaluator`:

| config key | meaning |
|---|---|
| `signal.mode = "sign"` | long when the standardised factor is positive, short when negative (default) |
| `signal.mode = "quantile"` | long the top `signal.quantile`, short the bottom, flat in between |
| `signal.z_window` | look-back for the standardisation (`null` = whole in-sample window) |

`conf = |z| / 3` scales the position; the harness then applies its own
vol-target sizing, fee (5 bps) and slippage (2 bps).

### 5.1 The baseline / incumbent

The *baseline* experiment of every round is **the ported yukaCTA model itself**
(`src/yuka/signal_builder.py`, `pid_mode="marginalize"`), measured with the
same harness. So "did the new factor improve things?" is always measured
against the port, not against nothing.

Within one round, when the LLM proposes several factors, the **best one is
chosen on the in-sample window only** — the out-of-sample window is never used
for selection (`selection_used_oos: false` in the record, which the Credal
reviewer treats as mandatory).

---

## 6. The patch

`rdagent/patch/0001-factor-runner-use-local-crypto-evaluator.patch` — one
file, ~30 lines:

```
rdagent/scenarios/qlib/developer/factor_runner.py
  QlibFactorRunner.develop() gains an early exit:
      if os.environ["YUKA_RDAGENT_EVAL"]:  ->  yuka_rdagent.bridge.evaluate_experiment(self, exp)
```

**Why:** the stock runner hands the factor to qlib inside the qlib docker
image and reads IC / backtest metrics out of an mlflow recorder. That needs the
qlib binary dataset, a multi-GB image and torch, and it would measure the
factor with qlib's LightGBM portfolio — not with this project's execution
model. The bridge measures it with `src/yuka/backtest.py` and returns the
**same metric names** the feedback summarizer hard-codes
(`rdagent/scenarios/qlib/developer/feedback.py::IMPORTANT_METRICS`), so the
rest of the loop is untouched:

```
IC
1day.excess_return_with_cost.annualized_return
1day.excess_return_with_cost.max_drawdown
```

The `1day.` prefix is qlib's daily-bar naming; on our 1h bars we also emit
explicit `1h.*` aliases (`1h.net.sharpe`, `1h.net.max_drawdown`, …) and the
record keeps both.

The patch is **inert** unless `YUKA_RDAGENT_EVAL` is exported, so a fresh
clone without the patch still behaves like stock RD-Agent.

Apply it by hand with:

```bash
cd /home/da/.cache/src/rd-agent
git apply /path/to/yukaCTA/rdagent/patch/0001-factor-runner-use-local-crypto-evaluator.patch
```

(`rdagent/env/setup.sh` does this for you and is idempotent.)

---

## 7. The round record — `iteration_<n>.json`

One file per iteration, written to `rdagent/runs/<timestamp>/iteration_<n>.json`.
It is a **`yuka.credal.round-record/1`** document (the contract in
`spec/credal_review_contract.md`) — so `tools/review_round.py` consumes it
directly — plus these RD-Agent extras (the contract allows unknown keys):

| key | content |
|---|---|
| `iteration` | 1-based round number |
| `proposed_factors` | the factors the LLM proposed: `factor_name`, `factor_description`, `factor_formulation`, `variables` |
| `hypothesis` | the hypothesis text + reason |
| `implemented_code` | the code the CoSTEER coder actually ran (`factor.py`) |
| `feedback` | the LLM's own feedback for the round (observations, evaluation, new hypothesis, decision) |
| `metrics` | the full metric series of the round (`IC`, `1day.*`, `1h.*`, turnover, …) |
| `improved_incumbent` | `true` when this round's OOS net Sharpe beat the incumbent by more than `metric.min_improvement` |
| `incumbent_metrics` | the incumbent's metrics |
| `incumbent_iteration` | which iteration the incumbent came from |

Contract fields filled in by us:

* `strategy.bar_interval_minutes = 60`, `signal_lag_bars = 0`,
  `execution_price = "next_open"` — the factor is observed at bar *t*'s close
  and the harness fills at bar *t+1*'s open (no look-ahead, no extra lag).
* `data.is_period` / `data.oos_period` — chronological 70/30 split with
  `purge_bars = 24` and `embargo_bars = 24` around the boundary
  (`split` in the scenario config).
* `performance` — IS/OOS Sharpe, gross/net Sharpe, skew, kurtosis, wins,
  turnover, the cost ladder (0.5/1/1.5/2/3 × costs) and 8 OOS sub-windows.
* `hypothesis_search.n_trials` — the cumulative number of factor expressions
  evaluated on these bars; `trial_sharpes` — the per-trial **IS** Sharpes
  (the selection statistic). `selection_used_oos = false`.

`state.json` in the same directory keeps the incumbent and the trial history
across rounds (and across reboots).

---

## 8. When to use qlib's own backtest instead of ours

Our bridge measures a *factor as a signal* (sign/quantile mapping → position →
harness). RD-Agent's stock path measures a factor *as a feature* (qlib trains a
LightGBM on the factors and backtests the model). They answer different
questions. Use ours for factor screening and for producing Credal-gated round
records; use qlib's for "does a model trained on these factors beat a
benchmark?", and then re-measure the resulting model with our harness before
any claim is made (qlib's cost model is not our cost model — see
`qlib_workflow/config.yaml`).

---

## 9. Failure modes we hit (all of them are handled)

| symptom | cause | fix |
|---|---|---|
| `ValidationError: conda_env_name — Input should be a valid string [input_value=None]` | RD-Agent builds `CondaConf(conda_env_name=os.environ.get("CONDA_DEFAULT_ENV"))` | set `CONDA_DEFAULT_ENV=rdagent4qlib` (the driver does) |
| `ImportError: cannot import name 'ExpandingGroupby'` | pandas 3.x vs `pandarallel` | pin `pandas==2.2.3` |
| `InternalServerError: Unknown scheme for proxy URL URL('socks://127.0.0.1:7897/')` | litellm/httpx vs the socks5 `ALL_PROXY` | unset `ALL_PROXY`/`all_proxy` |
| `NotImplementedError: Saving a MultiIndex with an extension dtype is not supported` | tz-aware MultiIndex in HDF5 | store naive UTC; `yuka_rdagent.factor_io.save_result` converts |
| `NotImplementedError: file type <x> is not supported` | RD-Agent's data-folder description only handles `.h5`/`.md` | keep the folder to `daily_pv.h5` + `README.md` |
| `Operation not supported (os error 95)` when creating a venv | the repo mount has no symlinks | venv outside the repo (`/home/da/.cache/venvs/rdagent`) |
| symlink errors when linking the data into the workspace | same | `WORKSPACE_PATH` on the local disk |
| `Failed to create chat completion after 10 retries` | the proxy error above | unset the socks proxy |
| `AttributeError: Can't pickle local object 'run_loop.<locals>.YukaFactorRDLoop'` | RD-Agent pickles the loop; a nested class is not picklable | the subclass lives at module level |
| the loop's workspace lands in the repo and the repo has no symlinks | `RDAgentSettings.workspace_path` defaults to `cwd/git_ignore_folder/...` | `WORKSPACE_PATH` (note: **no** `RD_AGENT_` prefix — `RDAgentSettings` has no env prefix) |
| the whole run died mid-flight with no traceback | another process deleted `/home/da/.cache/venvs/*` while the loop was running | recreate with `rdagent/env/setup.sh` (≈1 min with a warm uv cache) and rerun |

---

## 10. Files

| path | what |
|---|---|
| `rdagent/env/setup.sh` | recreates the environment from scratch |
| `rdagent/env/requirements-rdagent.txt` | the minimal, pinned runtime set |
| `rdagent/config/scenario.json` | dataset root, symbol, split, costs, signal mapping, metric, LLM backend |
| `rdagent/run_loop.sh` | runs N iterations, writes `rdagent/runs/<ts>/iteration_<n>.json` |
| `rdagent/patch/0001-*.patch` | the single patch to RD-Agent |
| `rdagent/src/yuka_rdagent/config.py` | config loading + env overrides |
| `rdagent/src/yuka_rdagent/data_prep.py` | builds the factor data folder from our bars + features |
| `rdagent/src/yuka_rdagent/evaluator.py` | factor → signal → harness metrics (IC, Sharpe, drawdown, …) |
| `rdagent/src/yuka_rdagent/bridge.py` | the hook the patch calls (baseline + factor evaluation) |
| `rdagent/src/yuka_rdagent/loop.py` | the loop driver and the record writer |
| `rdagent/src/yuka_rdagent/records.py` | the `yuka.credal.round-record/1` builder |
| `rdagent/src/yuka_rdagent/factor_io.py` | `save_result` helper the LLM's factor code imports |
| `docs/06_rdagent.md` | findings: LLM backend, what the qlib scenario assumes, the loop contract, qlib/Credal integration |
