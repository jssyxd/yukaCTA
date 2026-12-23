# 06 — RD-Agent (quant scenario) on yukaCTA crypto data

**Status:** working. The qlib factor loop runs end-to-end (propose → implement →
evaluate → feedback) with a **real LLM** (MiniMax-M3.1-Flash, OpenAI-compatible)
and emits a Credal-contract round record per iteration.

Runbook: [`rdagent/README.md`](../rdagent/README.md).
Code: `rdagent/src/yuka_rdagent/`. Patch: `rdagent/patch/`.

---

## 1. What was built

| piece | what it does |
|---|---|
| `rdagent/env/setup.sh` | clones microsoft/RD-Agent, applies our patch, builds a python-3.11 venv with the *minimal* runtime set |
| `rdagent/config/scenario.json` | one JSON file: dataset root, symbol, split, costs, signal mapping, metric, LLM backend |
| `rdagent/src/yuka_rdagent/data_prep.py` | builds RD-Agent's *factor data folder* (`daily_pv.h5` + `README.md`) from our 1h crypto bars and the ported `F0..F59` template |
| `rdagent/src/yuka_rdagent/evaluator.py` | turns a factor into a position and measures it with **our harness** (`src/yuka/backtest.py`): IC, net/gross Sharpe, drawdown, turnover, cost ladder, sub-windows |
| `rdagent/src/yuka_rdagent/bridge.py` | the hook the patch calls; also measures the **baseline = the ported yukaCTA model** |
| `rdagent/src/yuka_rdagent/loop.py` | drives RD-Agent's own `FactorRDLoop` and writes `iteration_<n>.json` |
| `rdagent/src/yuka_rdagent/records.py` | builds the `yuka.credal.round-record/1` document |
| `rdagent/patch/0001-*.patch` | one file, ~30 lines: `QlibFactorRunner.develop` gets an early exit to our evaluator |

---

## 2. The LLM-backend situation

**There is no OpenAI key, and we do not need one.** RD-Agent's LiteLLM backend
speaks any OpenAI-compatible endpoint; the model id must carry the `openai/`
prefix so litellm uses the OpenAI wire format.

What works on this machine:

| option | verdict |
|---|---|
| **MiniMax via `https://api.minimaxi.com/v1`** (key from `~/.pi/agent/auth.json`, provider `minimax-cn`) | **works.** `openai/MiniMax-M3.1-Flash`, ~10–30 s per call, supports `response_format={"type":"json_object"}` (RD-Agent's `json_mode=True` needs it). It is a *reasoning* model: give it ≥4096 max tokens or it returns an empty answer |
| MiniMax's Anthropic-compatible endpoint (`https://api.minimaxi.com/anthropic/v1/messages`) | works too, but RD-Agent's LiteLLM backend expects the OpenAI shape |
| HuggingFace token (FULL ACCESS) | usable for datasets/models, but **not** for a chat endpoint here: no GPU, 8 cores, ~3 GB free RAM — a local 7B model is not viable, and HF's serverless inference is deprecated/rate-limited |
| a local mock OpenAI server | unnecessary — we have a real endpoint |
| **stock qlib docker path** | needs the qlib image (multi-GB, no disk) — see §5 |

Two environment traps (both handled by `rdagent/src/yuka_rdagent/loop.py`):

1. `ALL_PROXY=socks://127.0.0.1:7897/` — litellm/httpx cannot speak socks5:
   `InternalServerError: Unknown scheme for proxy URL URL('socks://127.0.0.1:7897/')`.
   The driver unsets `ALL_PROXY`/`all_proxy` (http/https proxy stay).
2. `CONDA_DEFAULT_ENV` must be set: RD-Agent builds
   `CondaConf(conda_env_name=os.environ.get("CONDA_DEFAULT_ENV"))` and a `None`
   name is a `ValidationError`. The machine has a prepared conda env
   `rdagent4qlib` (python 3.10, qlib 0.9.8.dev26, torch 2.14.1+cpu).

**Swapping the model** = change `llm` in `rdagent/config/scenario.json`
(`model`, `api_base`, `api_key_env`) — nothing else changes.

---

## 3. What RD-Agent's qlib scenario assumes, and what we changed

| RD-Agent's assumption | reality here | our adaptation |
|---|---|---|
| the factor source data is a **qlib binary dataset** dumped inside the qlib docker container (`daily_pv_all.h5`, daily bars, Chinese-market instruments) | our data is **1h crypto bars** in parquet (`data/<SYM>/1h.parquet`) | we build the same *file layout* locally (`daily_pv.h5` + `README.md`), so the LLM, the CoSTEER coder and the data-description generator all work unchanged (`yuka_rdagent.data_prep`) |
| the factor is a **feature** for a qlib LightGBM model; metrics come from an mlflow recorder (`IC`, `1day.excess_return_with_cost.*`) | we want the factor measured **as a signal** with *our* execution model (position at bar *t*, fill at bar *t+1*'s open, fee + slippage, purged IS/OOS) | one patch: `QlibFactorRunner.develop` → `yuka_rdagent.bridge.evaluate_experiment`; the bridge returns the **same metric names** so the feedback summarizer is untouched |
| the factor code runs in the qlib docker container | our factor code runs **locally**: `python factor.py` in the workspace (this part is already local in stock RD-Agent) | `FACTOR_CoSTEER_python_bin` = our venv python; `WORKSPACE_PATH` on a symlink-capable disk |
| the workspace is `cwd/git_ignore_folder/RD-Agent_workspace` | the repo mount **has no symlinks** and RD-Agent symlinks the data files into each workspace | `WORKSPACE_PATH` → `/home/da/.cache/rdagent/workspace` (note: `RDAgentSettings` has *no* env prefix — the variable is `WORKSPACE_PATH`, not `RD_AGENT_WORKSPACE_PATH`) |
| factors are expressed in **qlib expression syntax** (`Ref(Mean($close,5),1)/$close`) and evaluated by qlib's expression engine | no qlib in the loop | the *formulation* stays qlib-style text (that is what the LLM proposes and what the record stores), while the *implementation* is pandas over the same columns — `$F0..$F59` (the ported template) plus `$open/$high/$low/$close/$volume` |
| pandas can write a tz-aware MultiIndex to HDF5 | it cannot (`NotImplementedError`) | the data folder stores **naive UTC**; `yuka_rdagent.factor_io.save_result` converts and writes `result.h5` — the LLM is told to use it |
| the data folder may contain anything | the description generator only understands `.h5` and `.md` | the data prep deletes stray files |
| pandas ≥ 3 works | `pandarallel` (imported at module level by the factor runner) breaks on pandas ≥ 3 | pin `pandas==2.2.3` |
| `mlflow`, `prefect`, `langchain`, `selenium`, `datasets`, `azure.*` are needed | none of them are imported by the factor scenario | minimal requirements file (≈30 packages instead of ≈120) |

---

## 4. The factor-loop contract

### 4.1 What RD-Agent does per round

```
propose    LLM (hypothesis gen)      -> a factor hypothesis (text + reason)
exp_gen    LLM (hypothesis2experiment)-> 1..n factor tasks {name, description, formulation, variables}
coding    CoSTEER coder               -> factor.py in a workspace; executed locally;
                                        result.h5 = (datetime, instrument) x 1 column
running   our bridge                  -> factor -> position -> harness -> metric series
feedback  LLM (summarizer)            -> observations / evaluation / new hypothesis / decision
```

The metric series the feedback step consumes must contain the three names
RD-Agent hard-codes (`feedback.py::IMPORTANT_METRICS`):

```
IC
1day.excess_return_with_cost.annualized_return
1day.excess_return_with_cost.max_drawdown
```

We emit them (qlib's daily-bar names, kept for compatibility) **plus** explicit
`1h.*` aliases and the harness' own metric set.

### 4.2 The round record — `rdagent/runs/<ts>/iteration_<n>.json`

A `yuka.credal.round-record/1` document (see `spec/credal_review_contract.md`),
so `tools/review_round.py` consumes it as-is. Extra (contract-allowed) keys:

```jsonc
{
  "schema_version": "yuka.credal.round-record/1",
  "round_id": "rdagent-btcusdt-iter001",
  "source": "rd-agent",
  "strategy": {"bar_interval_minutes": 60, "signal_lag_bars": 0,
               "execution_price": "next_open", "name": "...", "description": "..."},
  "data":     {"is_period": {...}, "oos_period": {...}, "n_bars_is": ..., "n_bars_oos": ...,
               "purge_horizon_bars": 24, "embargo_horizon_bars": 24, "oos_returns": [...]},
  "performance": {"sharpe_is_annual": ..., "sharpe_oos_annual": ..., "gross_sharpe_annual": ...,
                  "net_sharpe_annual": ..., "turnover_per_bar": ..., "cost_sensitivity": [...],
                  "subwindows": [...]},
  "hypothesis_search": {"n_trials": 3, "n_factor_expressions_tried": 3,
                        "n_rounds_on_same_data": 1, "n_features_selected": 60,
                        "selection_used_oos": false, "trial_sharpes": [...]},

  // --- RD-Agent extras ---
  "iteration": 1,
  "proposed_factors": [{"factor_name": "...", "factor_description": "...",
                        "factor_formulation": "Mean($F7, 24) * -1", "variables": {...}}],
  "hypothesis": {...},
  "implemented_code": {"factor.py": "..."},
  "feedback": {"observations": "...", "hypothesis_evaluation": "...", "decision": true},
  "metrics": {"IC": ..., "1day.excess_return_with_cost.annualized_return": ..., "1h.net.sharpe": ...},
  "improved_incumbent": false,
  "incumbent_metrics": {...},
  "incumbent_iteration": null
}
```

### 4.3 The honesty rules we baked in

* **selection never touches OOS**: when a round proposes several factors, the
  best one is chosen on the **IS** Sharpe; the OOS window is only read once, at
  the end. `hypothesis_search.selection_used_oos = false`.
* **the trial count is cumulative** across rounds (`n_trials`,
  `n_factor_expressions_tried`), and `trial_sharpes` holds the per-trial **IS**
  Sharpes, so the Credal deflator sees the real search size.
* **the baseline is the port itself**: the ported yukaCTA model
  (`pid_mode="marginalize"`) is measured with the same harness in every round,
  so "improved" means "beats the port", not "beats nothing".
* **costs are always in the record**: 5 bps fee + 2 bps slippage per side, and
  a 0.5/1/1.5/2/3× cost ladder.
* **the round count is part of the record** (`n_rounds_on_same_data`,
  `same_bars_reused_across_rounds = true`) — every round re-uses the same bars,
  which is exactly what the deflator needs to know.

---

## 5. Integration with the qlib worker

The qlib worker owns the qlib dataset and the multi-round experiment recorder
(`qlib_workflow/`). It has already produced
`~/.qlib/qlib_data/crypto_1h` (hourly, `Freq = 60min`, region `us`) from the
same parquet files, with `qlib_workflow/dump_crypto_data.py` to rebuild it.

Three ways the two pieces fit together:

1. **Our path (default).** RD-Agent proposes factors; we measure them with our
   harness and emit Credal records. The qlib dataset is not needed at all.
   Use this for factor screening and for every round that has to survive the
   Credal gate.
2. **qlib-native path (available).** The conda env `rdagent4qlib` (qlib
   0.9.8 + torch cpu) and the qlib dataset are both present, so
   `MODEL_CoSTEER_env_type=conda` + `YUKA_RDAGENT_EVAL` unset would run
   RD-Agent's stock path (`qrun conf_combined_factors.yaml`, mlflow recorder).
   It answers a *different* question (a model trained on the factors), it needs
   the qlib image's `mlflow`/`tables` inside the conda env, and its cost model
   is not ours — so anything it produces must be re-measured with our harness
   before it can be claimed.
3. **Shared factor values.** Both paths consume the same `daily_pv.h5`
   (bars + ported features). If the qlib worker wants the factors we mined,
   they are in `rdagent/runs/<ts>/workspaces/*/factor.py` and in the
   `proposed_factors[].factor_formulation` of each record.

Recommendation: keep the RD-Agent rounds on our harness (path 1), and use the
qlib path only to answer "does a model over these factors beat LightGBM on the
ported template?", then re-measure.

---

## 6. Integration with the Credal review step

The reviewer already exists (`src/yuka/credal.py`, `tools/review_round.py`,
`spec/credal_review_contract.md`) and is strict about honesty. Wiring:

```bash
# after a run
for f in rdagent/runs/<ts>/iteration_*.json; do
  python tools/review_round.py "$f" --out "rdagent/runs/<ts>/$(basename "$f" .json).verdict.json"
done
```

What the reviewer will check on our records and what it will find:

| check | our record |
|---|---|
| `record_validity` | ok (we fill the whole contract) |
| `purged_embargo_integrity` | ok: `is_period.end` → `oos_period.start` gap ≥ purge + embargo (24 + 24 bars) |
| `data_snooping` / deflated Sharpe | `n_trials` grows with the rounds; `trial_sharpes` gives the dispersion |
| `look_ahead` | `signal_lag_bars = 0` **with** `execution_price = "next_open"` → consistent (the factor is observed at bar *t*'s close, the fill is at bar *t+1*'s open) |
| `cost_sensitivity` | we provide the 0.5–3× ladder |
| `stability` | 8 OOS sub-windows |
| `sample_size` | ~19k OOS bars — fine |

The one thing the reviewer cannot check for us: **whether the LLM's factor code
contains look-ahead**. The coder writes pandas over the bar frame; a factor
that peeks at a future bar would pass our harness (the harness only controls
*positions*, not the factor's inputs). Two mitigations we can add later:
(a) run the project's white-hat battery (`src/yuka/validation.py`) on the
factor's own code, and (b) instruct the coder in the prompt to use only
backward-looking windows (the "no look-ahead" rule is in the scenario prompt
already, but the LLM does not always obey). **This is the biggest remaining
risk in the loop and should be the next thing we harden.**

---

## 7. What this means for the project

The port is *correct* but does not transfer (round 1: gross Sharpe +0.64, net
−0.03 on BTCUSDT; the honest `marginalize` F56 setting gives +0.26 gross /
−0.50 net; the alpha Sharpe is +0.20 with p = 0.34 against a turnover-matched
null — see `docs/10_round1_crypto.md`, `docs/11_round2_edge_decomposition.md`).

That verdict does **not** say "there is no factor in this feature space". It
says the *ported GBDT* does not transfer. The factor-mining loop is the right
next step, and this is what it needs to be measured with:

* the ported 60 features as the **feature prior** (`$F0..$F59`), with the
  two features that have no crypto meaning (`F56` product id, `F57`
  delivery countdown) handled explicitly — `F56` is NaN + marginalised,
  `F57` is the UTC month-end analogue;
* the project's harness as the measuring instrument, so the numbers are
  comparable with the port's own round records;
* the Credal reviewer as the gate, with the honest search-size block.

---

## 8. Open items

1. **Look-ahead hardening of the generated factor code** (highest priority).
2. Multi-round runs are slow: each round costs 1 hypothesis call + 1
   experiment call + N coder calls (N ≤ `CoSTEER_max_loop` = 10) + 1 feedback
   call. A 3-round run is minutes, not hours; a 20-round sweep should run in
   the background.
3. The `signal.mode = "quantile"` mapping is implemented but not exercised in
   the evidence run.
4. The qlib-native path (§5.2) is *available* but untested end-to-end here.
5. The knowledge base (`CoSTEER_knowledge_base_path`) is not enabled: each
   round starts from scratch instead of reusing successful factor code.
