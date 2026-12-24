# Field guide — wave 5, RD-Agent factor mining

Durable learnings from the `w5-rdagent` worker (2026-12-24). Append-only.

## RD-Agent metric-name contracts (two of them, both fatal)

- `rdagent/scenarios/qlib/developer/feedback.py::process_results` builds
  `pd.DataFrame(result)` and then `rename(columns={"0": "Current Result"})`.
  That only matches a Series (or single-column frame) whose **name is the
  string `"0"`**. `None`, a nameless Series (column label `0`, an int), a dict
  and a frame with other column labels all make the rename a no-op, and the
  formatter then raises `KeyError: 'Current Result'` (resp. `'SOTA Result'`).
  The stock qlib path only survives by accident: mlflow metrics are
  round-tripped through `qlib_res.csv`, whose header is `0`. **Any** run whose
  experiment result is missing reaches the feedback step and dies there instead
  of reporting a failed round.
  Fix: `yuka_rdagent.bridge.process_results_robust` + `install_feedback_patch()`
  (runtime rebinding of the module global, so it survives a fresh clone and
  `rdagent/env/setup.sh`). Verified by `python -m yuka_rdagent.loop --check-feedback`,
  which asserts the unpatched function really does fail for the shapes it fixes.
- The **prompt** templates `scenarios.qlib.prompts:{hypothesis_and_feedback,
  last_hypothesis_and_feedback,sota_hypothesis_and_feedback}` index
  `experiment.result` with `1day.excess_return_without_cost.*` — a *different*
  name set from `IMPORTANT_METRICS` (`...with_cost...`). A result that only
  carries the `IMPORTANT_METRICS` names makes **round 2** die with a jinja
  `UndefinedError` before the LLM is called. Round 1 always works (empty
  trace), which is why the wave-3 run never hit it. Emit both name sets.

## RD-Agent loop facts

- Round 1 of a fresh run has **no based experiment**, so there is no SOTA and
  the round record's `improved_incumbent` was vacuously `true`; the ported
  yukaCTA model was only measured from round 2 on and never became the
  incumbent in `state.json`. `yuka_rdagent.loop.seed_incumbent` now measures
  the port up front and seeds `state.json` (`incumbent` + `baseline`).
- `FactorEmptyError` / `CoderError` are in `FactorRDLoop.skip_loop_error` with
  `skip_loop_error_stepname = "feedback"`, so raising `FactorEmptyError` from
  the bridge makes a bad round *skippable*; any other exception kills the whole
  run. Prefer `FactorEmptyError` when the coder produced no factor column.
- RD-Agent's own workspaces are hash-named dirs under `WORKSPACE_PATH`
  (`/home/da/.cache/rdagent/workspace`) and are **shared across runs** — copy
  per-round factor code from the evaluation context, not from that folder.
  (The old `copy_artifacts` read `RD_AGENT_WORKSPACE_PATH`, an env var that does
  not exist, so it silently copied nothing.)
- The factor data folder is scanned for `.h5`/`.md` only, and only the
  `..._debug` folder is scanned. `data_prep.write_factor_data_folder` writes
  `build_summary.json` into the non-debug folder *after* its stray-file cleanup:
  harmless today, but only by luck.
- `bridge._cfg()` resolves the scenario through `load_config()`, which honours
  `RDAGENT_SCENARIO_CONFIG` only — a `--config` run must export it or the
  bridge silently evaluates against the default scenario.

## Secrets

- RD-Agent's litellm backend logs its whole settings object at import,
  `openai_api_key='sk-...'` included, into stdout → `driver.log`. Redact before
  writing logs (`rdagent/run_loop.sh` pipes through `sed`; `tools/run_wave5_rdagent.py`
  redacts its captured stdout/stderr). `tools/check_no_secrets.py` passes on the
  wave-5 report tree after redaction.

## Results on pre-holdout Bybit 1h (2022-01-01 .. 2025-12-19T23:00:00Z)

- 10 RD-Agent rounds over BTCUSDT and ETHUSDT, 50 attempted factor expressions
  in `spec/trials/wave5_rdagent.jsonl`; every round Credal-**rejected**
  (deflated Sharpe, credal bounds, sample size, cost sensitivity, stability).
- ICs are 0.002–0.017; several factors have a positive *gross* Sharpe that turns
  negative at the declared 5 bp fee + 2 bp slippage. Cost, not signal, is the
  binding constraint at this factor granularity.
- The ported baseline is itself net-negative on this window (BTC OOS net Sharpe
  −0.991, ETH −0.145), so "beat the incumbent" is a low bar that no mined factor
  cleared in the incumbent-seeded runs.
