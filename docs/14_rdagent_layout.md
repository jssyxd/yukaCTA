# Two folders named `rdagent` — what each one is

The repository contains two directories whose names are one word apart. They are **not**
alternatives to each other and they are **not** duplicates. This note says which is which,
so nobody (human or agent) wires the wrong one up.

| | `rdagent/` | `rdagent-crypto/` |
|---|---|---|
| what it is | a **bridge** into this project's validation loop | a standalone **deployment package** for RD-Agent on crypto |
| built by | the wave-1 RD-Agent worker | imported (2026-12-13) |
| scope | yukaCTA-specific | generic — knows nothing about yukaCTA |
| key files | `src/yuka_rdagent/{bridge,evaluator,loop,factor_io,records}.py` | `env/*.env`, `scripts/{bootstrap,doctor,env.sh,build_qlib_crypto}.py` |
| what it produces | `rdagent/runs/<ts>/iteration_<n>.json` — a `yuka.credal.round-record/1` document | a working RD-Agent + qlib install, a crypto qlib binary dataset, a health report |
| measured with | **our harness** (`src/yuka/backtest.py`) | qlib's own backtest, via the `rdagent4qlib` conda env |

## `rdagent/` — the yukaCTA bridge

Microsoft's RD-Agent drives a loop: **propose → implement → evaluate → feedback**. The
bridge in `rdagent/` makes that loop evaluate candidates with *this project's* machinery
instead of qlib's LightGBM-in-Docker backtest:

- the **data** is the crypto dataset in `data/` (see `docs/03_data.md`);
- the **features** are the ported `F0..F59` template (`src/yuka/features.py`);
- the **evaluation** is `src/yuka/backtest.py` — the same harness that the Credal reviewer
  (`src/yuka/credal.py`) scores, so a proposed factor is measured exactly the way the
  gate will judge it;
- the **output** is a round record the Credal reviewer consumes directly.

Run it:

```bash
bash rdagent/env/setup.sh                    # once
bash rdagent/run_loop.sh --iterations 3       # N propose→evaluate→feedback rounds
python tools/review_round.py rdagent/runs/<ts>/iteration_001.json
```

Why not qlib's own backtest? See *Why we do not use qlib's own backtest* in
`rdagent/README.md` — the short version: qlib's account cannot hold a short position, and
the CTA must be measured with the same cost/execution model the gate assumes.

## `rdagent-crypto/` — the deployment package

A self-contained install-and-operate kit for RD-Agent on crypto: layered environment
files (model / data / execution, one per concern), a bootstrap script, a doctor that
probes every endpoint, a credential verifier, and a CryptoHFTData → qlib-binary builder.

```bash
cd rdagent-crypto
cp env/90-local.env.example env/90-local.env   # the only file you fill in (not committed)
bash scripts/bootstrap.sh                       # conda + rdagent + qlib
bash scripts/env.sh python scripts/doctor.py    # 23 checks over vars, endpoints, models
bash scripts/env.sh python scripts/build_qlib_crypto.py --api --symbols BTCUSDT
```

Two things to know about it on this host:

- **The secrets live in `rdagent-crypto/env/90-local.env`**, which the folder's own
  `.gitignore` excludes. `env/90-local.env.example` is the tracked template. Nothing else
  in the repo should ever hold a key.
- **The code lives on the CIFS network share, the runtime directories live on local ext4.**
  `env/00-common.env` is the single switch:

  ```
  RDAGENT_ROOT=/home/da/桌面/iflow/yukaCTA/rdagent-crypto   # code (network share)
  RDAGENT_WORK=/home/da/rdagent-work                        # runtime (local ext4)
  RDAGENT_LOG=/home/da/rdagent-work/logs
  RDAGENT_CACHE=/home/da/rdagent-work/cache
  ```

  Parquet and qlib binaries on the network share are an order of magnitude slower, and the
  share does not support symlinks — which is why `uv venv` and `conda` must not be created
  inside the repository.

## Where the two meet

They are complementary, and the intended combination is:

`rdagent-crypto/` provides the **runtime** (conda envs, credentials, the qlib crypto
dataset, the LLM endpoints) → `rdagent/` provides the **yukaCTA-specific bridge** (the
feature template, the validation harness, the Credal round record) → `src/yuka/credal.py`
provides the **gate**.

Concretely: `rdagent-crypto/env/10-llm-primary.env` already points the LLM at MiniMax
`MiniMax-M3.1-Flash`, which is the same model `rdagent/config/` uses for the bridge, and
`rdagent-crypto`'s qlib dataset lands in the same `~/.qlib/qlib_data/` root that
`qlib_workflow/` uses. So the two share a model, a data root, and a qlib install.

The one thing they deliberately do **not** share is the measurement: `rdagent/` evaluates
with *our* harness, because that is the harness the Credal gate is calibrated against.
A factor scored by qlib's LightGBM backtest would not be comparable to the round records
the gate consumes.
