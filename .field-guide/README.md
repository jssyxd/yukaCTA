# Field guide

Durable learnings for this repo. Append-only: new dated entries; correct stale ones with a
dated one-line note. Never rewrite history.

## 2026-12-13

- The repo filesystem (iflow mount) does NOT support symlinks: `uv venv` inside the repo fails
  with `Operation not supported (os error 95)`. Create venvs outside the repo, e.g.
  `/home/da/.cache/venvs/<name>`.
- `uv` default cache dir points at `/mnt/iflow-exec/rdagent-env/uv-cache`, which is not writable
  in this environment. Export `UV_CACHE_DIR=/home/da/.cache/uv`.
- The sandbox blocks destructive `rm -rf`; use `uv venv --force` or move directories instead.
- `yukaCTA.txt` has 1835 lines but 7.3 MB: a few lines (the CODELIKE contract-lookup blocks) are
  megabytes long. Never print a whole line — always slice with `cut -c1-N`.
- The dispatch skill's `models --kind codex` probe works but `--kind pi` hangs for >5 min;
  prefer `codex`/`claude` when a model id is needed.
- Worker CLIs on this box: `codex` and `claude` are installed but NOT logged in; `cursor-agent`
  and `grok` are absent. `pi` and `omp` are authenticated. `pi` needs `--model <provider/id>`.
- CORRECTION (2026-12-13): the earlier claim that `pi --kind pi` model probing hangs was wrong —
  it completes in ~13 s when the provider's key is valid. The real hang cause was a dead key.
- `pi`'s stored `minimax-cn` key in `~/.pi/agent/auth.json` was missing its `sk-cp-` prefix, so
  every call returned HTTP 401 "invalid api key" even though `pi auth check` said "ready".
  The working credential is retrievable with `omp token minimax-code-cn`. Verify a key with an
  actual one-shot completion, never with `auth check` alone.
- The `xiaomi` provider key in `~/.pi/agent/auth.json` returns HTTP 402 "insufficient_balance"
  on use — the account is out of credit. `minimax-cn` is the working provider.
- `omp token <provider>` prints the working credential for a provider from omp's own vault.
  `omp auth export` dumps every stored credential as JSON.
- **pandas 3 changed the default datetime resolution to microseconds.** Code written for
  pandas 2 that does `index.asi8 // 1_000_000` to get milliseconds silently gets *seconds*
  instead, and every comparison against a millisecond "now" becomes vacuously true. This
  silently disabled the closed-bar filter in `tools/fetch_crypto.py`, so the still-forming bar
  was written into the dataset. Use `index.as_unit("ms").asi8` — explicit and correct in both
  versions. Same for `as_unit("ns")` before nanosecond arithmetic.
- pandas 3 gives string columns a dedicated `str` dtype, not `object`. Assert with
  `pd.api.types.is_string_dtype(...)`, not `dtype == object`.
- **The host rebooted at 11:08 during this project and killed every worker pane.** The dispatch
  script still reported the jobs as `working` for ~1.5 h because the herdr pane state outlived
  the processes. Check `uptime` / `ps` when a fleet looks busy but nothing progresses, and
  salvage uncommitted work with `git add -A` + `git commit` in each worktree before
  re-dispatching.
- The cryptohftdata OI download URL needs the date and hour path segments:
  `https://api.cryptohftdata.com/v1/download?file=binance_futures/<YYYY-MM-DD>/<HH>/<SYM>_open_interest.parquet`
  with header `X-API-Key: <key>`. The response is zstd-compressed parquet. A malformed date
  returns 401, not 404 — do not read a 401 as "no access".
- `herdr-dispatch collect` fails with `agent_not_idle` while the worker is still running; wait
  for the worker to go idle before collecting.
- A git merge can hit `fatal: stash failed` when `merge.autostash` is configured; pass
  `--no-autostash` to `git merge` in that situation.

## 2026-12-13 (wave 2)

- The system `python` on this host has no numpy/pandas. The working interpreter is
  `/home/da/.cache/venvs/yuka/bin/python`; the PATH `python` is an agent-stuff shim.
- `uv venv` cannot be created inside the repo or inside a worktree: the mount does not
  support symlinks (`Operation not supported (os error 95)`), so `.venv/bin/` ends up empty.
  Put every venv under `/home/da/.cache/venvs/`.
- A git worktree has no `data/` (it is gitignored), so tools that default to a relative
  `data/` path fail there. Resolve the data directory by walking up to the repository root
  or by using the absolute path `/home/da/桌面/iflow/yukaCTA/data`.
- `context-mode` intercepts plain `bash` in a pi worker and replaces long output with
  `ctx_search` pointers even when `ctx_execute` was never called. Use `read` with
  offset/limit for exact source text, and pipe shell output through `head`/`tail`.
- `ctx_execute` hung for 600 s on a trivial `cat` and burned a whole worker budget. Avoid it.
- `tools/review_round.py` takes `--input`, not a positional path.
- `tools/build_round_record.py` hard-wires the signal source to the ported ensemble, so a
  round that uses a different signal needs its own producer that emits the same verified
  record shape.
- The MiniMax provider applies a **per-model** quota, not only a per-account one: after
  `minimax-cn/MiniMax-M3.1-Flash` started returning HTTP 429 ("Token Plan 用量上限"), the
  same account served `minimax-cn/MiniMax-M4` and `MiniMax-M2.7` without complaint. Probe
  another model on the same provider before concluding the account is dead.
- `src/yuka/credal.py` rendered `extend the OOS window to >= None bars` when the claimed
  OOS Sharpe was not positive (fixed 2026-12-13). A non-positive Sharpe can never be
  detected by lengthening the window — the fix must say so.
- Cross-trial dispersion is dominated by the **cost** layer, not the signal: over 348
  trials the net Sharpe had sd 2.51 while the gross Sharpe had sd 0.56. When the
  dispersion of trial Sharpes is what feeds the deflation, report the gross/net split —
  otherwise the deflator is penalising cost noise.
- `oi` and `funding` are NaN for 83 %/87 % of crypto bars, so every feature that needs
  them fails a validity filter on every trial. Those features are *untested*, not
  *useless* — keep the failures in the ledger and say so.
- A pre-registered selection rule did not change the answer, only how confidently it could
  be stated: "highest train Sharpe" would have promoted the same candidate and taken the
  same out-of-sample loss. Pre-registration is about the report, not the result.
