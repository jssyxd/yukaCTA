# Kaggle CLI preflight (re-run 2026-12-22T15:51Z)

Status: read-only preflight complete. No dataset or kernel was created, uploaded, or mutated; no secret value is recorded here or in the repo.

## 1. CLI and auth discovery

- Binary: `/home/da/.local/bin/kaggle`; version **2.2.4** (every invocation prints a harmless `Warning: ... outdated ... 2.2.5`). Not upgraded during preflight.
- Credential files (mode `600`, outside repo):
  - `~/.kaggle/kaggle.json` — legacy file, `username: jssyxd`; contents not printed.
  - `~/.kaggle/access_token` — present, 38 bytes including trailing newline; token value not printed.
- Environment: `KAGGLE_API_TOKEN` is **set to a stale token** (value not printed); `KAGGLE_USERNAME` and `KAGGLE_KEY` are unset.
- Observed precedence: the environment variable `KAGGLE_API_TOKEN` overrides `~/.kaggle/access_token`. With the stale env var present, every authenticated command fails (`Authentication required to call the Kaggle API`, exit 1). With `env -u KAGGLE_API_TOKEN`, the file token is used and commands succeed.
- Effective API identity: kernels/datasets listed by `--mine` are authored by **`opclown1`** (not the legacy `jssyxd` in `kaggle.json`). Any new Kaggle `id`/`dataset_sources` metadata must use the `opclown1/...` owner observed from the API, not `jssyxd`.
- Required invocation pattern for all future calls (W2/W3):

```bash
env -u KAGGLE_API_TOKEN kaggle <command> ...
# or, in a shell where the new file token is exported:
# unset KAGGLE_API_TOKEN && export KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token)"
```

Do not echo or log token values; do not put tokens in kernel code, metadata, reports, or git.

## 2. Exact commands and results

| Command | Exit | Result |
|---|---:|---|
| `ls -l ~/.kaggle/` | 0 | `access_token` (600), `kaggle.json` (600) |
| env check for `KAGGLE_API_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY` | 0 | `KAGGLE_API_TOKEN` set; username/key unset |
| `kaggle --version` | 0 | `Kaggle CLI 2.2.4` + outdated warning |
| `env -u KAGGLE_API_TOKEN kaggle kernels list --mine` | 0 | table returned (default page 20 rows), author `opclown1` |
| `env -u KAGGLE_API_TOKEN kaggle kernels list --mine --page-size 200 --format csv` | 0 | **100 kernels** total |
| `kaggle kernels list --mine` (stale env) | 1 | `Authentication required to call the Kaggle API.` |
| `env -u KAGGLE_API_TOKEN kaggle quota` | 0 | table below |
| `env -u KAGGLE_API_TOKEN kaggle datasets list --mine` | 0 | **19 datasets** returned (not empty) |
| `kaggle datasets create/version`, `kaggle kernels push/status/output/list --help` | 0 | flags confirmed (see §4) |

Exact quota result (`env -u KAGGLE_API_TOKEN kaggle quota`) as of this run:

| resource | used | remaining | total | refreshAt |
|---|---:|---:|---:|---|
| GPU | 0.00h | **30.00h** | 30.00h | 2026-12-26T00:00:00 |
| TPU | 0.00h | **20.00h** | 20.00h | 2026-12-26T00:00:00 |

No SSL/network error occurred in this run; all read commands exited 0.

### Surprises

1. **`kaggle datasets list --mine` is not empty.** The earlier report said `No datasets found`; actual result is 19 datasets owned by `opclown1`, including recent `opclown1/smc-bybit-lake-r3-20261222`, `smc-bybit-lake-r2-20261222`, `smc-bybit-perps-lake-e2e-20261222`. Use a fresh smoke slug and do not assume an empty account.
2. **Owner mismatch**: `~/.kaggle/kaggle.json` says `jssyxd`, but `access_token` authenticates as `opclown1`. Use `opclown1` in metadata and verify with a list command before any creation.
3. Default `kaggle kernels list --mine` page size is 20; there are 100 kernels. Use `--page-size 200` when enumerating.
4. **Metadata filename**: CLI help text says `datasets-metadata.json` (plural), but the 2.2.4 implementation constant is `dataset-metadata.json`; `kaggle datasets create/version` requires `dataset-metadata.json`. Kernel metadata is `kernel-metadata.json`.
5. `enable_internet` defaults to **true** in 2.2.4 if omitted; metadata must explicitly set `"enable_internet": false` per plan.

## 3. Smoke-test plan (NOT RUN YET; mutating)

Purpose: prove `datasets create/version` + `kernels push` + dataset mount + output download works end to end before any official training. Use a tiny synthetic/non-evaluation dataset (no holdout rows, no real Bybit training window) for the mount smoke; W2 `ml-pipeline` then repeats with the real `train/val` dataset built by the feature pipeline.

### 3.1 Files required

`kaggle/smoke_dataset/smoke.parquet` — tiny synthetic parquet (e.g. 48 rows, known sha256, labelled non-eval; must not contain any holdout row).

`kaggle/smoke_dataset/dataset-metadata.json`:

```json
{
  "id": "opclown1/yukacta-wave3-smoke",
  "title": "yukaCTA Wave3 smoke",
  "licenses": [{"name": "CC0-1.0"}]
}
```

Constraints verified in 2.2.4: exactly one license; slug 6–50 chars; title 6–50 chars.

`kaggle/smoke_kernel/smoke_kernel.py` — imports `pandas`, `numpy`, `lightgbm`, `pyarrow`; reads `/kaggle/input/yukacta-wave3-smoke/smoke.parquet`; writes `/kaggle/working/smoke_result.json` with: status, dataset root/files, row count, columns/dtypes, min/max timestamp, sha256, pandas/numpy/lightgbm/pyarrow versions, and `max_ts_lt_holdout` assertion (for the W2 real dataset, holdout start = `2025-12-20T00:00:00Z`). Exits non-zero on any assertion failure.

`kaggle/smoke_kernel/kernel-metadata.json`:

```json
{
  "id": "opclown1/yukacta-wave3-smoke",
  "title": "yukacta-wave3-smoke",
  "code_file": "smoke_kernel.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": false,
  "enable_tpu": false,
  "enable_internet": false,
  "dataset_sources": ["opclown1/yukacta-wave3-smoke"],
  "competition_sources": [],
  "kernel_sources": [],
  "model_sources": []
}
```

Notes: title must be ≥5 chars; keep title so it slugifies to the same kernel slug to avoid the CLI warning. `enable_gpu`/`enable_tpu` false for CPU mount smoke (`--accelerator` overrides metadata if GPU is needed). `kaggle kernels push` uploads only the single `code_file`; any shared code must be packaged into the dataset or be a single file.

W2 real train/val dataset (separate, versioned): `kaggle/trainval_dataset/dataset-metadata.json` with id `opclown1/yukacta-wave3-trainval`, plus `train_val.parquet` and manifest/sha256; must physically exclude holdout rows.

### 3.2 Commands (mutating; do not run before approval)

```bash
# Preconditions: smoke.parquet + dataset-metadata.json + smoke_kernel.py + kernel-metadata.json exist.
env -u KAGGLE_API_TOKEN kaggle datasets create -p kaggle/smoke_dataset -t -r zip
env -u KAGGLE_API_TOKEN kaggle kernels push -p kaggle/smoke_kernel
env -u KAGGLE_API_TOKEN kaggle kernels status opclown1/yukacta-wave3-smoke
env -u KAGGLE_API_TOKEN kaggle kernels logs opclown1/yukacta-wave3-smoke
env -u KAGGLE_API_TOKEN kaggle kernels output opclown1/yukacta-wave3-smoke -p /tmp/yukacta_kaggle_smoke_out

# W2 real dataset version flow (later):
env -u KAGGLE_API_TOKEN kaggle datasets create -p kaggle/trainval_dataset -t -r zip
# subsequent refreshes:
env -u KAGGLE_API_TOKEN kaggle datasets version -p kaggle/trainval_dataset -t -r zip -m "<change note>"
```

`-t` (`--keep-tabular`) and `-r zip` preserve parquet/subdirectory layout (avoid CSV conversion). `kaggle kernels push` accepts optional `-t/--timeout` seconds and `--accelerator`.

### 3.3 Expected outputs

- `datasets create`: exit 0; private dataset URL/version 1 for `opclown1/yukacta-wave3-smoke`; visible in `kaggle datasets list --mine`.
- `kernels push`: exit 0; kernel version pushed for `opclown1/yukacta-wave3-smoke`.
- `kernels status`: output shows queued/running/complete with `complete` and no `error`; check status text, not only exit code.
- `kernels logs`: contains smoke marker and version prints; no network/auth errors.
- `kernels output`: exit 0; `/tmp/yukacta_kaggle_smoke_out/smoke_result.json` exists and matches local sha256/row count/schema; `max_ts_lt_holdout == true` for real train/val dataset.
- For W2 train/val: record dataset slug+version, file sha256, row count, min/max UTC, git commit in the manifest/ledger.

### 3.4 Credits and wall-clock expectations

- CPU smoke (`enable_gpu: false`, `enable_tpu: false`): consumes **0 GPU/TPU quota**; expected queue + run from a few seconds to a few minutes (tiny upload, <2 min kernel execution); no exact delay guarantee.
- Optional GPU smoke (`enable_gpu: true`): consumes GPU weekly quota; a ≤15 min run costs ≤0.25h of the currently available 30.00h GPU quota (refresh 2026-12-26T00:00:00). Prefer CPU for the mount/metadata smoke; run one GPU smoke only if formal training requires GPU, and record actual elapsed time.
- TPU remains unused (20.00h remaining); not needed for this LightGBM pipeline.

## 4. Known failure modes and mitigations

| Failure mode | Evidence / behavior | Mitigation |
|---|---|---|
| Stale env token | `KAGGLE_API_TOKEN` in shell overrides file; `kaggle kernels list --mine` exit 1 `Authentication required to call the Kaggle API` | Prefix `env -u KAGGLE_API_TOKEN` or export token read from `~/.kaggle/access_token` for the command; never print token |
| `SSLEOFError` / network/TLS | Reported earlier; **not observed** in this run (all read commands exit 0) | Re-run once after brief pause; capture command, timestamp, full traceback; if persistent record evidence and escalate to Gate 0; never silently fall back to local LightGBM training |
| No credentials in repo | Only `~/.kaggle/kaggle.json` and `~/.kaggle/access_token` (mode 600) exist; repo has no Kaggle secret | Keep secrets outside repo; `enable_internet: false`; never place tokens in kernel code/metadata/report/git; scan before commit |
| Wrong metadata filename | CLI help typo `datasets-metadata.json`; code constant is `dataset-metadata.json` | Use `dataset-metadata.json`; `kernel-metadata.json` for kernels |
| Owner/identity mismatch | Listings show author `opclown1`; `kaggle.json` username `jssyxd` | Use `opclown1/...` in metadata; verify with `--mine` listing before creation |
| Slug/version collision | 19 datasets and 100 kernels already exist under `opclown1` | Use fresh smoke slug; version real datasets explicitly; enumerate with `--page-size 200` |
| Dataset slug/title validation | Slug must be 6–50 chars; title 6–50; exactly one license | Validate metadata before upload |
| Kernel runtime failure | `kaggle kernels status` may still exit 0 while run failed | Inspect status text and `kaggle kernels logs`; record failed/timed-out trials in global trial ledger |
| Outdated CLI warning | 2.2.4 vs 2.2.5 on every command | Harmless; not upgraded during preflight; upgrade is a separate env change |

## 5. Non-mutation statement

No `datasets create/version`, `kernels push`, or other write API call was executed. No token value was printed or written to the repository. The only file written by this preflight is `reports/wave3/kaggle_preflight.md`.
