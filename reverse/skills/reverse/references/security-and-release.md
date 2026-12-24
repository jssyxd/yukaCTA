# Security and Release Reference

## Secrets

- Put credentials in environment variables or untracked `~/.config` files; never in the repo.
- Strip stale CLI env tokens before invoking tools that read a credential file (`env -u KAGGLE_API_TOKEN kaggle ...`).
- Before adding an HTML transcript, log or notebook: scan for token prefixes, `Authorization` headers, cookies and API keys; redact matched secrets.
- Run `tools/check_no_secrets.py` before every commit and push.
- If a secret was ever tracked or pushed, rotate it; removing the file is not enough.
- Do not print token values in command output.

## Artifact hygiene

- Do not commit the governed lake, raw venue dumps, virtualenvs, Kaggle model binaries unless small and intentional, or raw driver logs.
- Keep reports/result artifacts bounded; do not store full return arrays in every slice JSON if a pooled record already carries them.
- Store source `.pine` files only when open-source/licensed and publically retrievable; never redistribute protected/paid code.

## Git / GitHub

- Work in a clean snapshot if the local history contains stale secrets or unrelated experiment branches.
- Push only the clean snapshot to the public repository.
- Preserve the commit hash and file paths in the final report.
- Do not force-push shared branches or rewrite someone else's history.

## Release gate

- [ ] unit tests for touched modules pass;
- [ ] data contract passes;
- [ ] secret scan zero findings;
- [ ] holdout boundary unchanged and not read;
- [ ] trial ledger updated;
- [ ] README/report states observed results and annotations.
