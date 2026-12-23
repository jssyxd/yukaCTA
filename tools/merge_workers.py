#!/usr/bin/env python3
"""Merge worker branches into the main branch, serially, with conflict detection.

Usage:
    python tools/merge_workers.py tdx-parse features data ...

Each argument is a job name whose worktree branch is `herd/<name>` under
`.herd-dispatch/worktrees/<name>`. Branches are merged in the given order; a conflict
aborts that merge (the branch is left untouched for manual resolution) and the script
continues with the remaining branches, reporting a summary at the end.

The script never rewrites history and never force-merges.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
JOBS_DIR = REPO / ".herd-dispatch" / "jobs"


def git(*args: str, cwd: Path = REPO) -> tuple[int, str, str]:
    proc = subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True, check=False
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def branch_has_work(job: str) -> tuple[bool, str]:
    """Return (has_commits_beyond_base, summary)."""
    code, out, _ = git("log", "--oneline", f"herd/{job}..HEAD")
    if code != 0:
        return False, "no branch"
    lines = [ln for ln in out.splitlines() if ln.strip()]
    return bool(lines), "; ".join(lines[:4])


def main(argv: list[str]) -> int:
    jobs = argv[1:]
    if not jobs:
        print(__doc__)
        return 2

    results: list[tuple[str, str, str]] = []
    for job in jobs:
        branch = f"herd/{job}"
        code, _, _ = git("rev-parse", "--verify", branch)
        if code != 0:
            results.append((job, "skipped", "branch does not exist"))
            continue

        has_work, summary = branch_has_work(job)
        if not has_work:
            results.append((job, "skipped", "no commits beyond base"))
            continue

        code, out, err = git("merge", "--no-ff", "-m", f"merge: {job}", branch)
        if code != 0:
            git("merge", "--abort")
            results.append((job, "CONFLICT", (err or out).splitlines()[0] if (err or out) else ""))
            continue

        files = git("diff", "--name-only", "HEAD~1", "HEAD")[1]
        results.append((job, "merged", f"{len(files.splitlines())} files; {summary}"))

    print("\n=== merge summary ===")
    for job, state, detail in results:
        print(f"{job:12s} {state:9s} {detail}")

    failed = [r for r in results if r[1] == "CONFLICT"]
    if failed:
        print("\nresolve conflicts in the listed worktrees, then re-run for those jobs only")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
