#!/usr/bin/env python3
"""Fail if tracked/unignored files contain known secrets or token patterns.

Reads the private env file only to collect exact secret values for comparison;
the values are never printed.  Run before publishing a snapshot.
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

PATTERNS = [
    re.compile(r"KGAT_[A-Za-z0-9]+"),
    re.compile(r"hf_[A-Za-z0-9]{8,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{8,}"),
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{6,}"),
    re.compile(r"AQ\.[A-Za-z0-9_.-]{8,}"),
]


def load_env_values(path: Path) -> list[str]:
    if not path.exists():
        return []
    vals = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$", line)
        if not m:
            continue
        name, val = m.group(1), m.group(2).strip().strip('"').strip("'")
        if any(k in name.upper() for k in ("KEY", "TOKEN", "SECRET", "PASSWORD")) and len(val) >= 12:
            vals.append(val)
    return vals


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--env-file",
        default="/home/da/桌面/iflow/rdagent-crypto (副本)/env/90-local.env",
    )
    args = ap.parse_args()
    values = load_env_values(Path(args.env_file))
    out = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        text=True,
    )
    bad: list[tuple[str, str]] = []
    for rel in out.splitlines():
        p = Path(rel)
        if not p.is_file():
            continue
        try:
            data = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for pat in PATTERNS:
            if pat.search(data):
                bad.append((rel, f"pattern:{pat.pattern[:40]}"))
                break
        else:
            for v in values:
                if v in data:
                    bad.append((rel, "exact-secret-value"))
                    break
    if bad:
        print(f"SECRET SCAN FAILED: {len(bad)} file(s)")
        for rel, why in bad:
            print(f"  {rel}: {why}")
        return 1
    print(f"SECRET SCAN PASS: {len(out.splitlines())} candidate files, 0 findings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
