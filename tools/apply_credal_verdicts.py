#!/usr/bin/env python3
"""Join Credal verdict fields into a matrix stage table."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-table", required=True)
    ap.add_argument("--verdicts", required=True)
    args = ap.parse_args()

    verdicts = json.loads(Path(args.verdicts).read_text(encoding="utf-8"))
    items = verdicts.get("verdicts", [verdicts]) if isinstance(verdicts, dict) else verdicts
    by_path = {}
    for v in items:
        p = (v.get("provenance") or {}).get("record_path")
        if p:
            by_path[str(Path(p).resolve())] = v
    with open(args.stage_table, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    fields = list(rows[0].keys()) if rows else []
    for col in ("credal_verdict", "credal_s_worst", "credal_s_best", "credal_dsr", "credal_adjusted_p"):
        if col not in fields:
            fields.append(col)
    for row in rows:
        rr = row.get("round_record") or ""
        key = str(Path(rr).resolve()) if rr else ""
        v = by_path.get(key)
        if not v:
            continue
        row["credal_verdict"] = v.get("verdict")
        row["credal_s_worst"] = v.get("credal_sharpe_lower")
        row["credal_s_best"] = v.get("credal_sharpe_upper")
        row["credal_dsr"] = v.get("deflated_sharpe_probability")
        row["credal_adjusted_p"] = v.get("adjusted_p_value")
    with open(args.stage_table, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"joined {len(by_path)} verdicts into {len(rows)} rows of {args.stage_table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
