#!/usr/bin/env python
"""Build spec/yuka_model.json from yukaCTA.txt.

Usage:  python tools/build_spec.py [SOURCE] [DEST]
Defaults: SOURCE = <repo>/yukaCTA.txt, DEST = <repo>/spec/yuka_model.json

Deterministic: the same input always produces byte-identical output.
Exits non-zero if anything could not be parsed or the expected counts do
not hold (the spec is still written, with meta.unparsed filled in).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "yuka"))

import parse as yuka_parse  # noqa: E402


def _check_ids(spec: dict) -> list[str]:
    problems = []
    fids = [f["id"] for f in spec["features"]]
    if fids != [f"F{i}" for i in range(60)]:
        problems.append(f"feature ids are not exactly F0..F59: {fids[:5]}... ({len(fids)} total)")
    tm = [t["id"] for t in spec["trees"] if t["role"] == "tmsum"]
    ts = [t["id"] for t in spec["trees"] if t["role"] == "tssum"]
    if tm != [f"TM{i}" for i in range(423)]:
        problems.append(f"TM ids not exactly TM0..TM422 ({len(tm)} total)")
    if ts != [f"TS{i}" for i in range(943)]:
        problems.append(f"TS ids not exactly TS0..TS942 ({len(ts)} total)")
    if spec["meta"]["n_trees"] != 1366:
        problems.append(f"n_trees = {spec['meta']['n_trees']} != 1366")
    if spec["meta"]["n_features"] != 60:
        problems.append(f"n_features = {spec['meta']['n_features']} != 60")
    return problems


def main(argv: list[str]) -> int:
    src = Path(argv[1]) if len(argv) > 1 else ROOT / "yukaCTA.txt"
    dst = Path(argv[2]) if len(argv) > 2 else ROOT / "spec" / "yuka_model.json"

    text = src.read_text(encoding="utf-8-sig")
    spec = yuka_parse.parse_formula_text(text, source_file=src.name)
    json_text = yuka_parse.dumps(spec)

    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json_text)

    problems = _check_ids(spec)
    for entry in spec["meta"]["unparsed"]:
        problems.append(f"unparsed: {entry['where']}: {entry['reason']}")

    print(f"wrote {dst} ({len(json_text)} bytes)")
    print(
        "counts: {n_features} features, {n_trees} trees ({n_tm} TM + {n_ts} TS)".format(
            **spec["meta"]
        )
    )
    if problems:
        print(f"FAILED: {len(problems)} problem(s)", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    print("ok: meta.unparsed == [] and all id sequences complete")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
