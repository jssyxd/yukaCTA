#!/usr/bin/env python3
"""CLI for the Credal review layer.

Reads one or more optimisation-round records (RD-Agent / AlphaGPT / harness output),
runs the credal reviewer, and writes a verdict JSON plus an optional human-readable
Markdown report.

Usage
-----
    python tools/review_round.py --input record.json --out verdict.json \
                                 [--report report.md]
    python tools/review_round.py --input a.json --input b.json \
                                 --out verdicts.json --report comparison.md
    python tools/review_round.py --batch rounds/ --out verdicts.json \
                                 --report comparison.md

Exit codes
----------
    0  every record was reviewed successfully
    1  at least one record failed the input contract (or could not be read)
    2  usage error (bad arguments)
    3  --fail-on-reject was given and at least one verdict is "reject"
    4  --fail-on-caution was given and at least one verdict is not "accept"

The reviewer itself is offline and deterministic: the same input file always yields
byte-identical verdict JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from yuka import credal  # noqa: E402

BATCH_VERDICT_SCHEMA = "yuka.credal.verdict-batch/1"


def _collect_inputs(inputs: List[str], batch_dir: str) -> List[str]:
    paths: List[str] = list(inputs)
    if batch_dir:
        if not os.path.isdir(batch_dir):
            raise SystemExit(f"error: --batch {batch_dir!r} is not a directory")
        for name in sorted(os.listdir(batch_dir)):
            if not name.endswith(".json"):
                continue
            full = os.path.join(batch_dir, name)
            if os.path.isfile(full):
                paths.append(full)
    if not paths:
        raise SystemExit("error: nothing to review (pass --input and/or --batch)")
    return paths


def _invalid_verdict(path: str, errors: List[str]) -> Dict[str, Any]:
    """A record that does not satisfy the input contract gets a verdict of its own."""
    return {
        "verdict": "invalid_record",
        "credal_sharpe_lower": None,
        "credal_sharpe_upper": None,
        "credal_sharpe_lower_name": credal.CREDAL_LOWER_NAME,
        "point_sharpe": None,
        "effective_hypotheses": None,
        "adjusted_p_value": None,
        "checks": [],
        "blocking_reasons": [
            "input_contract: the record does not satisfy "
            f"{credal.SCHEMA_VERSION} — " + "; ".join(errors)
        ],
        "evidence_gaps": [f"input_contract: {e}" for e in errors],
        "required_next_actions": [
            "fix the round record so that it satisfies the input contract "
            "(spec/credal_review_contract.md) and resubmit",
        ],
        "provenance": {
            "round_id": None,
            "source": None,
            "created_at": None,
            "record_path": path,
            "code_version": credal.CREDAL_VERSION,
            "schema_version": credal.SCHEMA_VERSION,
        },
    }


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="review_round.py",
        description="Credal review of optimisation-round records "
                    "(anti-overfitting / anti-hallucination gate).",
    )
    ap.add_argument("--input", action="append", default=[], metavar="RECORD",
                    help="path to a round record JSON (repeatable)")
    ap.add_argument("--batch", metavar="DIR",
                    help="review every *.json record in DIR")
    ap.add_argument("--out", metavar="VERDICT.json",
                    help="write the verdict JSON here")
    ap.add_argument("--report", metavar="REPORT.md",
                    help="write a human-readable Markdown report here")
    ap.add_argument("--min-oos-bars", type=int, default=credal.MIN_OOS_BARS_DEFAULT,
                    help=f"minimum OOS bars required to judge a record "
                         f"(default {credal.MIN_OOS_BARS_DEFAULT})")
    ap.add_argument("--fail-on-reject", action="store_true",
                    help="exit 3 if any verdict is 'reject' (CI gate)")
    ap.add_argument("--fail-on-caution", action="store_true",
                    help="exit 4 if any verdict is not 'accept' (strict CI gate)")
    ap.add_argument("--print", dest="print_verdict", action="store_true",
                    help="print the verdict JSON to stdout as well")
    args = ap.parse_args(argv)

    try:
        paths = _collect_inputs(args.input, args.batch)
    except SystemExit as exc:
        print(str(exc), file=sys.stderr)
        return 2

    verdicts: List[Dict[str, Any]] = []
    invalid = 0
    for path in paths:
        try:
            record = credal.load_record(path)
        except FileNotFoundError:
            print(f"error: no such file: {path}", file=sys.stderr)
            invalid += 1
            verdicts.append(_invalid_verdict(path, [f"file not found: {path}"]))
            continue
        except json.JSONDecodeError as exc:
            print(f"error: {path} is not valid JSON: {exc}", file=sys.stderr)
            invalid += 1
            verdicts.append(_invalid_verdict(path, [f"invalid JSON: {exc}"]))
            continue
        except credal.RecordValidationError as exc:
            print(f"error: {path} violates the input contract:", file=sys.stderr)
            for e in exc.errors:
                print(f"  - {e}", file=sys.stderr)
            invalid += 1
            verdicts.append(_invalid_verdict(path, exc.errors))
            continue
        verdict = credal.review_record(record, min_oos_bars=args.min_oos_bars)
        verdict["provenance"]["record_path"] = os.path.relpath(path, REPO_ROOT)
        verdicts.append(verdict)

    if len(verdicts) == 1:
        payload: Any = verdicts[0]
    else:
        payload = {
            "schema_version": BATCH_VERDICT_SCHEMA,
            "count": len(verdicts),
            "verdicts": verdicts,
        }

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, sort_keys=True, indent=2,
                                ensure_ascii=False) + "\n")
    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)) or ".", exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as fh:
            fh.write(credal.render_report(verdicts))
    if args.print_verdict or not args.out:
        print(json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False))

    if args.fail_on_reject and any(v["verdict"] == "reject" for v in verdicts):
        return 3
    if args.fail_on_caution and any(v["verdict"] != "accept" for v in verdicts):
        return 4
    if invalid:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
