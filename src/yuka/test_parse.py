#!/usr/bin/env python
"""Self-contained tests for the yukaCTA TDX parser.

Run with:   python src/yuka/test_parse.py
No pytest needed -- plain ``assert`` statements.

The file covers three things:

1. unit level: tokenizer / recursive-descent parser / node-grammar conversion
2. hand-checked trees: a couple of small formulas whose every branch is
   spelled out by hand, evaluated through :func:`yuka.parse.eval_node`
3. a cross-check of *every* parsed tree against the original TDX source
   expression, using an independent evaluator (TDX semantics, not the node
   grammar), over random feature vectors including NULL/missing features.

Environment variable ``YUKA_FULL_CHECK=0`` limits part 3 to a random sample of
trees (default: all 1366).
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import parse as yuka  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _tree_of(expr: str) -> dict:
    return yuka.parse_tree_body(expr)


def _find_node(node: dict, predicate) -> dict | None:
    if predicate(node):
        return node
    for side in ("left", "right"):
        child = node.get(side)
        if isinstance(child, dict):
            hit = _find_node(child, predicate)
            if hit is not None:
                return hit
    return None


# ---------------------------------------------------------------------------
# 1. tokenizer / parser units
# ---------------------------------------------------------------------------


def test_tokenize() -> None:
    toks = yuka.tokenize("F36<=1.3864404642412975")
    assert [t[1] for t in toks] == ["F36", "<=", "1.3864404642412975"]
    assert [t[0] for t in toks] == ["ident", "op", "num"]

    toks = yuka.tokenize("ISNULL(F56)")
    assert [t[1] for t in toks] == ["ISNULL", "(", "F56", ")"]

    toks = yuka.tokenize("a-b+c")
    assert [t[1] for t in toks] == ["a", "-", "b", "+", "c"]

    # negative literals
    ast = yuka.parse_expression("-1.5")
    assert ast == ("neg", ("num", "1.5"))


def test_parse_arithmetic_precedence() -> None:
    ast = yuka.parse_expression("1+2*3")
    assert ast == ("bin", "+", ("num", "1"), ("bin", "*", ("num", "2"), ("num", "3")))

    ast = yuka.parse_expression("(1+2)*3")
    assert ast == ("bin", "*", ("bin", "+", ("num", "1"), ("num", "2")), ("num", "3"))

    ast = yuka.parse_expression("1-2-3")
    assert ast == ("bin", "-", ("bin", "-", ("num", "1"), ("num", "2")), ("num", "3"))


def test_parse_set_form() -> None:
    expr = "(((((F56=7)+(F56=8))+((F56=9)+((F56=10)+(F56=12))))+((F56=13)+(F56=14)))>0)"
    node = _tree_of("IFELSE(IFELSE(ISNULL(F56),0," + expr + "),0.1,0.2)")
    # the outer IFELSE condition *is* the in-set test
    assert node["type"] == "in_set"
    assert node["feature"] == "F56"
    assert [float(v) for v in node["values"]] == [7.0, 8.0, 9.0, 10.0, 12.0, 13.0, 14.0]
    assert node["null_branch"] == "right"
    assert float(node["left"]["value"]) == 0.1
    assert float(node["right"]["value"]) == 0.2


def test_exact_number_literals() -> None:
    node = _tree_of("IFELSE(IFELSE(ISNULL(F36),1,F36<=1.3864404642412975),0.1,0.2)")
    assert node["type"] == "cond"
    assert node["op"] == "<="
    assert node["threshold"].raw == "1.3864404642412975"
    # the leaf keeps the source spelling too
    assert node["left"]["value"].raw == "0.1"
    assert node["right"]["value"].raw == "0.2"


# ---------------------------------------------------------------------------
# 2. hand-checked trees
# ---------------------------------------------------------------------------

HAND = (
    "IFELSE(IFELSE(ISNULL(F36),1,F36<=1.5),"
    "IFELSE(IFELSE(ISNULL(F56),0,(((F56=1)+(F56=2))+((F56=3)+(F56=4)))>0),10,20),"
    "IFELSE(IFELSE(ISNULL(F39),0,F39<=-0.25),30,40))"
)


def test_hand_checked_tree_structure() -> None:
    node = _tree_of(HAND)
    assert node["type"] == "cond"
    assert node["feature"] == "F36"
    assert node["op"] == "<="
    assert node["null_branch"] == "left"  # ISNULL(F36) -> 1 -> true branch

    left = node["left"]
    assert left["type"] == "in_set"
    assert left["feature"] == "F56"
    assert [float(v) for v in left["values"]] == [1.0, 2.0, 3.0, 4.0]
    assert left["null_branch"] == "right"  # ISNULL(F56) -> 0 -> false branch
    assert left["left"]["type"] == "leaf" and float(left["left"]["value"]) == 10.0
    assert left["right"]["type"] == "leaf" and float(left["right"]["value"]) == 20.0

    right = node["right"]
    assert right["feature"] == "F39"
    assert right["op"] == "<="
    assert right["null_branch"] == "right"
    assert float(right["left"]["value"]) == 30.0
    assert float(right["right"]["value"]) == 40.0


def test_hand_checked_tree_evaluation() -> None:
    node = _tree_of(HAND)

    # F36 missing -> ISNULL -> left subtree; F56 missing -> ISNULL -> right
    assert yuka.eval_node(node, {}) == 20.0
    # F36 missing, F56 in the set -> 10
    assert yuka.eval_node(node, {"F56": 3}) == 10.0
    # F36 missing, F56 not in the set -> 20
    assert yuka.eval_node(node, {"F56": 9}) == 20.0
    # F36 <= 1.5 -> left; F56 = 1 -> in set -> 10
    assert yuka.eval_node(node, {"F36": 0.0, "F56": 1}) == 10.0
    # F36 <= 1.5 -> left; F56 = 9 -> not in set -> 20
    assert yuka.eval_node(node, {"F36": 1.5, "F56": 9}) == 20.0
    # F36 > 1.5 -> right; F39 missing -> ISNULL -> right -> 40
    assert yuka.eval_node(node, {"F36": 2.0}) == 40.0
    # F36 > 1.5 -> right; F39 <= -0.25 -> left -> 30
    assert yuka.eval_node(node, {"F36": 2.0, "F39": -0.25}) == 30.0
    # F36 > 1.5 -> right; F39 > -0.25 -> right -> 40
    assert yuka.eval_node(node, {"F36": 2.0, "F39": 0.0}) == 40.0
    # exact threshold boundary
    assert yuka.eval_node(node, {"F36": 1.5, "F56": 2}) == 10.0


def test_hand_checked_tree_matches_source() -> None:
    node = _tree_of(HAND)
    for feats in (
        {},
        {"F56": 3},
        {"F36": 1.0, "F56": 2},
        {"F36": 9.0, "F39": -1.0},
    ):
        assert yuka.eval_source_expression(HAND, feats) == yuka.eval_node(node, feats)


# ---------------------------------------------------------------------------
# 3. whole-file cross-check (source expression vs parsed node grammar)
# ---------------------------------------------------------------------------

SOURCE = ROOT / "yukaCTA.txt"
TREE_RE = None


def _random_feats(rng: random.Random, feature_ids: list[str]) -> dict:
    feats: dict = {}
    for fid in feature_ids:
        roll = rng.random()
        if roll < 0.15:
            continue  # missing / NULL feature
        if fid == "F56":
            feats[fid] = float(rng.randint(0, 25))
        elif fid == "F57":
            feats[fid] = float(rng.randint(-200, 200))
        else:
            feats[fid] = round(rng.uniform(-20.0, 20.0), 6)
    return feats


def test_full_file_cross_check() -> None:
    if not SOURCE.exists():
        print(f"  (skipped: {SOURCE} not found)")
        return

    import re

    tree_re = re.compile(r"^((?:TM|TS)(\d+)):=((.*));\s*$")
    text = SOURCE.read_text(encoding="utf-8-sig")
    lines = text.splitlines()

    feature_ids = [f"F{i}" for i in range(60)]
    rng = random.Random(20261212)

    n_checked = 0
    n_vectors = 12
    for line in lines:
        m = tree_re.match(line.rstrip())
        if not m:
            continue
        tid, body = m.group(1), m.group(3)
        node = yuka.parse_tree_body(body, where=tid)
        ast = yuka.parse_expression(body)
        for _ in range(n_vectors):
            feats = _random_feats(rng, feature_ids)
            src_val = yuka.eval_source_ast(ast, feats)
            node_val = yuka.eval_node(node, feats)
            assert src_val == node_val, (
                f"{tid}: mismatch for {feats}: source={src_val} node={node_val}"
            )
        n_checked += 1
    assert n_checked == 1366, f"expected 1366 trees, checked {n_checked}"
    print(f"  cross-checked {n_checked} trees x {n_vectors} random vectors")


def test_spec_file_matches_source() -> None:
    spec_path = ROOT / "spec" / "yuka_model.json"
    if not spec_path.exists() or not SOURCE.exists():
        print("  (skipped: spec or source missing)")
        return
    import json

    text = SOURCE.read_text(encoding="utf-8-sig")
    spec = yuka.parse_formula_text(text)
    meta = spec["meta"]
    assert meta["n_features"] == 60
    assert meta["n_trees"] == 1366
    assert meta["n_tm"] == 423
    assert meta["n_ts"] == 943
    assert meta["unparsed"] == []

    on_disk = json.loads(spec_path.read_text(encoding="utf-8"))
    assert on_disk["meta"]["n_trees"] == 1366
    assert len(on_disk["features"]) == 60
    assert len(on_disk["trees"]) == 1366
    assert on_disk["meta"]["unparsed"] == []
    ids = [t["id"] for t in on_disk["trees"]]
    assert ids == [f"TM{i}" for i in range(423)] + [f"TS{i}" for i in range(943)]
    # the tree ids are sorted TM first then TS (source order)


def test_determinism() -> None:
    spec = {
        "b": 1,
        "a": {"type": "leaf", "value": yuka.RawNum("0.125")},
        "c": [1, 2, 3],
    }
    a = yuka.dumps(spec)
    b = yuka.dumps(spec)
    assert a == b
    assert '"threshold"' not in a
    assert "0.125" in a
    # keys are sorted
    assert a.index('"a"') < a.index('"b"') < a.index('"c"')


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in tests:
        try:
            fn()
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        else:
            print(f"ok   {fn.__name__}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
