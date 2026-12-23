"""Parser for the TongDaXin (TDX) formula in ``yukaCTA.txt``.

Turns the exported TDX formula (a gradient-boosted-tree ensemble written as
nested ``IFELSE`` expressions) into a machine-readable spec dict that follows
the ``spec/yuka_model.json`` contract.

No side effects on import.  Public API:

- ``parse_formula_text(text, source_file=...)`` -> spec dict
- ``parse_expression(text)`` -> raw AST (tuples)
- ``convert_expression(ast, where=...)`` -> node dict (recursive node grammar)
- ``parse_tree_body(text, where=...)`` -> node dict (convenience)
- ``eval_node(node, feats)`` -> float (evaluate a parsed tree)
- ``dumps(spec)`` -> deterministic JSON text (exact source number literals)

Source facts relied upon (verified against yukaCTA.txt):

- File is UTF-8 with BOM, CRLF line endings; callers decode with
  ``encoding="utf-8-sig"`` and we split on line boundaries.
- Features F0..F59 each have a ``// F<id> <name>`` comment; F0..F27 have a
  helper statement ``HR<n>:=...;`` plus the definition ``F<n>:=...;``;
  F28..F59 only the definition.
- Trees TM0..TM422 / TS0..TS942 are one statement per line of the form
  ``<id>:=<expr>;`` where <expr> only uses ``IFELSE``, ``ISNULL``, feature
  ids, numeric literals, comparisons (``<=`` and ``=``) and arithmetic
  ``+ - * /`` with parentheses.
- Every tree condition has the shape ``IFELSE(ISNULL(Fx), b, <test>)`` with
  b in {0, 1} and <test> either ``Fx<=<number>`` or the set form
  ``(((Fx=v1)+(Fx=v2))+...)>0``.  Anything else is recorded as unparsed.
"""

from __future__ import annotations

import json
import re

__all__ = [
    "SpecError",
    "RawNum",
    "tokenize",
    "parse_expression",
    "convert_expression",
    "parse_tree_body",
    "parse_features",
    "parse_trees",
    "parse_formula_text",
    "eval_node",
    "eval_source_ast",
    "eval_source_expression",
    "spec_to_plain",
    "dumps",
]


class SpecError(ValueError):
    """Raised when source text cannot be classified into the node grammar."""


# ---------------------------------------------------------------------------
# Exact numeric literals
# ---------------------------------------------------------------------------


class RawNum:
    """A JSON number that keeps the exact literal text from the source."""

    __slots__ = ("raw",)

    def __init__(self, raw: str):
        if not isinstance(raw, str) or not raw:
            raise ValueError(f"RawNum needs a non-empty literal, got {raw!r}")
        float(raw)  # must be a valid number literal
        self.raw = raw

    def __float__(self) -> float:
        return float(self.raw)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"RawNum({self.raw!r})"

    def __eq__(self, other) -> bool:
        if isinstance(other, RawNum):
            return self.raw == other.raw
        return NotImplemented

    def __hash__(self) -> int:
        return hash(("RawNum", self.raw))


def _as_float(v) -> float:
    """Float value of a RawNum, int, float or numeric string."""
    if isinstance(v, RawNum):
        return float(v.raw)
    return float(v)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
      (?P<ws>\s+)
    | (?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)
    | (?P<ident>[A-Za-z_][A-Za-z_0-9]*)
    | (?P<str>'[^']*')
    | (?P<op><=|>=|<>|:=|[-+*/=<>(),;])
    """,
    re.VERBOSE,
)


def tokenize(text: str) -> list[tuple[str, str, int]]:
    """Tokenize TDX expression text into (kind, raw, pos) tuples.

    kind is one of 'num', 'ident', 'str', 'op'.
    """
    tokens: list[tuple[str, str, int]] = []
    pos = 0
    n = len(text)
    while pos < n:
        m = _TOKEN_RE.match(text, pos)
        if m is None:
            raise SpecError(f"tokenizer: unexpected character {text[pos]!r} at {pos}")
        kind = m.lastgroup
        raw = m.group()
        if kind != "ws":
            tokens.append((kind, raw, pos))
        pos = m.end()
    return tokens


# ---------------------------------------------------------------------------
# Recursive-descent parser -> AST
#
# AST node shapes (tuples):
#   ("num", raw_literal_str)         -- includes sign only via ("neg", ...)
#   ("var", name)
#   ("str", raw_literal_str)
#   ("call", func_name, [args])
#   ("bin", op, left, right)         -- op in + - * / <= >= < > = <>
#   ("neg", operand)
# ---------------------------------------------------------------------------

_CMP_OPS = {"<=", ">=", "<", ">", "=", "<>"}


class _Parser:
    def __init__(self, tokens: list[tuple[str, str, int]]):
        self.tokens = tokens
        self.i = 0

    def peek(self) -> tuple[str, str, int] | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def next(self) -> tuple[str, str, int]:
        tok = self.peek()
        if tok is None:
            raise SpecError("parser: unexpected end of input")
        self.i += 1
        return tok

    def expect_op(self, op: str) -> None:
        tok = self.next()
        if tok[0] != "op" or tok[1] != op:
            raise SpecError(f"parser: expected {op!r} but got {tok[1]!r} at {tok[2]}")

    def at_op(self, *ops: str) -> bool:
        tok = self.peek()
        return tok is not None and tok[0] == "op" and tok[1] in ops

    # expr := cmp
    def parse_expr(self):
        return self.parse_cmp()

    # cmp := add (cmpop add)?   -- non-associative, at most one comparison
    def parse_cmp(self):
        left = self.parse_add()
        tok = self.peek()
        if tok is not None and tok[0] == "op" and tok[1] in _CMP_OPS:
            self.next()
            right = self.parse_add()
            return ("bin", tok[1], left, right)
        return left

    # add := mul (('+'|'-') mul)*
    def parse_add(self):
        node = self.parse_mul()
        while self.at_op("+", "-"):
            op = self.next()[1]
            rhs = self.parse_mul()
            node = ("bin", op, node, rhs)
        return node

    # mul := unary (('*'|'/') unary)*
    def parse_mul(self):
        node = self.parse_unary()
        while self.at_op("*", "/"):
            op = self.next()[1]
            rhs = self.parse_unary()
            node = ("bin", op, node, rhs)
        return node

    # unary := '-' unary | '+' unary | atom
    def parse_unary(self):
        if self.at_op("-"):
            self.next()
            return ("neg", self.parse_unary())
        if self.at_op("+"):
            self.next()
            return self.parse_unary()
        return self.parse_atom()

    # atom := NUM | STR | IDENT '(' args ')' | IDENT | '(' expr ')'
    def parse_atom(self):
        tok = self.next()
        kind, raw, pos = tok
        if kind == "num":
            return ("num", raw)
        if kind == "str":
            return ("str", raw)
        if kind == "ident":
            if self.at_op("("):
                self.next()
                args = []
                if not self.at_op(")"):
                    args.append(self.parse_expr())
                    while self.at_op(","):
                        self.next()
                        args.append(self.parse_expr())
                self.expect_op(")")
                return ("call", raw, args)
            return ("var", raw)
        if kind == "op" and raw == "(":
            node = self.parse_expr()
            self.expect_op(")")
            return node
        raise SpecError(f"parser: unexpected token {raw!r} at {pos}")


def parse_expression(text: str):
    """Parse TDX expression text into the raw AST."""
    parser = _Parser(tokenize(text))
    ast = parser.parse_expr()
    tok = parser.peek()
    if tok is not None:
        raise SpecError(f"parser: trailing input {tok[1]!r} at {tok[2]}")
    return ast


# ---------------------------------------------------------------------------
# AST -> node grammar
# ---------------------------------------------------------------------------

_FLIP = {"<=": ">=", ">=": "<=", "<": ">", ">": "<", "=": "=", "<>": "<>"}


def _num_raw(ast) -> str | None:
    """Signed raw literal if ast is a numeric literal (possibly negated)."""
    sign = ""
    node = ast
    while isinstance(node, tuple) and node[0] == "neg":
        sign = "-" if sign == "" else ""
        node = node[1]
    if isinstance(node, tuple) and node[0] == "num":
        return sign + node[1]
    return None


def _collect_eqs(ast, out: list[tuple[str, str]]) -> bool:
    """Flatten ((Fx=a)+(Fx=b))+... into out as (var, raw_literal) pairs."""
    if isinstance(ast, tuple) and ast[0] == "bin" and ast[1] == "+":
        return _collect_eqs(ast[2], out) and _collect_eqs(ast[3], out)
    if isinstance(ast, tuple) and ast[0] == "bin" and ast[1] == "=":
        left, right = ast[2], ast[3]
        lraw, rraw = _num_raw(left), _num_raw(right)
        if left[0] == "var" and rraw is not None:
            out.append((left[1], rraw))
            return True
        if right[0] == "var" and lraw is not None:
            out.append((right[1], lraw))
            return True
        return False
    return False


def _collect_eqs_all(ast, out: list[tuple[str, str]]) -> bool:
    """Like _collect_eqs but never short-circuits (all operands visited)."""
    if isinstance(ast, tuple) and ast[0] == "bin" and ast[1] == "+":
        ok_l = _collect_eqs_all(ast[2], out)
        ok_r = _collect_eqs_all(ast[3], out)
        return ok_l and ok_r
    return _collect_eqs(ast, out)


def _classify_test(ast, isnull_var: str) -> dict | None:
    """Classify the <test> part of a condition, or return None."""
    if not (isinstance(ast, tuple) and ast[0] == "bin"):
        return None
    op = ast[1]
    left, right = ast[2], ast[3]
    # Set form first: ``((F56=0)+(F56=2)+...)>0`` also uses ">", which is also
    # a plain comparison operator, so it must be tried before the generic
    # comparison branch below.
    if op == ">":
        set_res = _try_set(left, right, isnull_var)
        if set_res is not None:
            return set_res
    elif op == "<":
        set_res = _try_set(right, left, isnull_var)
        if set_res is not None:
            return set_res
    if op in _CMP_OPS:
        lraw, rraw = _num_raw(left), _num_raw(right)
        if left[0] == "var" and rraw is not None:
            var, rop, raw = left[1], op, rraw
        elif right[0] == "var" and lraw is not None:
            var, rop, raw = right[1], _FLIP[op], lraw
        else:
            return None
        if var != isnull_var:
            return None
        return {"kind": "cmp", "feature": var, "op": rop, "threshold": raw}
    return None


def _try_set(sum_ast, zero_ast, isnull_var: str) -> dict | None:
    """Classify ``<sum of equalities> > 0`` as an in-set test, else None."""
    zraw = _num_raw(zero_ast)
    if zraw is None or float(zraw) != 0.0:
        return None
    pairs: list[tuple[str, str]] = []
    if not _collect_eqs_all(sum_ast, pairs) or not pairs:
        return None
    if any(var != isnull_var for var, _ in pairs):
        return None
    # dedupe by numeric value, keep the first literal spelling, sort ascending
    by_val: dict[float, str] = {}
    for _, raw in pairs:
        by_val.setdefault(float(raw), raw)
    values = [by_val[k] for k in sorted(by_val)]
    return {"kind": "set", "feature": isnull_var, "values": values}


def _classify_cond(ast) -> dict | None:
    """Classify IFELSE(ISNULL(Fx), b, <test>) -> info dict, or None."""
    if not (isinstance(ast, tuple) and ast[0] == "call" and ast[1] == "IFELSE"):
        return None
    args = ast[2]
    if len(args) != 3:
        return None
    isnull_ast, b_ast, test_ast = args
    if not (
        isinstance(isnull_ast, tuple)
        and isnull_ast[0] == "call"
        and isnull_ast[1] == "ISNULL"
        and len(isnull_ast[2]) == 1
        and isnull_ast[2][0][0] == "var"
    ):
        return None
    var = isnull_ast[2][0][1]
    braw = _num_raw(b_ast)
    if braw not in ("0", "1"):
        return None
    info = _classify_test(test_ast, var)
    if info is None:
        return None
    info["null_branch"] = "left" if braw == "1" else "right"
    return info


def _convert(ast, where: str):
    """Convert AST to node grammar. Returns (node, error_message)."""
    raw = _num_raw(ast)
    if raw is not None:
        return {"type": "leaf", "value": RawNum(raw)}, None
    if isinstance(ast, tuple) and ast[0] == "call" and ast[1] == "IFELSE" and len(ast[2]) == 3:
        cond_ast, left_ast, right_ast = ast[2]
        info = _classify_cond(cond_ast)
        if info is None:
            return None, f"{where}: unclassifiable condition {_short(cond_ast)}"
        left, err = _convert(left_ast, where)
        if left is None:
            return None, err
        right, err = _convert(right_ast, where)
        if right is None:
            return None, err
        if info["kind"] == "cmp":
            node = {
                "type": "cond",
                "feature": info["feature"],
                "op": info["op"],
                "threshold": RawNum(info["threshold"]),
                "null_branch": info["null_branch"],
                "left": left,
                "right": right,
            }
        else:
            node = {
                "type": "in_set",
                "feature": info["feature"],
                "values": [RawNum(v) for v in info["values"]],
                "null_branch": info["null_branch"],
                "left": left,
                "right": right,
            }
        return node, None
    return None, f"{where}: unclassifiable expression {_short(ast)}"


def _short(ast, limit: int = 120) -> str:
    text = repr(ast)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def convert_expression(ast, where: str = "<expr>") -> dict:
    """Convert a raw AST into the recursive node grammar."""
    node, err = _convert(ast, where)
    if node is None:
        raise SpecError(err)
    return node


def parse_tree_body(text: str, where: str = "<tree>") -> dict:
    """Parse one tree body (expression text) into the node grammar."""
    return convert_expression(parse_expression(text), where)


# ---------------------------------------------------------------------------
# Feature / tree / formula extraction
# ---------------------------------------------------------------------------

_FEATURE_COMMENT_RE = re.compile(r"^//\s*F(\d+)\s+(.+?)\s*$")
_FEATURE_DEF_RE = re.compile(r"^F(\d+):=(.*);\s*$")
_HR_DEF_RE = re.compile(r"^HR(\d+):=(.*);\s*$")
_TREE_DEF_RE = re.compile(r"^((?:TM|TS)(\d+)):=((.*));\s*$")
_READY_RE = re.compile(r"^READY:=(.*);\s*$")


def parse_features(lines: list[str], unparsed: list[dict]) -> list[dict]:
    """Parse F0..F59 feature definitions with their source text and names."""
    names: dict[int, str] = {}
    hr_text: dict[int, str] = {}
    f_text: dict[int, str] = {}
    for lineno, line in enumerate(lines, 1):
        s = line.rstrip()
        m = _FEATURE_COMMENT_RE.match(s)
        if m:
            names[int(m.group(1))] = m.group(2)
            continue
        m = _HR_DEF_RE.match(s)
        if m:
            hr_text[int(m.group(1))] = s
            continue
        m = _FEATURE_DEF_RE.match(s)
        if m:
            fid = int(m.group(1))
            if fid in f_text:
                unparsed.append(
                    {
                        "kind": "feature",
                        "where": f"line {lineno}",
                        "reason": f"duplicate definition of F{fid}",
                        "snippet": s[:120],
                    }
                )
            f_text[fid] = s

    features: list[dict] = []
    seen: set[int] = set()
    for fid in sorted(f_text):
        stmts = []
        if fid in hr_text:
            stmts.append(hr_text[fid])
        stmts.append(f_text[fid])
        name = names.get(fid)
        if name is None:
            unparsed.append(
                {
                    "kind": "feature",
                    "where": f"F{fid}",
                    "reason": "missing '// F<id> <name>' comment",
                    "snippet": f_text[fid][:120],
                }
            )
            name = f"F{fid}"
        features.append({"id": f"F{fid}", "name": name, "expr": "\n".join(stmts)})
        seen.add(fid)

    for fid in sorted(set(names) - seen):
        unparsed.append(
            {
                "kind": "feature",
                "where": f"F{fid}",
                "reason": "comment without definition",
                "snippet": names[fid][:120],
            }
        )
    return features


def parse_trees(lines: list[str], unparsed: list[dict]) -> list[dict]:
    """Parse all TM*/TS* tree lines into node-grammar trees."""
    trees: list[dict] = []
    seen_ids: set[str] = set()
    for lineno, line in enumerate(lines, 1):
        s = line.rstrip()
        m = _TREE_DEF_RE.match(s)
        if not m:
            continue
        tid = m.group(1)
        if tid in seen_ids:
            unparsed.append(
                {
                    "kind": "tree",
                    "where": tid,
                    "reason": "duplicate tree id",
                    "snippet": s[:120],
                }
            )
            continue
        seen_ids.add(tid)
        body = m.group(3)
        role = "tmsum" if tid.startswith("TM") else "tssum"
        try:
            node = parse_tree_body(body, where=tid)
        except SpecError as exc:
            unparsed.append(
                {
                    "kind": "tree",
                    "where": tid,
                    "reason": str(exc),
                    "snippet": s[:120],
                }
            )
            continue
        trees.append({"id": tid, "role": role, "node": node})

    def sort_key(t: dict) -> tuple[int, int]:
        return (0 if t["role"] == "tmsum" else 1, int(t["id"][2:]))

    trees.sort(key=sort_key)
    return trees


def _extract_ready(lines: list[str], unparsed: list[dict]) -> str:
    for lineno, line in enumerate(lines, 1):
        s = line.rstrip()
        m = _READY_RE.match(s)
        if m:
            return m.group(1)
    unparsed.append(
        {
            "kind": "head",
            "where": "READY",
            "reason": "READY definition not found",
            "snippet": "",
        }
    )
    return ""


def parse_formula_text(text: str, source_file: str = "yukaCTA.txt") -> dict:
    """Parse the whole formula text into the model-spec dict."""
    lines = text.splitlines()
    unparsed: list[dict] = []
    features = parse_features(lines, unparsed)
    trees = parse_trees(lines, unparsed)
    ready = _extract_ready(lines, unparsed)

    n_tm = sum(1 for t in trees if t["role"] == "tmsum")
    n_ts = sum(1 for t in trees if t["role"] == "tssum")
    spec = {
        "meta": {
            "source_file": source_file,
            "n_features": len(features),
            "n_trees": len(trees),
            "n_tm": n_tm,
            "n_ts": n_ts,
            "generated_by": "tools/build_spec.py",
            "unparsed": unparsed,
        },
        "features": features,
        "trees": trees,
        "head": {
            "tmsum": "sum of TM0..TM422",
            "tssum": "sum of TS0..TS942",
            "side": "IFELSE(TSSUM>=0,1,-1)",
            "conf": "EXP(MAX(-8,MIN(8,TMSUM)))",
            "raw": "RSIDE*RCONF",
            "ready": ready,
            "output": "SCORE/SIDE/CONF = REF(value,1) when READY else NULL",
        },
    }
    return spec


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

_OPS = {
    "<=": lambda a, b: a <= b,
    "<": lambda a, b: a < b,
    ">=": lambda a, b: a >= b,
    ">": lambda a, b: a > b,
    "=": lambda a, b: a == b,
    "<>": lambda a, b: a != b,
}


def eval_node(node: dict, feats: dict) -> float:
    """Evaluate a parsed tree node given feature values.

    ``feats`` maps feature id (e.g. "F36") to a numeric value; missing keys
    or None mean NULL/missing, which follows the node's ``null_branch``.
    """
    while True:
        ntype = node["type"]
        if ntype == "leaf":
            return _as_float(node["value"])
        value = feats.get(node["feature"])
        if value is None:
            node = node["left"] if node["null_branch"] == "left" else node["right"]
            continue
        value = float(value)
        if ntype == "cond":
            hit = _OPS[node["op"]](value, _as_float(node["threshold"]))
        elif ntype == "in_set":
            hit = any(value == _as_float(v) for v in node["values"])
        else:
            raise SpecError(f"eval_node: unknown node type {ntype!r}")
        node = node["left"] if hit else node["right"]


# ---------------------------------------------------------------------------
# Deterministic JSON serialization with exact source number literals
# ---------------------------------------------------------------------------


def dumps(spec: dict) -> str:
    """Serialize a spec dict to deterministic JSON text.

    - object keys sorted lexicographically,
    - numbers that carry a RawNum keep their exact source literal text,
    - 2-space indent, UTF-8-safe (ensure_ascii), trailing newline.
    """
    out: list[str] = []
    _emit(spec, 0, out)
    out.append("\n")
    return "".join(out)


def _emit(obj, depth: int, out: list[str]) -> None:
    ind = "  " * depth
    ind2 = "  " * (depth + 1)
    if isinstance(obj, dict):
        if "type" in obj:
            # node objects: one compact line each, keeps the file ~2.5x smaller
            out.append(_compact_json(obj))
            return
        if not obj:
            out.append("{}")
            return
        out.append("{\n")
        items = sorted(obj.items(), key=lambda kv: kv[0])
        for i, (k, v) in enumerate(items):
            out.append(ind2 + json.dumps(k, ensure_ascii=True) + ": ")
            _emit(v, depth + 1, out)
            out.append(",\n" if i < len(items) - 1 else "\n")
        out.append(ind + "}")
    elif isinstance(obj, list):
        if not obj:
            out.append("[]")
            return
        if all(_is_primitive(x) for x in obj):
            out.append("[" + ", ".join(_primitive(x) for x in obj) + "]")
            return
        out.append("[\n")
        for i, v in enumerate(obj):
            out.append(ind2)
            _emit(v, depth + 1, out)
            out.append(",\n" if i < len(obj) - 1 else "\n")
        out.append(ind + "]")
    else:
        out.append(_primitive(obj))


def _is_primitive(x) -> bool:
    return x is None or isinstance(x, (str, bool, int, float, RawNum)) and not isinstance(x, dict)


def _primitive(x) -> str:
    if x is None:
        return "null"
    if isinstance(x, RawNum):
        return x.raw
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return repr(x)
    if isinstance(x, str):
        return json.dumps(x, ensure_ascii=True)
    raise TypeError(f"dumps: cannot serialize {type(x).__name__}")


def _compact_json(obj) -> str:
    """Single-line JSON text for an arbitrary spec sub-object."""
    if isinstance(obj, dict):
        parts = [
            json.dumps(k, ensure_ascii=True) + ": " + _compact_json(v)
            for k, v in sorted(obj.items())
        ]
        return "{" + ", ".join(parts) + "}"
    if isinstance(obj, list):
        return "[" + ", ".join(_compact_json(v) for v in obj) + "]"
    return _primitive(obj)


def spec_to_plain(spec: dict) -> dict:
    """Convert a spec dict into plain JSON types (RawNum -> float)."""
    if isinstance(spec, dict):
        return {k: spec_to_plain(v) for k, v in spec.items()}
    if isinstance(spec, list):
        return [spec_to_plain(v) for v in spec]
    if isinstance(spec, RawNum):
        return float(spec.raw)
    return spec


# ---------------------------------------------------------------------------
# Independent evaluator for the *source* TDX expression (cross-check)
# ---------------------------------------------------------------------------


def eval_source_ast(ast, feats: dict):
    """Evaluate a raw TDX AST against ``feats`` (feature id -> value or None).

    This is deliberately implemented straight from TDX semantics and not from
    the node grammar, so it can verify that :func:`convert_expression`
    preserved the meaning of the source text.

    ``None`` models a NULL/missing feature value.  ``IFELSE`` is lazy (only
    the selected branch is evaluated), ``ISNULL`` yields 1/0, arithmetic with
    a NULL operand propagates NULL.
    """
    if not (isinstance(ast, tuple) and ast):
        raise SpecError(f"eval_source_ast: bad AST {ast!r}")
    kind = ast[0]
    if kind == "num":
        return float(ast[1])
    if kind == "str":
        return ast[1]
    if kind == "var":
        value = feats.get(ast[1])
        if value is None:
            return None
        return float(value)
    if kind == "neg":
        v = eval_source_ast(ast[1], feats)
        return None if v is None else -v
    if kind == "bin":
        op, left, right = ast[1], ast[2], ast[3]
        lv = eval_source_ast(left, feats)
        rv = eval_source_ast(right, feats)
        if op in _CMP_OPS:
            if lv is None or rv is None:
                return None
            if op == "<=":
                return 1.0 if lv <= rv else 0.0
            if op == ">=":
                return 1.0 if lv >= rv else 0.0
            if op == "<":
                return 1.0 if lv < rv else 0.0
            if op == ">":
                return 1.0 if lv > rv else 0.0
            if op == "=":
                return 1.0 if lv == rv else 0.0
            return 1.0 if lv != rv else 0.0
        if lv is None or rv is None:
            return None
        if op == "+":
            return lv + rv
        if op == "-":
            return lv - rv
        if op == "*":
            return lv * rv
        if op == "/":
            return lv / rv
        raise SpecError(f"eval_source_ast: unknown operator {op!r}")
    if kind == "call":
        name, args = ast[1], ast[2]
        if name == "IFELSE":
            if len(args) != 3:
                raise SpecError("eval_source_ast: IFELSE needs 3 args")
            cond = eval_source_ast(args[0], feats)
            if cond is None:
                raise SpecError("eval_source_ast: NULL condition in IFELSE")
            branch = args[1] if cond != 0 else args[2]
            return eval_source_ast(branch, feats)
        if name == "ISNULL":
            if len(args) != 1:
                raise SpecError("eval_source_ast: ISNULL needs 1 arg")
            return 1.0 if eval_source_ast(args[0], feats) is None else 0.0
        raise SpecError(f"eval_source_ast: unsupported function {name!r}")
    raise SpecError(f"eval_source_ast: unknown AST node {kind!r}")


def eval_source_expression(text: str, feats: dict):
    """Parse and evaluate a source TDX expression against ``feats``."""
    return eval_source_ast(parse_expression(text), feats)
