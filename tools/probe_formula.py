#!/usr/bin/env python3
"""Forensic probes for the yukaCTA.txt TongDaXin (TDX) formula.

Deterministic, read-only analysis of the formula export. Every number quoted in
docs/00_forensics.md is produced by this script.

Usage:
    python tools/probe_formula.py --formula yukaCTA.txt <section> [...]
    python tools/probe_formula.py --formula yukaCTA.txt all

Sections:
    layout     file structure: where each block lives
    trees      per-head tree shape (depth, nodes, leaf values)
    features   split-frequency per feature, per head
    thresholds threshold grid forensics (decimals, .5 fraction, recurrence)
    pid        F56 (product id) gate analysis
    delivery   F57 (days to delivery) / F58 / F59 seasonality analysis
    contracts  CODELIKE contract-code enumeration -> calendar span
    scaling    feature scaling classification (quantised vs continuous)
    readout    TSSUM / TMSUM aggregation bounds -> effective signal dynamics

Add --json to emit machine-readable output for the sections requested.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

# --------------------------------------------------------------------------
# Expression parsing (TDX formula subset)
# --------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
      (?P<num>\d+\.\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|\d+(?:[eE][-+]?\d+)?)
    | (?P<name>[A-Za-z_][A-Za-z0-9_]*)
    | (?P<str>'[^']*')
    | (?P<op><=|>=|<>|!=|==|[-+*/(),<>=])
    | (?P<ws>\s+)
    """,
    re.X,
)


class Tok:
    __slots__ = ("kind", "text")

    def __init__(self, kind, text):
        self.kind = kind
        self.text = text

    def __repr__(self):  # pragma: no cover - debug helper
        return f"Tok({self.kind},{self.text!r})"


def tokenize(src: str):
    toks, i, n = [], 0, len(src)
    while i < n:
        m = _TOKEN_RE.match(src, i)
        if not m:
            raise ValueError(f"tokenize failed at {i}: {src[i:i+40]!r}")
        i = m.end()
        kind = m.lastgroup
        if kind == "ws":
            continue
        toks.append(Tok(kind, m.group()))
    return toks


class Parser:
    """Recursive-descent parser producing tuple ASTs.

    node forms:
      ('num', float) ('name', str) ('str', str)
      ('call', fname, [args])
      ('binop', op, lhs, rhs)
      ('neg', operand)
    """

    def __init__(self, src: str):
        self.toks = tokenize(src)
        self.pos = 0

    def peek(self):
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def next(self):
        t = self.peek()
        if t is None:
            raise ValueError("unexpected end of expression")
        self.pos += 1
        return t

    def expect(self, text):
        t = self.next()
        if t.text != text:
            raise ValueError(f"expected {text!r} got {t.text!r}")

    def parse(self):
        e = self.expr()
        if self.pos != len(self.toks):
            raise ValueError(f"trailing tokens at {self.pos}: {self.toks[self.pos].text!r}")
        return e

    def expr(self):
        """Comparison level: additive (relop additive)?"""
        node = self.additive()
        t = self.peek()
        if t and t.kind == "op" and t.text in ("<=", ">=", "<", ">", "=", "==", "<>", "!="):
            self.next()
            op = "=" if t.text == "==" else ("<>" if t.text == "!=" else t.text)
            node = ("binop", op, node, self.additive())
        return node

    def additive(self):
        node = self.term()
        while True:
            t = self.peek()
            if t and t.kind == "op" and t.text in ("+", "-"):
                self.next()
                node = ("binop", t.text, node, self.term())
            else:
                return node

    def term(self):
        node = self.unary()
        while True:
            t = self.peek()
            if t and t.kind == "op" and t.text in ("*", "/"):
                self.next()
                node = ("binop", t.text, node, self.unary())
            else:
                return node

    def unary(self):
        t = self.peek()
        if t and t.kind == "op" and t.text == "-":
            self.next()
            return ("neg", self.unary())
        return self.primary()

    def primary(self):
        t = self.next()
        if t.kind == "num":
            return ("num", float(t.text))
        if t.kind == "str":
            return ("str", t.text[1:-1])
        if t.kind == "name":
            nxt = self.peek()
            if nxt and nxt.text == "(":
                self.next()
                args = []
                if self.peek().text != ")":
                    args.append(self.expr())
                    while self.peek().text == ",":
                        self.next()
                        args.append(self.expr())
                self.expect(")")
                return ("call", t.text, args)
            return ("name", t.text)
        if t.text == "(":
            e = self.expr()
            self.expect(")")
            return e
        raise ValueError(f"unexpected token {t.text!r}")


# --------------------------------------------------------------------------
# Tree compilation
# --------------------------------------------------------------------------


def flatten_eq_sum(node):
    """Flatten `((F56=0)+(F56=1))+...` into the list of right-hand sides.

    Returns None when the expression is not a pure sum of equalities.
    """
    if node[0] == "binop" and node[1] == "+":
        a = flatten_eq_sum(node[2])
        b = flatten_eq_sum(node[3])
        if a is None or b is None:
            return None
        return a + b
    if node[0] == "binop" and node[1] == "=":
        lhs, rhs = node[2], node[3]
        if lhs[0] == "name" and rhs[0] == "num":
            return [rhs[1]]
    return None


class Split:
    """One decision node of a compiled tree."""

    __slots__ = ("feature", "null_default", "op", "thr", "left", "right", "pid_set")

    def __init__(self, feature, null_default, op, thr, left, right, pid_set=None):
        self.feature = feature
        self.null_default = null_default  # 0/1: branch taken when feature is NULL
        self.op = op                      # '<=', '>=', '<', '>', 'set', 'eq'
        self.thr = thr
        self.left = left                  # branch when condition holds
        self.right = right                # else branch
        self.pid_set = pid_set            # for op == 'set': frozenset of allowed pids

    def is_pid(self):
        return self.feature == "F56"


class Leaf:
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


def compile_tree(ast, unknown=None):
    """Compile an IFELSE chain AST into a tree of Split/Leaf.

    unknown: list collecting unrecognised condition shapes.
    """
    if ast[0] == "num":
        return Leaf(ast[1])
    if ast[0] == "neg" and ast[1][0] == "num":
        return Leaf(-ast[1][1])
    if ast[0] == "neg" and ast[1][0] == "neg" and ast[1][1][0] == "num":
        return Leaf(ast[1][1][1])
    if ast[0] != "call" or ast[1] != "IFELSE":
        if unknown is not None:
            unknown.append(ast)
        return Leaf(float("nan"))

    cond, a, b = ast[2][0], ast[2][1], ast[2][2]
    if not (cond[0] == "call" and cond[1] == "IFELSE"):
        if unknown is not None:
            unknown.append(cond)
        return Leaf(float("nan"))
    isnull, null_default, cmp_expr = cond[2][0], cond[2][1], cond[2][2]
    if not (isnull[0] == "call" and isnull[1] == "ISNULL" and isnull[2][0][0] == "name"):
        if unknown is not None:
            unknown.append(isnull)
        return Leaf(float("nan"))
    feature = isnull[2][0][1]
    if null_default[0] != "num":
        if unknown is not None:
            unknown.append(null_default)
        return Leaf(float("nan"))

    op, thr, pid_set = None, None, None
    # categorical-set test:  (sum of (F56=k)) > 0
    if (cmp_expr[0] == "binop" and cmp_expr[1] == ">"
            and cmp_expr[3][0] == "num" and cmp_expr[3][1] == 0):
        vals = flatten_eq_sum(cmp_expr[2])
        if vals is not None:
            op = "set"
            pid_set = frozenset(int(v) for v in vals)
            thr = None
    if op is None and cmp_expr[0] == "binop" and cmp_expr[1] in ("<=", ">=", "<", ">", "="):
        op = cmp_expr[1]
        lhs, rhs = cmp_expr[2], cmp_expr[3]
        if lhs[0] == "name" and rhs[0] == "num":
            thr = rhs[1]
        elif lhs[0] == "name" and rhs[0] == "neg" and rhs[1][0] == "num":
            thr = -rhs[1][1]
        elif rhs[0] == "name" and lhs[0] == "num" and op in ("<=", ">=", "<", ">"):
            thr = lhs[1]
        elif rhs[0] == "name" and lhs[0] == "neg" and lhs[1][0] == "num" and op in ("<=", ">=", "<", ">"):
            thr = -lhs[1][1]
        else:
            if unknown is not None:
                unknown.append(cmp_expr)
            return Leaf(float("nan"))
    if op is None:
        if unknown is not None:
            unknown.append(cmp_expr)
        return Leaf(float("nan"))

    return Split(feature, int(null_default[1]), op, thr,
                 compile_tree(a, unknown), compile_tree(b, unknown), pid_set)


def walk(node, depth=0):
    """Yield (depth, node) for every node in the compiled tree."""
    yield depth, node
    if isinstance(node, Split):
        yield from walk(node.left, depth + 1)
        yield from walk(node.right, depth + 1)


# --------------------------------------------------------------------------
# File loading
# --------------------------------------------------------------------------

TREE_RE = re.compile(r"^(TS|TM)(\d+):=(.*)$")


class Formula:
    def __init__(self, path):
        self.path = path
        with open(path, "r", encoding="utf-8-sig") as fh:
            self.lines = fh.read().split("\n")
        self.trees = {"TS": {}, "TM": {}}
        self.unknown = []
        self.assignments = {}   # NAME := expr
        self.line_of = {}
        for idx, raw in enumerate(self.lines, start=1):
            line = raw.strip()
            if not line or line.startswith("//"):
                continue
            m = TREE_RE.match(line)
            if m:
                head, num, expr = m.group(1), int(m.group(2)), m.group(3).rstrip(";").strip()
                ast = Parser(expr).parse()
                self.trees[head][num] = compile_tree(ast, self.unknown)
                self.line_of[f"{head}{num}"] = idx
                continue
            if ":=" in line:
                name, expr = line.split(":=", 1)
                name = name.strip()
                expr = expr.rstrip(";").strip()
                if name in ("TS", "TM"):
                    continue
                self.assignments[name] = expr
                self.line_of[name] = idx
        # TSSUM / TMSUM
        for k in ("TSSUM", "TMSUM"):
            self.assignments.setdefault(k, None)

    def all_trees(self, head):
        return [self.trees[head][i] for i in sorted(self.trees[head])]


# --------------------------------------------------------------------------
# Analysis helpers
# --------------------------------------------------------------------------


def leaves_of(node):
    return [n for _, n in walk(node) if isinstance(n, Leaf)]


def splits_of(node):
    return [n for _, n in walk(node) if isinstance(n, Split)]


def max_depth(node):
    return max(d for d, _ in walk(node))


def pid_gated_leaves(node):
    """Leaves reachable only through at least one F56 decision."""
    out = []

    def rec(n, gated):
        if isinstance(n, Leaf):
            if gated:
                out.append(n)
            return
        g = gated or n.is_pid()
        rec(n.left, g)
        rec(n.right, g)

    rec(node, False)
    return out


def is_half(thr, tol=1e-6):
    """True when thr sits on a k+0.5 lattice point."""
    if thr is None or not math.isfinite(thr):
        return False
    scaled = thr * 2.0
    return abs(scaled - round(scaled)) < tol * max(1.0, abs(thr)) * 2.0 and \
        abs(thr - math.floor(thr) - 0.5) < tol * max(1.0, abs(thr))


def decimals_of(thr):
    s = repr(float(thr))
    if "e" in s or "E" in s:
        return 17
    return len(s.split(".")[1]) if "." in s else 0


# Quantised (integer-valued) features: F0..F27 via INTPART, F57 (whole days),
# F56 (product id).  Everything else is continuous.
QUANTISED = set([f"F{i}" for i in range(28)] + ["F57", "F56"])

FEATURE_NAMES = {}
for _i in range(60):
    FEATURE_NAMES[f"F{_i}"] = f"F{_i}"


_FEATURE_NAMES_CACHE = {}


def load_feature_comments(path):
    """Map F-index -> human name from the `// F<n> <name>` comment lines (cached)."""
    key = os.path.abspath(path)
    if key in _FEATURE_NAMES_CACHE:
        return _FEATURE_NAMES_CACHE[key]
    names = {}
    with open(path, "r", encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            m = re.match(r"^//\s*(F\d+)\s+([A-Za-z0-9_]+)\s*$", line)
            if m:
                names[m.group(1)] = m.group(2)
    _FEATURE_NAMES_CACHE[key] = names
    return names


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------


def sec_layout(f: Formula, out):
    p = print
    p("== LAYOUT ==")
    p(f"file: {f.path}")
    p(f"lines: {len(f.lines)}")
    blocks = [
        ("comments/header", "//"),
        ("F0..F27 definitions", "F0:=...F27:="),
        ("DC0..DC120 daily close series", "DC0:="),
        ("DI/DV daily OPI/volume series", "DI0:="),
        ("DR/PSUM/PSTD/QSUM/QSTD/PV/QV", "DR0:="),
        ("PID (product id)", "PID:="),
        ("CODELIKE YY/MM/SY/SM blocks", "YY0:="),
        ("delivery-day arithmetic", "ADAYS:="),
        ("F28..F59 definitions", "F28:="),
        ("READY gate", "READY:="),
        ("TM0..TM422 trees", "TM0:="),
        ("TMSUM", "TMSUM:="),
        ("TS0..TS942 trees", "TS0:="),
        ("TSSUM", "TSSUM:="),
        ("RSIDE/RCONF/RAW/SCORE", "RSIDE:="),
    ]
    for label, marker in blocks:
        hit = None
        for i, line in enumerate(f.lines, 1):
            if line.strip().startswith(marker):
                hit = i
                break
        p(f"  {label:34s} first line: {hit}")
    p(f"  trees parsed: TS={len(f.trees['TS'])} TM={len(f.trees['TM'])}")
    p(f"  unrecognised condition shapes: {len(f.unknown)}")
    out["layout"] = {
        "lines": len(f.lines),
        "n_ts": len(f.trees["TS"]),
        "n_tm": len(f.trees["TM"]),
        "unknown_shapes": len(f.unknown),
    }


def sec_trees(f: Formula, out):
    p = print
    res = {}
    p("== TREES ==")
    for head, label in (("TS", "direction head (TSSUM)"), ("TM", "confidence head (TMSUM)")):
        trees = f.all_trees(head)
        depths = [max_depth(t) for t in trees]
        nsplits = [len(splits_of(t)) for t in trees]
        nleaves = [len(leaves_of(t)) for t in trees]
        vals = [lf.value for t in trees for lf in leaves_of(t)]
        pos = sum(1 for v in vals if v > 0)
        neg = sum(1 for v in vals if v < 0)
        zero = sum(1 for v in vals if v == 0)
        mag = sorted(abs(v) for v in vals)
        n = len(mag)

        def q(p_):
            return mag[int(p_ * (n - 1))] if n else float("nan")

        p(f"\n-- {head}: {label}")
        p(f"  trees                 : {len(trees)}")
        p(f"  depth  min/med/max    : {min(depths)} / {sorted(depths)[len(depths)//2]} / {max(depths)}")
        p(f"  split nodes  min/med/max : {min(nsplits)} / {sorted(nsplits)[len(nsplits)//2]} / {max(nsplits)}")
        p(f"  leaves      min/med/max : {min(nleaves)} / {sorted(nleaves)[len(nleaves)//2]} / {max(nleaves)}")
        p(f"  total leaves           : {n}")
        p(f"  leaf sign  + / - / 0   : {pos} / {neg} / {zero}")
        p(f"  |leaf| p05/p25/p50/p75/p95/max : "
          f"{q(.05):.6g} / {q(.25):.6g} / {q(.50):.6g} / {q(.75):.6g} / {q(.95):.6g} / {mag[-1]:.6g}")
        p(f"  sum of all leaf values : {sum(vals):.6f}  (net bias of the ensemble)")
        p(f"  mean |leaf|            : {sum(mag)/n:.6g}")
        # depth histogram
        dh = Counter(depths)
        p("  depth histogram        : " +
          ", ".join(f"{d}:{c}" for d, c in sorted(dh.items())))
        res[head] = {
            "n_trees": len(trees),
            "depth_min": min(depths), "depth_med": sorted(depths)[len(depths)//2],
            "depth_max": max(depths),
            "splits_min": min(nsplits), "splits_max": max(nsplits),
            "leaves_min": min(nleaves), "leaves_max": max(nleaves),
            "total_leaves": n,
            "leaf_pos": pos, "leaf_neg": neg, "leaf_zero": zero,
            "leaf_abs_p50": q(.50), "leaf_abs_p95": q(.95), "leaf_abs_max": mag[-1],
            "sum_leaf_values": sum(vals),
            "mean_abs_leaf": sum(mag) / n,
            "depth_histogram": {str(d): c for d, c in sorted(dh.items())},
        }
    out["trees"] = res


def sec_features(f: Formula, out):
    p = print
    p("== FEATURE USAGE (split frequency) ==")
    names = load_feature_comments(f.path)
    res = {}
    tables = {}
    for head in ("TS", "TM"):
        cnt = Counter()
        total = 0
        for t in f.all_trees(head):
            sp = splits_of(t)
            total += len(sp)
            for s in sp:
                cnt[s.feature] += 1
        tables[head] = (cnt, total)
        p(f"\n-- {head}: {total} split nodes over {len(f.all_trees(head))} trees")
        p(f"  {'feat':6s} {'name':26s} {'splits':>7s} {'%':>6s} {'trees':>6s} {'%':>6s}")
        tree_cnt = Counter()
        for t in f.all_trees(head):
            feats = {s.feature for s in splits_of(t)}
            for ft in feats:
                tree_cnt[ft] += 1
        ntrees = len(f.all_trees(head))
        # null-default per feature: ISNULL(Fx) -> 1 means "null takes the TRUE branch"
        nulldef = Counter()
        for t in f.all_trees(head):
            for s in splits_of(t):
                nulldef[(s.feature, s.null_default)] += 1
        p(f"  null-default table (feature, default) -> count   "
          f"[default 1 = a NULL feature takes the TRUE branch]")
        byfeat = defaultdict(dict)
        for (ft, d), c in nulldef.items():
            byfeat[ft][d] = c
        for ft in sorted(byfeat):
            d0 = byfeat[ft].get(0, 0)
            d1 = byfeat[ft].get(1, 0)
            p(f"    {ft:5s} {names.get(ft,'?'):24s} null->FALSE {d0:6d}   null->TRUE {d1:6d}")
        rows = []
        for ft, c in cnt.most_common():
            rows.append((ft, c, 100.0 * c / total, tree_cnt[ft], 100.0 * tree_cnt[ft] / ntrees))
        for ft, c, pc, tc, ptc in rows:
            p(f"  {ft:6s} {names.get(ft,'?'):26s} {c:7d} {pc:6.2f} {tc:6d} {ptc:6.2f}")
        res[head] = {
            "total_splits": total,
            "by_feature": {ft: {"splits": c, "pct_splits": pc, "trees": tc, "pct_trees": ptc}
                           for ft, c, pc, tc, ptc in rows},
            "null_default": {ft: {"null_to_false": byfeat[ft].get(0, 0),
                                   "null_to_true": byfeat[ft].get(1, 0)}
                             for ft in sorted(byfeat)},
        }
    # TS vs TM asymmetry summary
    p("\n-- TS/TM asymmetry")
    ts_c, ts_tot = tables["TS"]
    tm_c, tm_tot = tables["TM"]
    only_ts = sorted(set(ts_c) - set(tm_c))
    only_tm = sorted(set(tm_c) - set(ts_c))
    p(f"  features used only by TS : {only_ts}")
    p(f"  features used only by TM : {only_tm}")
    p(f"  features used by both    : {len(set(ts_c) & set(tm_c))}")
    # top-10 overlap in *rank*
    ts_rank = {ft: i for i, (ft, *_ ) in enumerate(ts_c.most_common())}
    tm_rank = {ft: i for i, (ft, *_ ) in enumerate(tm_c.most_common())}
    common = sorted(set(ts_c) & set(tm_c), key=lambda x: -(ts_c[x] / ts_tot + tm_c[x] / tm_tot))
    p("  top-12 shared features by combined share, with TS%/TM% and rank shift:")
    for ft in common[:12]:
        p(f"    {ft:6s} {names.get(ft,'?'):24s} TS {100*ts_c[ft]/ts_tot:6.2f}% (rank {ts_rank[ft]:2d}) | "
          f"TM {100*tm_c[ft]/tm_tot:6.2f}% (rank {tm_rank[ft]:2d})")
    res["asymmetry"] = {
        "only_ts": only_ts, "only_tm": only_tm,
        "n_common": len(set(ts_c) & set(tm_c)),
        "shared_top": [
            {"feature": ft, "ts_pct": 100 * ts_c[ft] / ts_tot, "tm_pct": 100 * tm_c[ft] / tm_tot,
             "ts_rank": ts_rank[ft], "tm_rank": tm_rank[ft]}
            for ft in common[:20]
        ],
    }
    out["features"] = res


def sec_thresholds(f: Formula, out):
    p = print
    p("== THRESHOLD GRID FORENSICS ==")
    res = {}
    for head in ("TS", "TM"):
        thr_by_feat = defaultdict(list)
        for t in f.all_trees(head):
            for s in splits_of(t):
                if s.op in ("<=", ">=", "<", ">") and s.thr is not None:
                    thr_by_feat[s.feature].append(s.thr)
        all_thr = [x for v in thr_by_feat.values() for x in v]
        n = len(all_thr)
        halves = sum(1 for x in all_thr if is_half(x))
        p(f"\n-- {head}: {n} numeric thresholds over {len(thr_by_feat)} features")
        p(f"  on a k+0.5 lattice point : {halves} / {n} = {100.0*halves/n:.2f}%")
        # decimal-length histogram
        dh = Counter(decimals_of(x) for x in all_thr)
        p("  decimal-count histogram : " +
          ", ".join(f"{k}d:{v}" for k, v in sorted(dh.items())))
        # per feature
        p(f"  {'feat':6s} {'name':24s} {'n':>6s} {'distinct':>8s} {'recur':>7s} {'half%':>7s} {'quant':>6s}")
        feats = []
        for ft, thrs in sorted(thr_by_feat.items(), key=lambda kv: -len(kv[1])):
            d = len(set(thrs))
            h = sum(1 for x in thrs if is_half(x))
            q = ft in QUANTISED
            halfpct = 100.0 * h / len(thrs)
            feats.append({"feature": ft, "n": len(thrs), "distinct": d,
                          "recur": len(thrs) / d, "half_pct": halfpct, "quantised": q})
            p(f"  {ft:6s} {load_feature_comments(f.path).get(ft,'?'):24s} {len(thrs):6d} {d:8d} "
              f"{len(thrs)/d:7.2f} {halfpct:7.2f} {'yes' if q else 'no':>6s}")
        # quantised features: are ALL thresholds k+0.5?
        qf = [x for ft in QUANTISED if ft in thr_by_feat for x in thr_by_feat[ft]]
        qh = sum(1 for x in qf if is_half(x))
        p(f"  quantised-feature thresholds: {qh}/{len(qf)} = {100.0*qh/max(1,len(qf)):.2f}% on k+0.5")
        cf = [x for ft in thr_by_feat if ft not in QUANTISED for x in thr_by_feat[ft]]
        ch = sum(1 for x in cf if is_half(x))
        p(f"  continuous-feature thresholds: {ch}/{len(cf)} = {100.0*ch/max(1,len(cf)):.2f}% on k+0.5")
        res[head] = {
            "n_thresholds": n,
            "half_count": halves, "half_pct": 100.0 * halves / n,
            "decimal_histogram": {str(k): v for k, v in sorted(dh.items())},
            "quantised_half_pct": 100.0 * qh / max(1, len(qf)),
            "continuous_half_pct": 100.0 * ch / max(1, len(cf)),
            "per_feature": feats,
        }
    # cross-head threshold sharing
    p("\n-- cross-head threshold sharing (identical numeric thresholds used by both heads)")
    ts_set, tm_set = defaultdict(set), defaultdict(set)
    for head, store in (("TS", ts_set), ("TM", tm_set)):
        for t in f.all_trees(head):
            for s in splits_of(t):
                if s.thr is not None and s.op in ("<=", ">=", "<", ">"):
                    store[s.feature].add(s.thr)
    shared = {}
    for ft in sorted(set(ts_set) & set(tm_set)):
        inter = ts_set[ft] & tm_set[ft]
        if inter:
            shared[ft] = len(inter)
    p(f"  features with shared thresholds: {len(shared)} -> {shared}")
    # global distinct-threshold accounting: one grid per feature, shared by both heads
    ts_all = set()
    tm_all = set()
    for v in ts_set.values():
        ts_all |= v
    for v in tm_set.values():
        tm_all |= v
    total_tests = sum(len(splits_of(t)) for h in ("TS", "TM") for t in f.all_trees(h))
    union = ts_all | tm_all
    p(f"  distinct numeric thresholds: TS={len(ts_all)} TM={len(tm_all)} UNION={len(union)}")
    p(f"  total split tests over both heads: {total_tests}  -> reuse factor "
      f"{total_tests/len(union):.3f}x")
    # are the two heads' grids the same grid?  compare the lowest values per feature
    prefix = {}
    for ft in sorted(set(ts_set) & set(tm_set)):
        a = sorted(ts_set[ft])
        b = sorted(tm_set[ft])
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        prefix[ft] = k
    ident = sum(1 for v in prefix.values() if v == min(len(ts_set[ft]), len(tm_set[ft])))
    p(f"  features whose two heads use an IDENTICAL ordered threshold list: {ident}"
      f" / {len(prefix)}")
    p("  longest common prefix of the two heads' ordered grids (top 12 features by TS usage):")
    for ft, _ in sorted(((ft, len(ts_set[ft])) for ft in prefix), key=lambda kv: -kv[1])[:12]:
        p(f"    {ft:5s} common prefix = {prefix[ft]:3d} of TS {len(ts_set[ft]):3d} / TM {len(tm_set[ft]):3d}")
    f46a = sorted(ts_set.get("F46", []))
    f46b = sorted(tm_set.get("F46", []))
    if f46a and f46b:
        p(f"  F46 lowest 12 thresholds, TS: {f46a[:12]}")
        p(f"  F46 lowest 12 thresholds, TM: {f46b[:12]}")
        p(f"  F46 lowest-12 lists identical: {f46a[:12] == f46b[:12]}")
    res["cross_head_shared"] = shared
    res["distinct_thresholds"] = {
        "ts": len(ts_all), "tm": len(tm_all), "union": len(union),
        "total_split_tests": total_tests,
        "reuse_factor": total_tests / len(union),
        "features_with_identical_ordered_list": ident,
        "common_prefix_lengths": prefix,
    }
    out["thresholds"] = res


def sec_pid(f: Formula, out):
    p = print
    names = load_feature_comments(f.path)
    p("== F56 (PID / product id) GATE ANALYSIS ==")
    # product code table from the PID assignment
    pid_expr = f.assignments.get("PID", "")
    pairs = re.findall(r"CODELIKE\('([A-Za-z]+)'\).*?,\s*(-?\d+)\)", pid_expr)
    # the regex above is order-sensitive; use the explicit structure instead
    raw = re.findall(r"MAX\(CODELIKE\('([A-Za-z]+)'\),CODELIKE\('[a-z]+'\)\),(-?\d+)", pid_expr)
    table = {}
    for sym, code in raw:
        table.setdefault(int(code), sym)
    p(f"  PID table ({len(table)} products):")
    for code in sorted(table):
        p(f"    F56={code:3d} -> {table[code]}")
    res = {"pid_table": {str(k): v for k, v in table.items()}}
    for head in ("TS", "TM"):
        trees = f.all_trees(head)
        with_gate = [t for t in trees if any(s.is_pid() for s in splits_of(t))]
        tot_leaves = sum(len(leaves_of(t)) for t in trees)
        gate_leaves = sum(len(pid_gated_leaves(t)) for t in trees)
        tot_mass = sum(abs(lf.value) for t in trees for lf in leaves_of(t))
        gate_mass = sum(abs(lf.value) for t in trees for lf in pid_gated_leaves(t))
        n_pid_splits = sum(1 for t in trees for s in splits_of(t) if s.is_pid())
        sets = Counter()
        for t in trees:
            for s in splits_of(t):
                if s.is_pid() and s.op == "set":
                    sets[frozenset(s.pid_set)] += 1
        p(f"\n-- {head}")
        p(f"  trees                       : {len(trees)}")
        p(f"  trees containing an F56 gate: {len(with_gate)} ({100.0*len(with_gate)/len(trees):.2f}%)")
        p(f"  F56 split nodes             : {n_pid_splits}")
        p(f"  leaves                      : {tot_leaves}")
        p(f"  leaves behind an F56 gate   : {gate_leaves} ({100.0*gate_leaves/max(1,tot_leaves):.2f}%)")
        p(f"  |leaf| mass                 : {tot_mass:.6g}")
        p(f"  |leaf| mass behind F56 gate : {gate_mass:.6g} ({100.0*gate_mass/max(1,tot_mass):.2f}%)")
        p(f"  distinct F56 sets used      : {len(sets)}")
        # which products are gated, and how often
        prod_hits = Counter()
        for sset, c in sets.items():
            for pid in sset:
                prod_hits[pid] += c
        p("  product-id occurrence in F56 gates (id -> count of gates containing it):")
        p("    " + ", ".join(f"{pid}:{c}" for pid, c in sorted(prod_hits.items())))
        # never-gated products
        never = [c for c in table if c not in prod_hits]
        p(f"  products never appearing in any F56 gate: {sorted(never)}")
        # a typical gate set
        p("  8 most common F56 gate sets:")
        for sset, c in sets.most_common(8):
            syms = sorted(table.get(pid, f"?{pid}") for pid in sset)
            p(f"    x{c:4d}  {{{','.join(syms)}}}")
        res[head] = {
            "n_trees": len(trees),
            "trees_with_pid_gate": len(with_gate),
            "trees_with_pid_gate_pct": 100.0 * len(with_gate) / len(trees),
            "pid_split_nodes": n_pid_splits,
            "total_leaves": tot_leaves,
            "gated_leaves": gate_leaves,
            "gated_leaves_pct": 100.0 * gate_leaves / max(1, tot_leaves),
            "total_abs_mass": tot_mass,
            "gated_abs_mass": gate_mass,
            "gated_abs_mass_pct": 100.0 * gate_mass / max(1, tot_mass),
            "distinct_pid_sets": len(sets),
            "pid_occurrences": {str(k): v for k, v in sorted(prod_hits.items())},
            "products_never_gated": sorted(never),
            "top_sets": [{"codes": sorted(sset), "count": c} for sset, c in sets.most_common(10)],
        }
    out["pid"] = res


def sec_delivery(f: Formula, out):
    p = print
    p("== F57 (days to delivery) + F58/F59 (seasonality) ==")
    res = {}
    for head in ("TS", "TM"):
        trees = f.all_trees(head)
        f57_thr = Counter()
        f57_trees = 0
        f57_splits = 0
        for t in trees:
            hit = False
            for s in splits_of(t):
                if s.feature == "F57":
                    hit = True
                    f57_splits += 1
                    if s.thr is not None:
                        f57_thr[round(s.thr, 6)] += 1
            f57_trees += 1 if hit else 0
        f58 = sum(1 for t in trees for s in splits_of(t) if s.feature == "F58")
        f59 = sum(1 for t in trees for s in splits_of(t) if s.feature == "F59")
        tot = sum(len(splits_of(t)) for t in trees)
        p(f"\n-- {head}")
        p(f"  trees with an F57 split : {f57_trees} ({100.0*f57_trees/len(trees):.2f}%), "
          f"{f57_splits} split nodes ({100.0*f57_splits/tot:.2f}% of all splits)")
        p(f"  F58 splits: {f58}   F59 splits: {f59}")
        p(f"  distinct F57 thresholds: {len(f57_thr)} -> "
          + ", ".join(f"{k:g}" for k, _ in f57_thr.most_common(20)))
        res[head] = {
            "trees_with_f57": f57_trees,
            "trees_with_f57_pct": 100.0 * f57_trees / len(trees),
            "f57_splits": f57_splits,
            "f57_split_pct": 100.0 * f57_splits / tot,
            "f58_splits": f58, "f59_splits": f59,
            "f57_thresholds": {str(k): v for k, v in f57_thr.most_common()},
        }
    out["delivery"] = res


def sec_contracts(f: Formula, out):
    p = print
    p("== CODELIKE CONTRACT CODES -> CALENDAR SPAN ==")
    with open(f.path, "r", encoding="utf-8-sig") as fh:
        text = fh.read()
    # 4-digit codes: `MAX(CODELIKE('AG1906'),CODELIKE('ag1906')))*2019`
    four = {}
    for m in re.finditer(
            r"MAX\(CODELIKE\('([A-Za-z]+)(\d{4})'\),CODELIKE\('[a-z]+(\d{4})'\)\)\)\*(\d{4})", text):
        four[(m.group(1).upper(), m.group(2))] = int(m.group(4))
    # 3-digit codes: `IFELSE(TYEAR>=A AND TYEAR<=B,MAX(CODELIKE('AG906'),CODELIKE('ag906')),0)*YEAR`
    three = {}
    for m in re.finditer(
            r"IFELSE\(TYEAR>=(\d{4}) AND TYEAR<=(\d{4}),"
            r"MAX\(CODELIKE\('([A-Za-z]+)(\d{3})'\),CODELIKE\('[a-z]+(\d{3})'\)\),0\)\)\*(\d{4})", text):
        three[(m.group(3).upper(), m.group(4))] = (int(m.group(1)), int(m.group(2)), int(m.group(6)))
    four = {k: v for k, v in four.items()}
    three_win = dict(three)
    p(f"  distinct 4-digit codes: {len(four)}   distinct 3-digit codes: {len(three)}")

    d4 = [(v, int(n[2:]), sym, n) for (sym, n), v in four.items() if 1 <= int(n[2:]) <= 12]
    d3 = [(w[2], int(n[1:]), sym, n) for (sym, n), w in three_win.items() if 1 <= int(n[1:]) <= 12]
    p(f"  3-digit validity windows (TYEAR guards): {sorted({(w[0], w[1]) for w in three_win.values()})}")
    p("  per-symbol delivery coverage (4-digit codes, first..last delivery month):")
    per = defaultdict(list)
    for (sym, n), v in four.items():
        per[sym].append((v, int(n[2:])))
    for sym in sorted(per):
        v = sorted(per[sym])
        p(f"    {sym:4s} {v[0][0]}-{v[0][1]:02d} .. {v[-1][0]}-{v[-1][1]:02d}  ({len(v)} codes)")
    p(f"  4-digit implied delivery months: {min(d4)[0]}-{min(d4)[0]}-{min(d4)[1]} .. "
      f"{max(d4)[0]}-{max(d4)[0]}-{max(d4)[1]}  (n={len(d4)})")
    if d3:
        p(f"  3-digit implied delivery months (2016-2019 window): "
          f"{min(d3)[0]}-{min(d3)[0]}-{min(d3)[1]} .. {max(d3)[0]}-{max(d3)[0]}-{max(d3)[1]} (n={len(d3)})")
    p(f"  overall span: {min(min(d4), min(d3))[0]} .. {max(max(d4), max(d3))[0]}")
    p("  earliest 12 distinct (symbol,code) by implied date:")
    alld = sorted(d4 + d3)
    seen = set()
    for yr, mm, sym, num in alld:
        if (sym, num) in seen:
            continue
        seen.add((sym, num))
        p(f"    {sym}{num}  -> {yr}-{mm:02d}")
        if len(seen) >= 12:
            break
    p("  latest 12 distinct (symbol,code) by implied date:")
    seen = set()
    for yr, mm, sym, num in reversed(alld):
        if (sym, num) in seen:
            continue
        seen.add((sym, num))
        p(f"    {sym}{num}  -> {yr}-{mm:02d}")
        if len(seen) >= 12:
            break
    # which symbols have both 4-digit and 3-digit series
    s4 = {s for (s, _) in four}
    s3 = {s for (s, _) in three}
    p(f"  symbols with 4-digit codes only : {sorted(s4 - s3)}")
    p(f"  symbols with 3-digit codes only : {sorted(s3 - s4)}")
    p(f"  symbols with both generations   : {sorted(s3 & s4)}")
    p(f"  all symbols ({len(s4 | s3)}): {sorted(s4 | s3)}")
    # TYEAR guard range
    guard = sorted(set(int(x) for x in re.findall(r"TYEAR>=(\d+) AND TYEAR<=(\d+)", text)
                       for x in [x])) if False else None
    yrs = re.findall(r"TYEAR>=\d+ AND TYEAR<=\d+", text)
    p(f"  TYEAR guard occurrences: {len(yrs)} (distinct forms: {sorted(set(yrs))})")
    out["contracts"] = {
        "n_four_digit": len(four), "n_three_digit": len(three),
        "min4": list(min(d4)[:2]), "max4": list(max(d4)[:2]),
        "min3": list(min(d3)[:2]) if d3 else None,
        "max3": list(max(d3)[:2]) if d3 else None,
        "symbols_4": sorted(s4), "symbols_3": sorted(s3),
        "symbols_both": sorted(s3 & s4),
        "tyear_guards": len(yrs),
        "four_digit_codes": sorted(four.keys()),
        "three_digit_codes": sorted(three.keys()),
    }


def sec_scaling(f: Formula, out):
    p = print
    p("== FEATURE SCALING CLASSIFICATION ==")
    names = load_feature_comments(f.path)
    quant, cont, other = [], [], []
    for i in range(60):
        key = f"F{i}"
        expr = f.assignments.get(key)
        if expr is None:
            other.append(key)
            continue
        if "INTPART" in expr and "10000" in expr:
            quant.append(key)
        else:
            cont.append(key)
    p(f"  integer-quantised (INTPART(x*10000), clip [-20,20] then *10000): {len(quant)}")
    p(f"    {quant}")
    p(f"  not quantised: {len(cont)}")
    p(f"    {cont}")
    if other:
        p(f"  definitions not found in assignment table: {other}")
    # clip evidence
    clip = sum(1 for i in range(28) if "MAX(-20,MIN(20," in (f.assignments.get(f"F{i}") or ""))
    p(f"  of F0..F27, expressions containing the clip MAX(-20,MIN(20,...)): {clip}")
    # which continuous features are ratios vs levels
    p("  continuous-feature expression shapes:")
    for key in cont:
        expr = f.assignments.get(key) or ""
        shape = "ratio/pct" if "/" in expr else "level"
        has_null = "ISNULL" in expr
        p(f"    {key:5s} {names.get(key,'?'):26s} {shape:10s} null-guarded={has_null}")
    out["scaling"] = {"quantised": quant, "continuous": cont, "missing": other,
                      "clipped_count": clip}


def sec_readout(f: Formula, out):
    p = print
    p("== READOUT DYNAMICS (TSSUM / TMSUM -> SIDE, CONF) ==")
    res = {}
    for head, label in (("TS", "TSSUM"), ("TM", "TMSUM")):
        trees = f.all_trees(head)
        vals = [lf.value for t in trees for lf in leaves_of(t)]
        # The tree output is a sum of one leaf per tree; the reachable range is
        # [sum(neg leaves), sum(pos leaves)].
        lo = sum(v for v in vals if v < 0)
        hi = sum(v for v in vals if v > 0)
        # "all-left" bound: sum over trees of max leaf, "all-right": min leaf
        per_tree_max = sum(max(lf.value for lf in leaves_of(t)) for t in trees)
        per_tree_min = sum(min(lf.value for lf in leaves_of(t)) for t in trees)
        # equal-leaf-count approximation of the typical magnitude:
        # a random path picks one leaf per tree
        mean_leaf = sum(vals) / len(vals)
        p(f"\n-- {head} ({label})")
        p(f"  leaves: {len(vals)}   sum={sum(vals):.6g}  mean leaf={mean_leaf:.6g}")
        p(f"  per-tree max sum (upper bound) : {per_tree_max:.6g}")
        p(f"  per-tree min sum (lower bound) : {per_tree_min:.6g}")
        p(f"  naive sum-of-negatives / sum-of-positives: {lo:.6g} / {hi:.6g}")
        # typical |sum| under a random-leaf model (mean and std via independence)
        mean_s = sum(sum(lf.value for lf in leaves_of(t)) / len(leaves_of(t)) for t in trees)
        var_s = 0.0
        for t in trees:
            lv = [lf.value for lf in leaves_of(t)]
            m = sum(lv) / len(lv)
            var_s += sum((x - m) ** 2 for x in lv) / len(lv)
        sd = math.sqrt(var_s)
        p(f"  random-leaf model: E[{label}]={mean_s:.6g}  sd={sd:.6g}")
        p(f"  P({label} >= 0) under the model = {0.5 * (1 + math.erf(mean_s/(sd*math.sqrt(2)))) if sd>0 else float('nan'):.4f}")
        res[head] = {
            "n_leaves": len(vals),
            "sum": sum(vals), "mean_leaf": mean_leaf,
            "per_tree_max_sum": per_tree_max, "per_tree_min_sum": per_tree_min,
            "random_model_mean": mean_s, "random_model_sd": sd,
            "p_nonneg_random_model": 0.5 * (1 + math.erf(mean_s / (sd * math.sqrt(2)))) if sd > 0 else None,
        }
    # confidence mapping
    tm = res["TM"]
    for q in (0.05, 0.25, 0.5, 0.75, 0.95):
        pass
    p("\n-- RCONF = EXP(clamp(TMSUM, -8, 8))")
    for name, s in (("random-leaf mean", tm["random_model_mean"]),
                    ("random-leaf sd", tm["random_model_sd"])):
        p(f"  {name:20s} = {s:.6g}  -> EXP() = {math.exp(min(8, max(-8, s))):.6f}")
    p(f"  clamp floor EXP(-8) = {math.exp(-8):.6g}   ceiling EXP(+8) = {math.exp(8):.6g}")
    p("  NOTE: a TMSUM within +/-0.01 of zero maps to CONF in [0.990, 1.010].")
    out["readout"] = res


# --------------------------------------------------------------------------



def sec_structure(f: Formula, out):
    """Leaf-budget invariant, boosting-round behaviour, tree-shape diagnostics."""
    p = print
    p("== STRUCTURE: leaf budget, boosting rounds, tree shape ==")
    res = {}
    for head in ("TS", "TM"):
        trees = f.all_trees(head)
        nsplit = Counter(len(splits_of(t)) for t in trees)
        nleaf = Counter(len(leaves_of(t)) for t in trees)
        sums = [sum(lf.value for lf in leaves_of(t)) for t in trees]
        med = []
        for t in trees:
            mags = sorted(abs(lf.value) for lf in leaves_of(t))
            med.append(mags[len(mags) // 2])
        leafvals = [lf.value for t in trees for lf in leaves_of(t)]
        vc = Counter(leafvals)
        reused = sum(c for v, c in vc.items() if c > 1)
        dup_sib = 0
        for t in trees:
            for _, n in walk(t):
                if isinstance(n, Split):
                    l, r = n.left, n.right
                    if isinstance(l, Leaf) and isinstance(r, Leaf) and l.value == r.value:
                        dup_sib += 1
        p(f"\n-- {head}")
        p(f"  splits-per-tree histogram : {dict(nsplit)}")
        p(f"  leaves-per-tree histogram : {dict(nleaf)}")
        p(f"  distinct leaf values overall: {len(vc)} over {len(leafvals)} leaves "
          f"({reused} leaves reuse an already-seen value = {100.0*reused/len(leafvals):.2f}%)")
        p(f"  sibling leaf pairs with identical value (merge evidence): {dup_sib}")
        p(f"  per-tree leaf-sum: min={min(sums):.6g} max={max(sums):.6g} "
          f"mean={sum(sums)/len(sums):.6g} sd={statistics.pstdev(sums):.6g}")
        p(f"  tree 0 leaf-sum = {sums[0]:.6g}   tree 1..9 leaf-sums = "
          + ", ".join(f"{s:.4g}" for s in sums[1:10]))
        p(f"  per-tree median |leaf|: first 5 = {[round(x,6) for x in med[:5]]}  "
          f"last 5 = {[round(x,6) for x in med[-5:]]}")
        t0 = trees[0]
        v0 = [lf.value for lf in leaves_of(t0)]
        p(f"  tree 0 leaf signs: pos={sum(1 for x in v0 if x>0)} neg={sum(1 for x in v0 if x<0)} "
          f"min={min(v0):.6g} max={max(v0):.6g} mean={sum(v0)/len(v0):.6g}")
        allpos = sum(1 for t in trees if all(lf.value > 0 for lf in leaves_of(t)))
        allneg = sum(1 for t in trees if all(lf.value < 0 for lf in leaves_of(t)))
        p(f"  trees with all-positive leaves: {allpos}; all-negative: {allneg}")
        roots = Counter((t.feature, t.op, t.thr, t.pid_set) for t in trees)
        p(f"  distinct root splits: {len(roots)} over {len(trees)} trees "
          f"(max reuse {roots.most_common(1)[0][1]})")
        res[head] = {
            "splits_per_tree": {str(k): v for k, v in nsplit.items()},
            "leaves_per_tree": {str(k): v for k, v in nleaf.items()},
            "distinct_leaf_values": len(vc),
            "leaf_values_reused_pct": 100.0 * reused / len(leafvals),
            "sibling_identical_leaf_pairs": dup_sib,
            "per_tree_leaf_sum_mean": sum(sums) / len(sums),
            "per_tree_leaf_sum_sd": statistics.pstdev(sums),
            "tree0_leaf_sum": sums[0],
            "tree0_leaf_mean": sum(v0) / len(v0),
            "tree0_leaf_min": min(v0), "tree0_leaf_max": max(v0),
            "trees_all_positive_leaves": allpos,
            "trees_all_negative_leaves": allneg,
            "distinct_root_splits": len(roots),
            "median_abs_leaf_first5": med[:5], "median_abs_leaf_last5": med[-5:],
        }
    out["structure"] = res


def sec_grid(f: Formula, out):
    """The shared candidate-threshold grid: geometry and cross-head identity."""
    p = print
    p("== CANDIDATE-THRESHOLD GRID ==")
    names = load_feature_comments(f.path)
    grids = {}
    for head in ("TS", "TM"):
        g = defaultdict(set)
        for t in f.all_trees(head):
            for s in splits_of(t):
                if s.thr is not None and s.op in ("<=", ">=", "<", ">"):
                    g[s.feature].add(s.thr)
        grids[head] = g
    rows = []
    p(f"  {'feat':6s} {'name':24s} {'TSd':>5s} {'TMd':>5s} {'shared':>7s} {'union':>6s} "
      f"{'min':>14s} {'max':>14s} {'gap@1':>10s} {'gap@mid':>10s} {'gap@end':>10s}")
    for ft in sorted(set(grids["TS"]) | set(grids["TM"])):
        a, b = grids["TS"].get(ft, set()), grids["TM"].get(ft, set())
        u = sorted(a | b)
        if len(u) < 3:
            continue
        gaps = [u[i + 1] - u[i] for i in range(len(u) - 1)]
        g1, gm, ge = gaps[0], gaps[len(gaps) // 2], gaps[-1]
        sh = len(a & b)
        rows.append({"feature": ft, "name": names.get(ft, "?"), "ts_distinct": len(a),
                     "tm_distinct": len(b), "shared": sh, "union": len(u),
                     "min": u[0], "max": u[-1],
                     "gap_first": g1, "gap_mid": gm, "gap_last": ge})
        p(f"  {ft:6s} {names.get(ft,'?'):24s} {len(a):5d} {len(b):5d} {sh:7d} {len(u):6d} "
          f"{u[0]:14.8g} {u[-1]:14.8g} {g1:10.4g} {gm:10.4g} {ge:10.4g}")
    p("")
    p("  spacing-profile shape (an equal-frequency grid of a unimodal density gives a gap")
    p("  profile that shrinks then grows; a uniform grid gives flat gaps):")
    for ft in ("F46", "F38", "F44", "F17", "F57", "F32", "F30", "F53"):
        u = sorted(grids["TS"].get(ft, set()) | grids["TM"].get(ft, set()))
        if len(u) < 9:
            continue
        gaps = [u[i + 1] - u[i] for i in range(len(u) - 1)]
        k = max(3, len(gaps) // 10)
        head_g = sum(gaps[:k]) / k
        mid_g = sum(gaps[len(gaps)//2-k//2:len(gaps)//2+k//2]) / max(1, k)
        tail_g = sum(gaps[-k:]) / k
        p(f"    {ft:5s} mean gap  head={head_g:12.6g}  mid={mid_g:12.6g}  tail={tail_g:12.6g}"
          f"   ratio head/mid={head_g/mid_g:8.2f}  tail/mid={tail_g/mid_g:8.2f}")
    out["grid"] = {"per_feature": rows}



SECTIONS = {
    "layout": sec_layout,
    "trees": sec_trees,
    "features": sec_features,
    "thresholds": sec_thresholds,
    "pid": sec_pid,
    "delivery": sec_delivery,
    "contracts": sec_contracts,
    "scaling": sec_scaling,
    "readout": sec_readout,
    "structure": sec_structure,
    "grid": sec_grid,
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--formula", default="yukaCTA.txt", help="path to yukaCTA.txt")
    ap.add_argument("--json", action="store_true", help="also dump JSON to stdout")
    ap.add_argument("sections", nargs="+", help="section name(s) or 'all'")
    args = ap.parse_args(argv)

    secs = list(SECTIONS) if "all" in args.sections else args.sections
    for s in secs:
        if s not in SECTIONS:
            print(f"unknown section {s!r}; known: {sorted(SECTIONS)}", file=sys.stderr)
            return 2

    f = Formula(args.formula)
    out = {}
    for s in secs:
        SECTIONS[s](f, out)
    if args.json:
        with open(os.path.splitext(args.formula)[0] + ".probe.json", "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2, ensure_ascii=False, default=str)
        print(f"\n[json written to {os.path.splitext(args.formula)[0]}.probe.json]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
