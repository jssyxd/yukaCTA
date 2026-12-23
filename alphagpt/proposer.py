"""Factor proposer for the AlphaGPT mining loop.

AlphaGPT upstream does **not** call an LLM: its "GPT" is a small causal
transformer (``model_core/alphagpt.py``) that is trained by REINFORCE on a
reward from ``MemeBacktest``.  That is a *policy search*, not a semantic
proposer, and on CPU it is far too slow to be useful here (1000 steps x 8192
sampled formulas).

So this module supplies the missing piece: a **semantic proposer** that asks
an LLM for expressions in AlphaGPT's DSL, and a deterministic **random
proposer** used as a fallback (and as the control group when measuring what
the LLM actually contributes).

The feedback loop is the interesting part.  Every iteration the proposer is
shown:

* the operator vocabulary and the feature descriptions;
* the expressions tried so far with their train/valid Sharpe;
* the incumbent, so the model can try to beat it rather than repeat it.

Only expressions that parse *and* evaluate are accepted; invalid proposals
are counted separately (they still count towards the multiple-testing burden
the Credal reviewer needs).
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import dsl
from .fitness import EXCLUDED_OPS

__all__ = ["LLMProposer", "RandomProposer", "Proposal", "build_prompt", "parse_proposals"]

#: Operators the proposer may use (upstream set minus the look-ahead ones).
PROPOSABLE_OPS: tuple[str, ...] = tuple(
    op for op in dsl.OP_NAMES if op not in EXCLUDED_OPS
)

_EXPR_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\s*\([^()]*\)")


@dataclass
class Proposal:
    """One candidate expression proposed in an iteration."""

    expression: str
    source: str = "llm"
    raw: str = ""
    error: str | None = None
    accepted: bool = False
    metrics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# prompt construction
# ---------------------------------------------------------------------------
def _feature_doc_lines(feature_docs: Mapping[str, Any]) -> list[str]:
    feats = (feature_docs or {}).get("features", {})
    if not feats:
        return [f"{name}: (no description)" for name in dsl.FEATURE_NAMES]
    return [f"{name}: {feats.get(name, '(no description)')}" for name in dsl.FEATURE_NAMES]


def build_prompt(
    iteration: int,
    n_proposals: int,
    feature_docs: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
    incumbent: Mapping[str, Any] | None,
    max_nodes: int = 12,
) -> str:
    """Build the proposer prompt for one iteration."""
    ops = "\n".join(f"- {op}(...): {dsl.describe_op(op)}" for op in PROPOSABLE_OPS)
    feats = "\n".join(_feature_doc_lines(feature_docs))
    avoid = (feature_docs or {}).get("avoid", {})

    lines = [
        "You are a quantitative factor researcher mining a crypto 60-minute-bar factor library.",
        "",
        "The factors are written in a small expression language (AlphaGPT's DSL).",
        "An expression is a function call; features are f0..f59; there are NO numeric",
        "literals and NO variables. Example:",
        "    ADD(DELAY1(f0), NEG(f3))",
        "    MUL(SIGN(f13), SUB(f20, f21))",
        "",
        "Available operators:",
        ops,
        "",
        "Available features:",
        feats,
        "",
        f"Constraints: at most {max_nodes} nodes per expression; only the operators listed "
        "above may be used; no nested calls beyond what is shown; every expression must be "
        "a single expression (no arithmetic outside a call).",
    ]
    if avoid:
        lines.append(
            "Do not use these features: "
            + ", ".join(f"{k} ({v})" for k, v in avoid.items())
        )
    if incumbent:
        lines += [
            "",
            "Current best factor found so far:",
            f"    {incumbent.get('expression')}",
            f"    train net Sharpe {incumbent.get('fitness'):.3f}, "
            f"valid net Sharpe {incumbent.get('valid_sharpe', float('nan')):.3f}, "
            f"IC {incumbent.get('ic', float('nan')):.4f}, "
            f"turnover/bar {incumbent.get('turnover', float('nan')):.4f}",
            "Propose factors that are *different in character* from it: try other features, "
            "other horizons, other combinations of operators.",
        ]
    if history:
        lines += ["", "Previously tried (do not repeat these):"]
        for h in history[-40:]:
            lines.append(
                f"    {h.get('expression')}  -> train Sharpe "
                f"{float(h.get('fitness', float('nan'))):.3f} "
                f"(valid {float(h.get('valid_sharpe', float('nan'))):.3f})"
            )
    lines += [
        "",
        f"Propose exactly {n_proposals} new expressions, one per line, each on its own line,",
        "in the exact format `OP(ARG, ARG)` with no numbering, no explanation and no",
        "markdown fences. Start your reply with the first expression.",
    ]
    return "\n".join(lines)


def parse_proposals(text: str, max_nodes: int = 12) -> list[Proposal]:
    """Extract candidate expressions from a free-form LLM reply.

    Accepts both bare expression lines and expressions embedded in prose.
    Each candidate is validated by the parser; invalid ones are kept (with
    ``accepted=False``) so the caller can count them.
    """
    out: list[Proposal] = []
    seen: set[str] = set()
    candidates: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        line = re.sub(r"^[-*#>\s\d.)]+", "", line).strip()
        if not line:
            continue
        for match in _EXPR_RE.finditer(line):
            candidates.append(match.group(0).strip())
        if line and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\s*\([^()]*\)", line):
            if line not in candidates:
                candidates.append(line)
    for cand in candidates:
        text_form = re.sub(r"\s+", "", cand)
        if text_form in seen:
            continue
        seen.add(text_form)
        try:
            tokens = dsl.parse(text_form, dsl.FEATURE_NAMES)
        except dsl.DslError as exc:
            out.append(Proposal(expression=text_form, source="llm", raw=cand, error=str(exc)))
            continue
        if len(tokens) > max_nodes:
            out.append(
                Proposal(
                    expression=text_form,
                    source="llm",
                    raw=cand,
                    error=f"too many nodes ({len(tokens)} > {max_nodes})",
                )
            )
            continue
        used = {
            dsl.OP_NAMES[t - len(dsl.FEATURE_NAMES)]
            for t in tokens
            if t >= len(dsl.FEATURE_NAMES)
        }
        blocked = sorted(used & set(EXCLUDED_OPS))
        if blocked:
            out.append(
                Proposal(
                    expression=text_form,
                    source="llm",
                    raw=cand,
                    error="operator(s) not allowed: " + ", ".join(blocked),
                )
            )
            continue
        out.append(Proposal(expression=text_form, source="llm", raw=cand, accepted=True))
    return out


# ---------------------------------------------------------------------------
# proposers
# ---------------------------------------------------------------------------
class LLMProposer:
    """Semantic proposer backed by an LLM (see ``alphagpt/llm_shim.py``)."""

    def __init__(self, client, feature_docs: Mapping[str, Any] | None = None,
                 max_nodes: int = 12, temperature: float = 0.9):
        self.client = client
        self.feature_docs = feature_docs or {}
        self.max_nodes = int(max_nodes)
        self.temperature = float(temperature)

    def propose(self, iteration: int, n_proposals: int, history: Sequence[Mapping[str, Any]],
                incumbent: Mapping[str, Any] | None) -> list[Proposal]:
        prompt = build_prompt(
            iteration, n_proposals, self.feature_docs, history, incumbent, self.max_nodes
        )
        try:
            reply = self.client.complete(prompt)
        except Exception as exc:  # LLM down -> caller falls back
            return [Proposal(expression="", source="llm-error", raw=str(exc), error=str(exc))]
        props = parse_proposals(reply, self.max_nodes)[:n_proposals]
        if not props:
            props = [
                Proposal(
                    expression="",
                    source="llm-empty",
                    raw=reply[:500],
                    error="no parsable expression in the reply",
                )
            ]
        return props


class RandomProposer:
    """Deterministic random proposer (control group / offline fallback).

    Samples uniformly from the operator set, building a random expression
    tree.  Seeded, so a run is reproducible.
    """

    def __init__(self, seed: int = 0, max_nodes: int = 12,
                 feature_names: Sequence[str] = dsl.FEATURE_NAMES):
        self.rng = random.Random(seed)
        self.max_nodes = int(max_nodes)
        self.feature_names = tuple(feature_names)

    def _random_expr(self, depth: int, budget: list[int]) -> str:
        budget[0] -= 1
        if depth <= 0 or budget[0] <= 0:
            return self.rng.choice(self.feature_names)
        op = self.rng.choice(PROPOSABLE_OPS)
        arity = dsl.OP_ARITY[op]
        args = [self._random_expr(depth - 1, budget) for _ in range(arity)]
        return f"{op}({', '.join(args)})"

    def propose(self, iteration: int, n_proposals: int, history: Sequence[Mapping[str, Any]],
                incumbent: Mapping[str, Any] | None) -> list[Proposal]:
        seen = {str(h.get("expression", "")).replace(" ", "") for h in history}
        out: list[Proposal] = []
        for _ in range(n_proposals):
            budget = [self.max_nodes]
            expr = self._random_expr(self.rng.randint(1, 3), budget)
            expr = expr.replace(" ", "")
            if expr in seen:
                continue
            seen.add(expr)
            try:
                dsl.parse(expr, self.feature_names)
            except dsl.DslError:
                continue
            out.append(Proposal(expression=expr, source="random", accepted=True))
        return out


def load_feature_docs(path: str | Path | None = None) -> dict[str, Any]:
    """Load ``alphagpt/config/feature_docs.json``."""
    if path is None:
        path = Path(__file__).resolve().parent / "config" / "feature_docs.json"
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))
