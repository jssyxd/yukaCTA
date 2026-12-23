"""Tests for the frozen Wave 3 selection-rule parser."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import pytest  # noqa: E402

from yuka.ml.rule import (  # noqa: E402
    DEFAULT_RULE_PATH,
    EXPECTED_KEYS,
    load_rule,
    parse_rule_text,
)


def test_load_rule_frozen_constants() -> None:
    rule = load_rule()
    assert rule.d0 == "B"
    assert str(rule.holdout_start_utc) == "2025-12-20 00:00:00+00:00"
    assert str(rule.holdout_end_utc) == "2026-12-20 00:00:00+00:00"
    assert rule.gap_bars == 49
    assert rule.execution_lag_bars == 1
    assert rule.label_horizon_bars == 24
    assert rule.max_holding_bars == 24
    assert rule.embargo_bars == 24
    assert rule.weight_half_life_days == 180.0
    assert rule.weight_floor == 0.25
    assert rule.weight_normalization == "mean_one_per_train_fold"
    assert rule.weight_scope == "train_only"
    assert rule.inherited_trials == 363
    assert rule.fee_bps_one_way == 5.5
    assert rule.slippage_bps_one_way == 2.0
    assert rule.bootstrap_resamples >= 5000
    assert rule.bootstrap_seed == 20261222
    assert rule.information_span_bars == 25
    assert len(rule.hash) == 64


def test_hash_is_deterministic_and_matches_canonical_block() -> None:
    rule = load_rule()
    assert rule.hash == load_rule().hash
    assert rule.to_dict() == load_rule().to_dict()


def _mutate(mutator):
    text = DEFAULT_RULE_PATH.read_text(encoding="utf-8")
    start = text.index("```json")
    end = text.index("```", start + 7)
    block = json.loads(text[text.index("\n", start) + 1:end])
    mutator(block)
    new_block = json.dumps(block, indent=2)
    return text[:start] + "```json\n" + new_block + "\n" + text[end:]


def test_missing_json_block_fails() -> None:
    with pytest.raises(ValueError):
        parse_rule_text("# no block here")


def test_multiple_json_blocks_fail() -> None:
    text = DEFAULT_RULE_PATH.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        parse_rule_text(text + "\n```json\n{}\n```\n")


def test_missing_key_fails() -> None:
    def drop(block):
        del block["gap_bars"]

    with pytest.raises(ValueError, match="schema changed"):
        parse_rule_text(_mutate(drop))


def test_extra_key_fails() -> None:
    def add(block):
        block["unexpected"] = 1

    with pytest.raises(ValueError, match="schema changed"):
        parse_rule_text(_mutate(add))


def test_wrong_type_fails() -> None:
    def wrong(block):
        block["gap_bars"] = "49"

    with pytest.raises(ValueError, match="integer"):
        parse_rule_text(_mutate(wrong))


def test_inconsistent_gap_fails() -> None:
    def gap(block):
        block["gap_bars"] = 50

    with pytest.raises(ValueError, match="inconsistent|frozen gap_bars"):
        parse_rule_text(_mutate(gap))


def test_changed_holdout_fails() -> None:
    def holdout(block):
        block["holdout_start_utc"] = "2025-01-01T00:00:00Z"

    with pytest.raises(ValueError, match="holdout_start_utc changed"):
        parse_rule_text(_mutate(holdout))


def test_expected_keys_match_loaded_rule() -> None:
    assert set(load_rule().raw) == set(EXPECTED_KEYS)
    assert copy.deepcopy(load_rule().raw) == load_rule().to_dict()
