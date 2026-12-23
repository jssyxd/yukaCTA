#!/usr/bin/env python3
"""Self-checking tests for the credal review layer.

Run directly (no pytest needed):

    python src/yuka/test_credal.py

Exit code 0 = all tests passed, 1 = at least one failure.

The adversarial cases are the point of this file: a deliberately overfit round
must be REJECTED, an honestly validated round must be ACCEPTED, a record with a
purge/embargo violation must be REJECTED, and reviewing the same record twice
must give byte-identical output.
"""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # repo root
sys.path.insert(0, os.path.join(ROOT, "src"))

from yuka import credal  # noqa: E402

EXAMPLES = os.path.join(ROOT, "spec", "examples")
HONEST = os.path.join(EXAMPLES, "honest.json")
OVERFIT = os.path.join(EXAMPLES, "overfit.json")
INSUFFICIENT = os.path.join(EXAMPLES, "insufficient_evidence.json")

REQUIRED_VERDICT_FIELDS = (
    "verdict", "credal_sharpe_lower", "credal_sharpe_upper", "point_sharpe",
    "effective_hypotheses", "adjusted_p_value", "checks", "blocking_reasons",
    "required_next_actions", "provenance",
)

VALID_VERDICTS = {"accept", "accept_with_caution", "reject", "insufficient_evidence"}


def _load(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _check_by_name(verdict: dict, name: str) -> dict:
    for c in verdict["checks"]:
        if c["name"] == name:
            return c
    raise AssertionError(f"check {name!r} missing from verdict")


# --------------------------------------------------------------------------- #
# 1. The three canonical example records
# --------------------------------------------------------------------------- #

def test_honest_record_is_accepted():
    v = credal.review_file(HONEST)
    assert v["verdict"] == "accept", (
        f"honest record must be accepted, got {v['verdict']}: "
        f"{v['blocking_reasons']} / {v['evidence_gaps']}")
    assert not v["blocking_reasons"]
    assert v["credal_sharpe_lower"] > 0
    assert v["credal_sharpe_lower"] <= v["point_sharpe"] <= v["credal_sharpe_upper"]
    assert v["effective_hypotheses"] == 3
    assert v["adjusted_p_value"] is not None and v["adjusted_p_value"] <= 0.05
    assert v["deflated_sharpe_probability"] >= 0.95


def test_overfit_record_is_rejected():
    v = credal.review_file(OVERFIT)
    assert v["verdict"] == "reject", f"overfit record must be rejected, got {v['verdict']}"
    assert v["blocking_reasons"], "a rejection must carry blocking reasons"
    # The specific failures that make this record indefensible.
    for name in ("purged_embargo_integrity", "look_ahead_red_flags",
                 "deflated_sharpe", "credal_sharpe_bounds", "stability"):
        assert _check_by_name(v, name)["verdict"] == "fail", \
            f"check {name} should have failed for the overfit record"
    # The overfit record must be one a naive reviewer would wave through.
    assert v["point_sharpe"] > 1.0
    assert v["provenance"]["round_id"] == "r-2025-overfit-0042"


def test_insufficient_record_abstains():
    v = credal.review_file(INSUFFICIENT)
    assert v["verdict"] == "insufficient_evidence", \
        f"expected abstention, got {v['verdict']}"
    # Abstention is not an accusation.
    assert v["blocking_reasons"] == []
    assert v["evidence_gaps"], "an abstention must name the missing evidence"
    assert any("oos_n_bars" in g for g in v["evidence_gaps"])


# --------------------------------------------------------------------------- #
# 2. Integrity violations
# --------------------------------------------------------------------------- #

def test_purge_embargo_violation_is_rejected():
    """A record that declares a purge but does not apply it must be rejected."""
    rec = _load(HONEST)
    # Keep oos_start strictly after is_end (the validator requires that) but
    # shrink the gap to a single bar, far below purge+embargo = 48 bars.
    rec["data"]["is_period"]["end"] = "2020-12-31T23:00:00Z"
    rec["data"]["oos_period"]["start"] = "2021-01-01T00:00:00Z"
    v = credal.review_record(rec)
    assert v["verdict"] == "reject", f"expected reject, got {v['verdict']}"
    assert _check_by_name(v, "purged_embargo_integrity")["verdict"] == "fail"
    assert any("purged_embargo_integrity" in b for b in v["blocking_reasons"])


def test_embargo_violation_is_rejected():
    rec = _load(HONEST)
    rec["data"]["embargo_horizon_bars"] = 5000   # claim an embargo that is absent
    v = credal.review_record(rec)
    assert v["verdict"] == "reject"
    assert _check_by_name(v, "purged_embargo_integrity")["verdict"] == "fail"


def test_zero_lag_with_close_execution_is_look_ahead():
    rec = _load(HONEST)
    rec["strategy"]["signal_lag_bars"] = 0
    rec["strategy"]["execution_price"] = "close"
    v = credal.review_record(rec)
    assert _check_by_name(v, "look_ahead_red_flags")["verdict"] == "fail"
    assert v["verdict"] == "reject"


def test_implausible_turnover_is_rejected():
    rec = _load(HONEST)
    rec["performance"]["turnover_per_bar"] = 1.4
    v = credal.review_record(rec)
    assert _check_by_name(v, "look_ahead_red_flags")["verdict"] == "fail"


def test_selection_on_oos_is_rejected():
    rec = _load(HONEST)
    rec["hypothesis_search"]["selection_used_oos"] = True
    v = credal.review_record(rec)
    assert v["verdict"] == "reject"
    assert _check_by_name(v, "data_snooping_reuse")["verdict"] == "fail"


# --------------------------------------------------------------------------- #
# 3. Determinism
# --------------------------------------------------------------------------- #

def test_verdicts_are_deterministic():
    for path in (HONEST, OVERFIT, INSUFFICIENT):
        a = credal.verdict_to_json(credal.review_file(path))
        b = credal.verdict_to_json(credal.review_file(path))
        assert a == b, f"verdict for {path} is not deterministic"


def test_same_record_reviewed_twice_is_byte_identical():
    """Not just equal as dicts — the serialised bytes must match."""
    a = credal.verdict_to_json(credal.review_file(OVERFIT)).encode("utf-8")
    b = credal.verdict_to_json(credal.review_file(OVERFIT)).encode("utf-8")
    assert a == b
    assert len(a) > 0


def test_record_hash_is_stable_and_content_addressed():
    v1 = credal.review_file(HONEST)
    v2 = credal.review_file(HONEST)
    assert v1["provenance"]["record_sha256"] == v2["provenance"]["record_sha256"]
    assert len(v1["provenance"]["record_sha256"]) == 64
    rec = _load(HONEST)
    rec["round_id"] = "changed"
    v3 = credal.review_record(rec)
    assert v3["provenance"]["record_sha256"] != v1["provenance"]["record_sha256"]


# --------------------------------------------------------------------------- #
# 4. The statistics
# --------------------------------------------------------------------------- #

def test_multiple_testing_deflation_penalises_a_big_search():
    """The same Sharpe must look worse when 5000 trials were tried."""
    rec = _load(HONEST)
    few = credal.review_record(rec)
    rec["hypothesis_search"].update({
        "n_trials": 5000,
        "n_factor_expressions_tried": 1200,
        "n_thresholds_tuned": 12,
        "n_rounds_on_same_data": 6,
    })
    many = credal.review_record(rec)
    assert many["effective_hypotheses"] > few["effective_hypotheses"]
    assert many["credal_sharpe_lower"] < few["credal_sharpe_lower"]
    assert many["deflated_sharpe_probability"] < few["deflated_sharpe_probability"]
    assert many["adjusted_p_value"] > few["adjusted_p_value"]
    assert many["verdict"] in ("reject", "insufficient_evidence", "accept_with_caution")


def test_effective_hypotheses_cannot_be_gamed_by_under_reporting():
    """Under-reporting n_trials must not shrink N_eff below the implied search."""
    rec = _load(HONEST)
    rec["hypothesis_search"].update({
        "n_trials": 2,
        "n_factor_expressions_tried": 1000,
        "n_thresholds_tuned": 10,
        "n_rounds_on_same_data": 4,
    })
    v = credal.review_record(rec)
    assert v["effective_hypotheses"] == 1000 * 11 * 4
    assert "implied" in v["effective_hypotheses_basis"]


def test_credal_lower_bound_is_named_and_below_the_point_estimate():
    v = credal.review_file(HONEST)
    assert v["credal_sharpe_lower_name"] == credal.CREDAL_LOWER_NAME == "S_worst"
    assert v["credal_sharpe_lower_description"]
    assert v["credal_sharpe_lower"] < v["point_sharpe"]
    assert v["point_sharpe"] < v["credal_sharpe_upper"]


def test_verdict_is_driven_by_the_lower_bound_not_the_point_estimate():
    """A record with a strong point Sharpe but a non-positive worst case is rejected."""
    rec = _load(HONEST)
    rec["performance"]["sharpe_oos_annual"] = 0.05
    v = credal.review_record(rec)
    assert v["credal_sharpe_lower"] <= 0
    assert v["verdict"] == "reject", "the point estimate must not rescue the record"


def test_minimum_detectable_sharpe_is_reported():
    v = credal.review_file(HONEST)
    mds = v["minimum_detectable_sharpe"]
    assert mds is not None and mds > 0
    stat = _check_by_name(v, "sample_size_adequacy")["statistic"]
    assert stat["oos_bars_needed_for_80pct_power"] >= 0


def test_cost_sensitivity_reports_break_even():
    v = credal.review_file(HONEST)
    stat = _check_by_name(v, "cost_sensitivity")["statistic"]
    assert stat["break_even_display"]
    assert stat["gross_to_net_sharpe_drop_fraction"] is not None
    # The overfit record breaks even below 2x costs.
    vo = credal.review_file(OVERFIT)
    be = _check_by_name(vo, "cost_sensitivity")["statistic"]["break_even_cost_multiple"]
    assert be is not None and be < 2.0


def test_stability_fraction_is_computed_from_subwindows():
    v = credal.review_file(HONEST)
    frac = v["stability_fraction_profitable"]
    assert frac == 7 / 8
    vo = credal.review_file(OVERFIT)
    assert vo["stability_fraction_profitable"] < 0.5


def test_regime_shift_is_detected():
    rec = _load(HONEST)
    rec["performance"]["oos_regime_stats"][2]["vol_per_bar"] = 0.05
    v = credal.review_record(rec)
    assert _check_by_name(v, "regime_transfer")["verdict"] == "fail"


def test_norm_ppf_is_accurate():
    for p, expect in ((0.975, 1.959964), (0.95, 1.644854), (0.5, 0.0),
                      (0.995, 2.575829)):
        got = credal._norm_ppf(p)
        assert abs(got - expect) < 1e-4, f"norm_ppf({p}) = {got}, expected {expect}"


def test_beta_machinery_matches_known_values():
    # I_x(a,b) for Beta(2,3) has the closed form 6x^2 - 8x^3 + 3x^4.
    for x in (0.1, 0.25, 0.5, 0.75, 0.9):
        expect = 6 * x ** 2 - 8 * x ** 3 + 3 * x ** 4
        got = credal._betainc(2.0, 3.0, x)
        assert abs(got - expect) < 1e-9, f"betainc(2,3,{x}) = {got}, expected {expect}"
    # Symmetry: I_x(a,b) = 1 - I_{1-x}(b,a)
    assert abs(credal._betainc(3.0, 5.0, 0.4)
               - (1.0 - credal._betainc(5.0, 3.0, 0.6))) < 1e-12
    # Inverse round-trips.
    p = credal._beta_ppf(0.9, 3.0, 7.0)
    assert abs(credal._betainc(3.0, 7.0, p) - 0.9) < 1e-9


def test_beta_credal_interval_is_the_union_over_the_prior_set():
    ci = credal.beta_credal_interval(100, 200)
    assert ci["available"]
    assert ci["lower"] <= ci["point"] <= ci["upper"]
    # The union must be at least as wide as every single prior's interval.
    for row in ci["priors"]:
        assert ci["lower"] <= row["posterior_lower"] + 1e-9
        assert ci["upper"] >= row["posterior_upper"] - 1e-9
    # A 60% win rate is clearly above 50% with this sample size.
    ci60 = credal.beta_credal_interval(120, 200)
    assert ci60["lower"] > 0.5
    assert ci60["point"] == 0.6
    # A 50/50 record is not: the credal set straddles 0.5.
    assert ci["point"] == 0.5
    assert ci["lower"] < 0.5 < ci["upper"]
    # A diffuse prior makes the credible set wider, a concentrated one narrower.
    diffuse = credal.beta_credal_interval(100, 200, priors=((0.1, 0.1),))
    sharp = credal.beta_credal_interval(100, 200, priors=((500.0, 500.0),))
    assert diffuse["upper"] - diffuse["lower"] > ci["upper"] - ci["lower"]
    assert sharp["upper"] - sharp["lower"] < ci["upper"] - ci["lower"]
    # Paper Eq. 4 analogue: vacuity = K / alpha_0, decreases with evidence.
    assert ci["vacuity_min"] > 0 and ci["vacuity_max"] >= ci["vacuity_min"]
    more = credal.beta_credal_interval(1000, 2000)
    assert more["vacuity_max"] < ci["vacuity_max"], "more observations must lower vacuity"


def test_feature_drift_is_advisory_and_flags_ood():
    """Absent block is advisory (no gap); injected PSI/KS drift warns."""
    rec = _load(HONEST)
    v0 = credal.review_record(rec)
    chk0 = _check_by_name(v0, "feature_drift")
    assert chk0["advisory"] is True
    assert chk0["verdict"] == "insufficient"
    assert v0["verdict"] in ("accept", "accept_with_caution")

    rec["data"]["feature_drift"] = [
        {"feature": "f0", "psi": 0.25, "ks_pvalue": 0.20, "window": "fold_0_oos_vs_train"},
        {"feature": "f1", "psi": 0.05, "ks_pvalue": 0.50, "window": "fold_0_oos_vs_train"},
    ]
    v1 = credal.review_record(rec)
    chk1 = _check_by_name(v1, "feature_drift")
    assert chk1["verdict"] == "warn"
    assert chk1["statistic"]["flagged_features"] == ["f0"]
    assert v1["verdict"] == "accept_with_caution", \
        "advisory OOD drift must downgrade accept, not silently pass"
    assert any("feature PSI/KS drift" in a for a in v1["required_next_actions"])


def test_win_rate_check_is_advisory_and_sign_sensitive():
    v = credal.review_file(HONEST)
    chk = _check_by_name(v, "credal_win_rate")
    assert chk["advisory"] is True
    assert chk["verdict"] == "pass"
    assert chk["statistic"]["win_rate_credal_lower"] > 0.5
    assert chk["statistic"]["win_rate_vacuity_min"] > 0
    assert chk["statistic"]["win_rate_vacuity_max"] >= chk["statistic"]["win_rate_vacuity_min"]
    # A record whose wins are a coin flip must not be "pass" on the sign check.
    rec = _load(HONEST)
    rec["performance"]["wins_oos"] = 17532      # exactly 50%
    v2 = credal.review_record(rec)
    chk2 = _check_by_name(v2, "credal_win_rate")
    assert chk2["verdict"] == "warn"
    assert v2["verdict"] == "accept_with_caution", \
        "an advisory warning must downgrade accept to accept_with_caution"


# --------------------------------------------------------------------------- #
# 5. The input contract / validator
# --------------------------------------------------------------------------- #

def test_validator_reports_missing_fields():
    rec = _load(HONEST)
    del rec["performance"]["sharpe_oos_annual"]
    errors = credal.validate_record(rec)
    assert errors
    assert any("sharpe_oos_annual" in e for e in errors)


def test_validator_rejects_wrong_schema_version():
    rec = _load(HONEST)
    rec["schema_version"] = "yuka.credal.round-record/0"
    errors = credal.validate_record(rec)
    assert any("schema_version" in e for e in errors)


def test_validator_rejects_oos_starting_before_is_ends():
    rec = _load(HONEST)
    rec["data"]["oos_period"]["start"] = rec["data"]["is_period"]["start"]
    errors = credal.validate_record(rec)
    assert any("oos_period.start" in e for e in errors)


def test_validator_rejects_bad_trial_count():
    rec = _load(HONEST)
    rec["hypothesis_search"]["n_trials"] = 0
    errors = credal.validate_record(rec)
    assert any("n_trials" in e for e in errors)


def test_validator_accepts_the_three_examples():
    for path in (HONEST, OVERFIT, INSUFFICIENT):
        assert credal.validate_record(_load(path)) == [], path


def test_record_validation_error_message_lists_every_problem():
    rec = _load(HONEST)
    del rec["round_id"]
    rec["source"] = "not-a-source"
    rec["strategy"]["bar_interval_minutes"] = -1
    try:
        credal.review_record(rec)
    except credal.RecordValidationError as exc:
        text = str(exc)
        assert "round_id" in text and "source" in text and "bar_interval_minutes" in text
    else:
        raise AssertionError("expected RecordValidationError")


# --------------------------------------------------------------------------- #
# 6. Output schema
# --------------------------------------------------------------------------- #

def test_verdict_has_every_required_field():
    for path in (HONEST, OVERFIT, INSUFFICIENT):
        v = credal.review_file(path)
        for field in REQUIRED_VERDICT_FIELDS:
            assert field in v, f"{field} missing from the verdict of {path}"
        assert v["verdict"] in VALID_VERDICTS
        assert isinstance(v["checks"], list) and len(v["checks"]) >= 10
        assert isinstance(v["blocking_reasons"], list)
        assert isinstance(v["required_next_actions"], list)
        prov = v["provenance"]
        for key in ("round_id", "source", "created_at", "record_sha256",
                    "code_version", "schema_version"):
            assert key in prov, f"provenance.{key} missing"


def test_every_check_states_its_null_hypothesis_and_limits():
    for path in (HONEST, OVERFIT, INSUFFICIENT):
        v = credal.review_file(path)
        for c in v["checks"]:
            assert c["name"] and c["title"]
            assert c["null_hypothesis"], f"{c['name']} has no null hypothesis"
            assert c["proves"], f"{c['name']} does not say what it proves"
            assert c["does_not_prove"], f"{c['name']} does not say what it cannot prove"
            assert c["verdict"] in ("pass", "warn", "fail", "insufficient")


def test_required_next_actions_are_actionable():
    v = credal.review_file(OVERFIT)
    assert v["required_next_actions"]
    v2 = credal.review_file(HONEST)
    # An accepted record still gets the "nice to have" hints, but none of them
    # may be an integrity demand.
    for a in v2["required_next_actions"]:
        assert "re-run the round" not in a


# --------------------------------------------------------------------------- #
# 7. The CLI
# --------------------------------------------------------------------------- #

def _run_cli(args, expect_rc=None):
    proc = subprocess.run(
        [sys.executable, os.path.join(ROOT, "tools", "review_round.py")] + args,
        capture_output=True, text=True, cwd=ROOT)
    if expect_rc is not None:
        assert proc.returncode == expect_rc, (
            f"rc={proc.returncode} (expected {expect_rc})\n{proc.stdout}\n{proc.stderr}")
    return proc


def test_cli_writes_a_valid_verdict_for_the_honest_record():
    out = "/tmp/credal_test_honest.json"
    proc = _run_cli(["--input", HONEST, "--out", out], expect_rc=0)
    with open(out, encoding="utf-8") as fh:
        v = json.load(fh)
    assert v["verdict"] == "accept"
    for field in REQUIRED_VERDICT_FIELDS:
        assert field in v


def test_cli_rejects_the_overfit_record_with_blocking_reasons():
    out = "/tmp/credal_test_overfit.json"
    report = "/tmp/credal_test_overfit.md"
    _run_cli(["--input", OVERFIT, "--out", out, "--report", report], expect_rc=0)
    with open(out, encoding="utf-8") as fh:
        v = json.load(fh)
    assert v["verdict"] == "reject"
    assert v["blocking_reasons"]
    with open(report, encoding="utf-8") as fh:
        md = fh.read()
    assert "REJECT" in md
    assert "S_worst" in md


def test_cli_batch_mode_produces_a_comparison_table():
    out = "/tmp/credal_test_batch.json"
    report = "/tmp/credal_test_batch.md"
    _run_cli(["--batch", EXAMPLES, "--out", out, "--report", report], expect_rc=0)
    with open(out, encoding="utf-8") as fh:
        payload = json.load(fh)
    assert payload["count"] == 3
    verdicts = {v["provenance"]["round_id"]: v["verdict"]
                for v in payload["verdicts"]}
    assert verdicts["r-2025-honest-0007"] == "accept"
    assert verdicts["r-2025-overfit-0042"] == "reject"
    assert verdicts["r-2025-insufficient-0011"] == "insufficient_evidence"
    with open(report, encoding="utf-8") as fh:
        md = fh.read()
    assert "## Comparison" in md


def test_cli_output_is_byte_identical_across_runs():
    a, b = "/tmp/credal_test_det_a.json", "/tmp/credal_test_det_b.json"
    _run_cli(["--input", OVERFIT, "--out", a], expect_rc=0)
    _run_cli(["--input", OVERFIT, "--out", b], expect_rc=0)
    with open(a, "rb") as fh:
        ba = fh.read()
    with open(b, "rb") as fh:
        bb = fh.read()
    assert ba == bb, "the CLI must emit byte-identical output for the same record"


def test_cli_reports_a_contract_violation():
    bad = "/tmp/credal_test_bad.json"
    with open(bad, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"schema_version": "wrong", "round_id": ""}))
    proc = _run_cli(["--input", bad, "--out", "/tmp/credal_test_bad_out.json"],
                    expect_rc=1)
    assert "schema_version" in proc.stderr
    with open("/tmp/credal_test_bad_out.json", encoding="utf-8") as fh:
        v = json.load(fh)
    assert v["verdict"] == "invalid_record"
    assert v["blocking_reasons"]


def test_cli_fail_on_reject_gate():
    proc = _run_cli(["--input", OVERFIT, "--out", "/tmp/credal_test_gate.json",
                     "--fail-on-reject"])
    assert proc.returncode == 3
    proc = _run_cli(["--input", HONEST, "--out", "/tmp/credal_test_gate2.json",
                     "--fail-on-reject"])
    assert proc.returncode == 0


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #

def main() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failures = []
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:            # noqa: BLE001 - test harness
            failures.append((name, exc))
            print(f"FAIL  {name}: {exc}")
        else:
            print(f"ok    {name}")
    print(f"\n{len(tests) - len(failures)}/{len(tests)} passed")
    if failures:
        print("\nFailures:")
        for name, exc in failures:
            print(f"  - {name}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
