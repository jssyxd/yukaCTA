"""Credal review layer for yukaCTA strategy-optimisation rounds.

This module implements the *anti-overfitting / anti-hallucination reviewer* that every
optimisation round (AlphaGPT factor mining, RD-Agent factor-model co-optimisation, our
own harness) must pass. It is deliberately offline: no network, no trained checkpoints,
no side effects on import.

Paper context (see docs/08_credal.md): arXiv 2510.12137 "Credal Transformer" proposes a
Credal Attention Mechanism (CAM) for LLMs — attention weights become a *credal set* (a
Dirichlet over categorical distributions) whose spread measures epistemic vacuity, and
the model abstains when evidence is insufficient. That method needs a trained
transformer and is NOT reproducible here. What this module transfers is the paradigm:

  * never report a point estimate alone — report the *set* of values consistent with
    the evidence (here: an interval built from sampling error + selection bias), and
    drive the verdict off its worst case;
  * carry an explicit vacuity ("lack of evidence") signal and abstain
    ("insufficient_evidence") instead of guessing;
  * treat confident claims on weak evidence as the failure mode to catch.

Concretely the reviewer validates a round record (spec/credal_review_contract.md),
runs ten computable checks, and emits a verdict record whose key fields are:

  verdict, credal_sharpe_lower (named S_worst), credal_sharpe_upper, point_sharpe,
  effective_hypotheses, adjusted_p_value, checks, blocking_reasons,
  required_next_actions, provenance.

All computation is deterministic (stdlib only) so reviewing the same record twice
produces byte-identical output.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

CREDAL_VERSION = "0.2.1"
SCHEMA_VERSION = "yuka.credal.round-record/1"

# Lower bound name (requirement: "Give the lower bound a name in the output").
CREDAL_LOWER_NAME = "S_worst"
CREDAL_LOWER_DESCRIPTION = (
    "worst-case annualised Sharpe consistent with the evidence "
    "(point estimate minus expected selection bias minus one-sided 95% sampling error)"
)

EULER_GAMMA = 0.5772156649015329
MIN_OOS_BARS_DEFAULT = 2190  # ~3 months of 24/7 hourly bars

DSR_ACCEPT = 0.95        # deflated Sharpe probability required for "accept"
DSR_CAUTION = 0.90       # below this the deflation is a hard blocker
ADJ_P_ACCEPT = 0.05
ADJ_P_REJECT = 0.10      # claim consistent with pure selection bias
SELECTION_REJECT_MIN_TRIALS = 10

STABILITY_PASS = 0.67
STABILITY_WARN = 0.50
COST_BREAK_EVEN_WARN = 2.0
COST_COLLAPSE_WARN = 0.50   # gross->net Sharpe drop fraction
COST_COLLAPSE_FAIL = 0.80
HYPERPARAM_RATIO_PASS = 100.0   # OOS bars per tuned parameter
HYPERPARAM_RATIO_WARN = 20.0

# Ambiguity set of Beta priors for the win-rate credal set. A Beta prior is the
# Dirichlet over the two-category categorical {win, loss} — the paper's parameter-
# isation restricted to two outcomes. The credal set is the union of the credible
# intervals obtained under each prior in this set; the reported lower bound is the
# smallest lower endpoint over the set, the upper bound the largest upper endpoint.
CREDAL_BETA_PRIORS = ((0.5, 0.5), (1.0, 1.0), (2.0, 2.0))
CREDAL_BETA_LEVEL = 0.95
WIN_RATE_SIGN_LOWER = 0.50   # a credal lower bound above 0.5 => the sign is robust
TURNOVER_IMPLAUSIBLE = 1.0      # full portfolio replaced every bar
REGIME_VOL_RATIO_WARN_HI = 1.67
REGIME_VOL_RATIO_WARN_LO = 0.60
REGIME_VOL_RATIO_FAIL_HI = 2.5
REGIME_VOL_RATIO_FAIL_LO = 0.4
REGIME_SHIFT_Z_WARN = 2.5
REGIME_SHIFT_Z_FAIL = 3.5
FEATURE_DRIFT_PSI_WARN = 0.20
FEATURE_DRIFT_KS_P_WARN = 0.01

REQUIRED_SOURCE = ("rd-agent", "alphagpt", "harness", "other")
REQUIRED_EXECUTION = ("next_open", "close", "vwap")

# Checks whose failure is an integrity violation (rejects regardless of other lanes).
INTEGRITY_CHECKS = ("purged_embargo_integrity", "look_ahead_red_flags")


class RecordValidationError(ValueError):
    """Raised when a round record does not satisfy the input contract."""

    def __init__(self, errors: List[str]):
        self.errors = list(errors)
        super().__init__(
            "round record failed validation:\n  - " + "\n  - ".join(self.errors)
        )


# --------------------------------------------------------------------------- #
# Small deterministic math helpers (stdlib only)
# --------------------------------------------------------------------------- #

def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Inverse standard-normal CDF (Acklam's rational approximation + 1 Halley step)."""
    if p <= 0.0:
        return float("-inf")
    if p >= 1.0:
        return float("inf")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    p_low, p_high = 0.02425, 1 - 0.02425
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    # One Halley refinement.
    e = _norm_cdf(x) - p
    u = e * math.sqrt(2 * math.pi) * math.exp(x * x / 2)
    x = x - u / (1 + x * u / 2)
    return x


def _round(x: Optional[float], nd: int = 6) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return round(float(x), nd)


def _get(rec: Dict[str, Any], *path: str, default: Any = None) -> Any:
    cur: Any = rec
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur if cur is not None else default


def _parse_ts(value: str) -> datetime:
    v = value.strip()
    if v.endswith("Z"):
        v = v[:-1] + "+00:00"
    return datetime.fromisoformat(v)


def bars_per_year(bar_interval_minutes: float) -> float:
    """Crypto trades 24/7: bars/year = minutes per year / bar minutes."""
    return (365.25 * 24.0 * 60.0) / float(bar_interval_minutes)


def _sample_std(values: List[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    m = sum(values) / n
    return math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))


# --------------------------------------------------------------------------- #
# Beta / Dirichlet machinery (stdlib only)
#
# The Credal Transformer paper parameterises its credal set with a Dirichlet over
# categorical attention distributions (arXiv:2510.12137, eq. 2). The two-category
# special case (win / loss) is a Beta distribution, which is what we use here to
# build an *imprecise* credal set over the win rate: instead of one prior, we
# carry a set of priors and take the union of the resulting credible intervals.
# --------------------------------------------------------------------------- #

def _betacf(a: float, b: float, x: float, itmax: int = 300,
            eps: float = 3e-14, fpmin: float = 1e-300) -> float:
    """Continued-fraction expansion for the incomplete beta function."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b))
    if x < (a + 1.0) / (a + b + 2.0):
        front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
        return front * _betacf(a, b, x) / a
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _beta_ppf(p: float, a: float, b: float) -> float:
    """Inverse regularised incomplete beta (bisection: monotone, deterministic)."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _betainc(a, b, mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)


def beta_credal_interval(wins: int, n: int,
                          priors: Tuple[Tuple[float, float], ...] = CREDAL_BETA_PRIORS,
                          level: float = CREDAL_BETA_LEVEL) -> Dict[str, Any]:
    """Credal (imprecise) credible interval for a win rate.
    The credal set is the union over the prior set of the equal-tailed credible
    intervals of the Beta posterior. Returns the point estimate, the union's
    lower/upper endpoints, and the per-prior detail.
    """
    if n <= 0:
        return {"available": False, "reason": "no observations"}
    wins = max(0, min(int(wins), int(n)))
    alpha = (1.0 - level) / 2.0
    rows: List[Dict[str, Any]] = []
    lo: Optional[float] = None
    hi: Optional[float] = None
    vac_lo: Optional[float] = None
    vac_hi: Optional[float] = None
    for a0, b0 in priors:
        a = a0 + wins
        b = b0 + (n - wins)
        l = _beta_ppf(alpha, a, b)
        h = _beta_ppf(1.0 - alpha, a, b)
        # Paper Eq. 4 analogue for binary {win, loss}: vacuity = K / alpha_0
        # with K=2 categories and alpha_0 = posterior concentration a+b.
        vacuity = 2.0 / (a + b)
        rows.append({"prior_alpha": a0, "prior_beta": b0,
                     "posterior_lower": _round(l), "posterior_upper": _round(h),
                     "vacuity": _round(vacuity, 6)})
        lo = l if lo is None else min(lo, l)
        hi = h if hi is None else max(hi, h)
        vac_lo = vacuity if vac_lo is None else min(vac_lo, vacuity)
        vac_hi = vacuity if vac_hi is None else max(vac_hi, vacuity)
    return {
        "available": True,
        "point": wins / float(n),
        "lower": lo,
        "upper": hi,
        "level": level,
        "priors": rows,
        "vacuity_min": vac_lo,
        "vacuity_max": vac_hi,
    }


# --------------------------------------------------------------------------- #
# Input contract validation
# --------------------------------------------------------------------------- #

def validate_record(record: Any) -> List[str]:
    """Return a list of human-readable contract violations ([] = valid)."""
    errors: List[str] = []
    if not isinstance(record, dict):
        return ["record: must be a JSON object"]

    def need(path: Tuple[str, ...], types: Tuple[type, ...], what: str,
             predicate=None, pred_text: str = "") -> Any:
        val = _get(record, *path)
        dotted = ".".join(path)
        if val is None:
            errors.append(f"{dotted}: missing required field ({what})")
            return None
        if not isinstance(val, types) or isinstance(val, bool) and bool not in types:
            errors.append(f"{dotted}: must be {what}, got {type(val).__name__}")
            return None
        if predicate is not None and not predicate(val):
            errors.append(f"{dotted}: {pred_text}")
            return None
        return val

    if record.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"schema_version: must be exactly '{SCHEMA_VERSION}', "
            f"got {record.get('schema_version')!r}"
        )
    need(("round_id",), (str,), "a non-empty string",
         lambda v: bool(v.strip()), "must be non-empty")
    src = need(("source",), (str,), f"one of {REQUIRED_SOURCE}")
    if src is not None and src not in REQUIRED_SOURCE:
        errors.append(f"source: must be one of {REQUIRED_SOURCE}, got {src!r}")
    created = need(("created_at",), (str,), "an ISO-8601 timestamp string")
    if created is not None:
        try:
            _parse_ts(created)
        except ValueError:
            errors.append(f"created_at: not parseable as ISO-8601: {created!r}")

    # strategy block
    need(("strategy", "name"), (str,), "a non-empty string",
         lambda v: bool(v.strip()), "must be non-empty")
    need(("strategy", "bar_interval_minutes"), (int, float), "a positive number",
         lambda v: v > 0, "must be > 0")
    need(("strategy", "signal_lag_bars"), (int,), "an integer >= 0",
         lambda v: v >= 0, "must be >= 0")
    exe = need(("strategy", "execution_price"), (str,), f"one of {REQUIRED_EXECUTION}")
    if exe is not None and exe not in REQUIRED_EXECUTION:
        errors.append(
            f"strategy.execution_price: must be one of {REQUIRED_EXECUTION}, got {exe!r}"
        )

    # data block
    for p in (("is_period", "start"), ("is_period", "end"),
              ("oos_period", "start"), ("oos_period", "end")):
        val = need(("data",) + p, (str,), "an ISO-8601 timestamp string")
        if val is not None:
            try:
                _parse_ts(val)
            except ValueError:
                errors.append(f"data.{'.'.join(p)}: not parseable as ISO-8601: {val!r}")
    need(("data", "n_bars_is"), (int,), "a positive integer",
         lambda v: v > 0, "must be > 0")
    need(("data", "n_bars_oos"), (int,), "a positive integer",
         lambda v: v > 0, "must be > 0")
    need(("data", "purge_horizon_bars"), (int,), "an integer >= 0",
         lambda v: v >= 0, "must be >= 0")
    need(("data", "embargo_horizon_bars"), (int,), "an integer >= 0",
         lambda v: v >= 0, "must be >= 0")

    # performance block
    need(("performance", "sharpe_is_annual"), (int, float), "a number")
    need(("performance", "sharpe_oos_annual"), (int, float), "a number")

    # hypothesis_search block (honesty about trials is non-negotiable)
    need(("hypothesis_search", "n_trials"), (int,), "an integer >= 1",
         lambda v: v >= 1, "must be >= 1")

    # Cross-field: IS must end before OOS starts when timestamps parse.
    try:
        is_end = _parse_ts(_get(record, "data", "is_period", "end", default=""))
        oos_start = _parse_ts(_get(record, "data", "oos_period", "start", default=""))
        if oos_start <= is_end:
            errors.append(
                "data.oos_period.start: must be strictly after data.is_period.end "
                "(use the purge/embargo horizons for the required gap)"
            )
    except (TypeError, ValueError):
        pass  # timestamp errors already reported
    return errors


def load_record(path: str) -> Dict[str, Any]:
    """Load + validate a round record from a JSON file."""
    with open(path, "r", encoding="utf-8") as fh:
        record = json.load(fh)
    errors = validate_record(record)
    if errors:
        raise RecordValidationError(errors)
    return record


# --------------------------------------------------------------------------- #
# Statistic core (shared by checks and verdict)
# --------------------------------------------------------------------------- #

def _sharpe_stats(record: Dict[str, Any]) -> Dict[str, Any]:
    """Per-bar / annualised Sharpe machinery for the OOS window."""
    perf = _get(record, "performance", default={})
    data = _get(record, "data", default={})
    strat = _get(record, "strategy", default={})
    bim = float(strat.get("bar_interval_minutes", 60))
    bpy = bars_per_year(bim)
    sqrt_bpy = math.sqrt(bpy)

    t_oos = int(data.get("n_bars_oos", 0))
    sr_ann = float(perf.get("sharpe_oos_annual", 0.0))
    sr_pp = sr_ann / sqrt_bpy

    # Moments: declared, else recomputed from raw returns, else vacuous defaults.
    returns = perf.get("oos_returns")
    moments_from_returns = False
    skew = perf.get("oos_skew")
    kurt = perf.get("oos_kurtosis_excess")
    if returns and isinstance(returns, list) and len(returns) >= 3:
        n = len(returns)
        m = sum(returns) / n
        var = sum((r - m) ** 2 for r in returns) / (n - 1)
        sd = math.sqrt(var) if var > 0 else 0.0
        if sd > 0:
            skew_r = (n / ((n - 1) * (n - 2))) * sum(((r - m) / sd) ** 3 for r in returns)
            kurt_r = sum(((r - m) / sd) ** 4 for r in returns) / n - 3.0
            if skew is None:
                skew = skew_r
                moments_from_returns = True
            if kurt is None:
                kurt = kurt_r
                moments_from_returns = True
    if skew is None:
        skew = 0.0
    if kurt is None:
        kurt = 0.0

    # Bailey & Lopez de Prado / Mertens standard error of the Sharpe ratio.
    denom = max(1e-12, 1.0 - float(skew) * sr_pp + (float(kurt) / 4.0) * sr_pp * sr_pp)
    if t_oos > 1:
        se_pp = math.sqrt(denom / t_oos)
    else:
        se_pp = float("inf")
    se_ann = se_pp * sqrt_bpy

    return {
        "bar_interval_minutes": bim,
        "bars_per_year": bpy,
        "sqrt_bars_per_year": sqrt_bpy,
        "oos_bars": t_oos,
        "sharpe_annual": sr_ann,
        "sharpe_per_bar": sr_pp,
        "se_per_bar": se_pp,
        "se_annual": se_ann,
        "skew": float(skew),
        "kurtosis_excess": float(kurt),
        "moments_from_returns": moments_from_returns,
    }


def _effective_hypotheses(record: Dict[str, Any]) -> Tuple[int, str]:
    """Effective number of hypotheses the selection searched over.

    N_eff = max(declared trials, implied search-space lower bound), where the implied
    bound is n_factor_expressions_tried * (1 + n_thresholds_tuned) * n_rounds_on_same_data.
    The declared count must already include threshold tuning and re-runs on the same
    data; when it does not, the implied bound is used so the deflation cannot be
    gamed by under-reporting. (Correlated trials make this a crude lower bound on the
    number of *effective independent* hypotheses; see docs/08_credal.md.)
    """
    hs = _get(record, "hypothesis_search", default={})
    n_trials = int(hs.get("n_trials", 1))
    n_expr = int(hs.get("n_factor_expressions_tried", 0) or 0)
    n_thr = int(hs.get("n_thresholds_tuned", 0) or 0)
    n_rounds = int(hs.get("n_rounds_on_same_data", 0) or 0)
    implied = n_expr * (1 + n_thr) * max(1, n_rounds) if n_expr > 0 else 0
    n_eff = max(1, n_trials, implied)
    basis = f"declared n_trials={n_trials}"
    if implied > n_trials:
        basis = (f"implied search-space lower bound "
                 f"{n_expr} expressions x (1+{n_thr} thresholds) x {max(1, n_rounds)} "
                 f"rounds = {implied} exceeds declared n_trials={n_trials}")
    return n_eff, basis


def _selection_bias_sharpe(stats: Dict[str, Any], n_eff: int,
                           record: Dict[str, Any]) -> Tuple[float, float]:
    """Expected maximum Sharpe of pure noise across N trials (annualised).

    Bailey & Lopez de Prado (2014): E[max SR] ~= sigma_SR * [(1-gamma) Z^-1(1-1/N)
    + gamma Z^-1(1-1/(N e))] with sigma_SR the standard deviation of the per-trial
    Sharpe ratios. sigma_SR comes from the declared trial distribution, else from the
    declared trial std, else it falls back to the estimator standard error (vacuous).
    """
    hs = _get(record, "hypothesis_search", default={}) or {}
    bpy = stats["bars_per_year"]
    sqrt_bpy = math.sqrt(bpy)
    trial_std_annual = hs.get("trial_sharpe_std_annual")
    trial_sharpes = hs.get("trial_sharpes")
    if isinstance(trial_sharpes, list) and len(trial_sharpes) >= 2:
        sigma_annual = _sample_std([float(x) for x in trial_sharpes])
    elif trial_std_annual is not None:
        sigma_annual = float(trial_std_annual)
    else:
        # Vacuous fallback: cross-trial dispersion unknown -> assume it equals the
        # estimator error. Documented substitution, deliberately conservative.
        sigma_annual = stats["se_annual"] if math.isfinite(stats["se_annual"]) else 0.0
    sigma_pp = sigma_annual / sqrt_bpy
    n = max(2, int(n_eff))
    try:
        z1 = _norm_ppf(1.0 - 1.0 / n)
        z2 = _norm_ppf(1.0 - 1.0 / (n * math.e))
    except (ValueError, OverflowError):
        z1 = z2 = 0.0
    expected_max_pp = sigma_pp * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    return expected_max_pp, expected_max_pp * sqrt_bpy  # (per bar, annualised)


def _deflated_sharpe(stats: Dict[str, Any], n_eff: int,
                     record: Dict[str, Any]) -> Dict[str, Any]:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014) + Bonferroni floor."""
    sr_pp = stats["sharpe_per_bar"]
    se_pp = stats["se_per_bar"]
    if not math.isfinite(se_pp) or se_pp <= 0:
        return {
            "deflated_sharpe_probability": None,
            "p_raw": None,
            "p_bonferroni": None,
            "adjusted_p_value": None,
            "expected_max_noise_sharpe_annual": None,
            "computable": False,
        }
    sr0_pp, sr0_ann = _selection_bias_sharpe(stats, n_eff, record)
    z = (sr_pp - sr0_pp) / se_pp
    dsr = _norm_cdf(z)
    p_raw = 1.0 - _norm_cdf(sr_pp * math.sqrt(stats["oos_bars"])) if stats["oos_bars"] > 0 else None
    p_bonf = min(1.0, n_eff * p_raw) if p_raw is not None else None
    adj = None
    if p_bonf is not None:
        adj = min(1.0, max(1.0 - dsr, p_bonf))
    else:
        adj = 1.0 - dsr
    return {
        "deflated_sharpe_probability": _round(dsr),
        "p_raw_one_sided": _round(p_raw),
        "p_bonferroni": _round(p_bonf),
        "adjusted_p_value": _round(adj),
        "expected_max_noise_sharpe_annual": _round(sr0_ann),
        "z_against_selection_bias": _round(z),
        "computable": True,
    }


# --------------------------------------------------------------------------- #
# Individual checks
# --------------------------------------------------------------------------- #

def _check(name: str, title: str, statistic: Dict[str, Any], null: str,
           verdict: str, proves: str, does_not_prove: str,
           advisory: bool = False) -> Dict[str, Any]:
    """Build one check record.
    `advisory` marks a check that never blocks and never creates an evidence
    gap: it enriches the credal picture without being able to reject a record
    on its own (used for statistics that are optional in the input contract).
    """
    return {
        "name": name,
        "title": title,
        "statistic": {k: (_round(v) if isinstance(v, float) else v)
                      for k, v in statistic.items()},
        "null_hypothesis": null,
        "verdict": verdict,
        "advisory": advisory,
        "proves": proves,
        "does_not_prove": does_not_prove,
    }


def check_deflated_sharpe(record: Dict[str, Any], stats: Dict[str, Any],
                          n_eff: int, dsr: Dict[str, Any]) -> Dict[str, Any]:
    if not dsr.get("computable"):
        return _check(
            "deflated_sharpe", "Multiple-testing deflation of the reported Sharpe",
            {"effective_hypotheses": n_eff},
            "H0: the reported edge is what pure noise, selected as the best of "
            "N_eff trials, would produce",
            "insufficient",
            "nothing — the sampling error of the Sharpe could not be estimated",
            "it cannot certify the edge; absence of a computable statistic is not "
            "evidence of honesty")
    p = dsr["adjusted_p_value"]
    dsrp = dsr["deflated_sharpe_probability"]
    if dsrp is not None and dsrp >= DSR_ACCEPT and p is not None and p <= ADJ_P_ACCEPT:
        verdict = "pass"
    elif dsrp is not None and dsrp >= DSR_CAUTION:
        verdict = "warn"
    else:
        verdict = "fail"
    return _check(
        "deflated_sharpe", "Multiple-testing deflation of the reported Sharpe",
        {"effective_hypotheses": n_eff,
         "effective_hypotheses_basis": _effective_hypotheses(record)[1],
         "deflated_sharpe_probability": dsrp,
         "adjusted_p_value": p,
         "expected_max_noise_sharpe_annual":
             dsr.get("expected_max_noise_sharpe_annual")},
        "H0: the reported edge is what pure noise, selected as the best of N_eff "
        "trials, would produce (best-of-N noise)",
        verdict,
        "if it passes: the reported Sharpe exceeds the expected maximum of N_eff "
        "noise trials by enough that selection bias alone is unlikely to explain it",
        "it does not prove the edge is causal, will persist, or is free of data "
        "snooping beyond the counted trials; N_eff is only as honest as the declared "
        "trial counts")


def check_credal_bounds(record: Dict[str, Any], stats: Dict[str, Any],
                        n_eff: int, dsr: Dict[str, Any]) -> Dict[str, Any]:
    """Credal interval on the true Sharpe; verdict driven by the LOWER endpoint.

    The credal set is the union of intervals obtained by varying the ambiguity
    choices (confidence level 90%/95%, with/without selection-bias subtraction).
    S_worst is the smallest endpoint in that set.
    """
    sr_ann = stats["sharpe_annual"]
    se_ann = stats["se_annual"]
    if not math.isfinite(se_ann) or se_ann <= 0:
        return _check(
            "credal_sharpe_bounds", "Credal bounds on the true Sharpe",
            {"point_sharpe": sr_ann},
            "H0: the true annualised Sharpe is <= 0 for every distribution "
            "consistent with the evidence",
            "insufficient",
            "nothing — the evidence does not bound the sampling error",
            "it cannot certify any positive edge")
    sr0_ann = dsr.get("expected_max_noise_sharpe_annual")
    sr0_ann = float(sr0_ann) if sr0_ann is not None else 0.0
    z95 = _norm_ppf(0.95)     # one-sided 95%
    z90 = _norm_ppf(0.90)     # one-sided 90%
    # Lower endpoints over the ambiguity set:
    low_candidates = [
        sr_ann - sr0_ann - z95 * se_ann,   # bias-subtracted, 95%
        sr_ann - sr0_ann - z90 * se_ann,   # bias-subtracted, 90%
        sr_ann - z95 * se_ann,             # no bias subtraction, 95%
    ]
    upper_candidates = [
        sr_ann + z95 * se_ann,
        sr_ann + sr0_ann,
    ]
    lower = min(low_candidates)
    upper = max(upper_candidates)
    if lower > 0:
        verdict = "pass"
    elif sr_ann > 0 and lower > -abs(sr_ann):
        verdict = "warn"
    else:
        verdict = "fail"
    return _check(
        "credal_sharpe_bounds", "Credal bounds on the true Sharpe",
        {"point_sharpe": sr_ann,
         "credal_sharpe_lower": lower,
         "credal_sharpe_upper": upper,
         "credal_sharpe_lower_name": CREDAL_LOWER_NAME,
         "se_annual": se_ann,
         "selection_bias_sharpe_annual": sr0_ann,
         "oos_bars": stats["oos_bars"]},
        "H0: 0 lies in the credal set of true Sharpes consistent with the "
        "evidence (equivalently S_worst <= 0)",
        verdict,
        "if it passes: every distribution of true Sharpe consistent with the "
        "observed moments, sample size and selection bias still implies a positive "
        "worst case (S_worst > 0)",
        "it does not bound model risk, execution drift, or any bias absent from the "
        "record (e.g. unreported trials widen the set further)")


def check_credal_win_rate(record: Dict[str, Any], stats: Dict[str, Any]) -> Dict[str, Any]:
    """Credal set over the win rate under an imprecise Beta/Dirichlet prior.

    This is the closest offline analogue of the paper's construction: the Credal
    Transformer turns attention scores into a Dirichlet over categorical
    distributions; the two-category case {win, loss} is a Beta prior. Here the
    prior itself is imprecise (a set of Beta priors), and the credal set is the
    union of the credible intervals. It is *advisory*: it can sharpen the
    picture but never rejects a record on its own.
    """
    perf = _get(record, "performance", default={}) or {}
    wins = perf.get("wins_oos")
    n = stats["oos_bars"]
    if wins is None:
        returns = perf.get("oos_returns")
        if isinstance(returns, list) and returns:
            wins = sum(1 for r in returns if isinstance(r, (int, float)) and r > 0)
            n = len(returns)
        else:
            wins = None
    if wins is None:
        return _check(
            "credal_win_rate", "Credal (imprecise-prior) bounds on the win rate",
            {"win_rate_available": False},
            "H0: the win rate is <= 0.5 for every Beta prior in the ambiguity set",
            "insufficient",
            "nothing — no win count in the record",
            "it cannot certify that the sign of the edge is robust to prior "
            "imprecision",
            advisory=True)
    interval = beta_credal_interval(int(wins), int(n))
    lower = interval.get("lower")
    upper = interval.get("upper")
    point = interval.get("point")
    sign_robust = lower is not None and lower > WIN_RATE_SIGN_LOWER
    verdict = "pass" if sign_robust else "warn"
    return _check(
        "credal_win_rate", "Credal (imprecise-prior) bounds on the win rate",
        {"win_rate_available": True,
         "wins": int(wins), "observations": int(n),
         "win_rate_point": _round(point),
         "win_rate_credal_lower": _round(lower),
         "win_rate_credal_upper": _round(upper),
         "credal_level": interval.get("level"),
         "prior_set": interval.get("priors"),
         "win_rate_vacuity_min": _round(interval.get("vacuity_min"), 6),
         "win_rate_vacuity_max": _round(interval.get("vacuity_max"), 6),
         "sign_robust_at_50pct": sign_robust},
        "H0: the win rate is <= 0.5 for every Beta prior in the ambiguity set "
        "(the edge's sign is an artefact of a few large wins)",
        verdict,
        "if it passes: even under the most diffuse prior in the set the win "
        "rate is above 50%, so the sign of the edge survives prior imprecision",
        "it says nothing about the *size* of the edge (that is S_worst) and "
        "nothing about why the wins occur; a high win rate can coexist with a "
        "Sharpe that collapses to zero after costs",
        advisory=True)


def check_sample_size(record: Dict[str, Any], stats: Dict[str, Any]) -> Dict[str, Any]:
    sr_ann = stats["sharpe_annual"]
    se_ann = stats["se_annual"]
    t_oos = stats["oos_bars"]
    if not math.isfinite(se_ann) or se_ann <= 0:
        return _check("sample_size_adequacy", "OOS sample size vs claimed Sharpe",
                      {"oos_bars": t_oos}, "H0: the OOS window cannot distinguish "
                      "the claimed Sharpe from 0", "insufficient",
                      "nothing", "it cannot certify the claim")
    z_alpha = _norm_ppf(1.0 - 0.05 / 2.0)     # two-sided 5%
    z_power = _norm_ppf(0.80)                 # 80% power
    mds = (z_alpha + z_power) * se_ann        # minimum detectable Sharpe
    t_stat = sr_ann / se_ann
    # Bars needed for the claimed Sharpe to reach 80% power at 5% significance.
    if sr_ann > 0:
        se_needed = sr_ann / (z_alpha + z_power)
        n_needed = int(math.ceil(stats["bars_per_year"] / (se_needed ** 2))) \
            if se_needed > 0 else None
    else:
        n_needed = None
    if sr_ann >= mds:
        verdict = "pass"
    elif t_stat >= z_alpha:
        verdict = "warn"
    else:
        verdict = "fail"
    return _check(
        "sample_size_adequacy", "OOS sample size vs claimed Sharpe",
        {"oos_bars": t_oos,
         "minimum_detectable_sharpe": mds,
         "t_statistic_sharpe_vs_zero": t_stat,
         "oos_bars_needed_for_80pct_power": n_needed},
        "H0: with this OOS length the claimed Sharpe is statistically "
        "indistinguishable from 0 at 5% significance / 80% power",
        verdict,
        "if it passes: the OOS window is long enough for the claimed Sharpe to be "
        "distinguishable from zero at the stated confidence and power",
        "it says nothing about whether the Sharpe is genuine (that is the "
        "deflation/credal checks) — only that the sample could reveal it")


def check_purge_embargo(record: Dict[str, Any], stats: Dict[str, Any]) -> Dict[str, Any]:
    data = _get(record, "data", default={}) or {}
    try:
        is_start = _parse_ts(data["is_period"]["start"])
        is_end = _parse_ts(data["is_period"]["end"])
        oos_start = _parse_ts(data["oos_period"]["start"])
        oos_end = _parse_ts(data["oos_period"]["end"])
    except (KeyError, TypeError, ValueError) as exc:
        return _check("purged_embargo_integrity", "Purge/embargo integrity of the "
                      "IS/OOS split", {"error": str(exc)},
                      "H0: the IS and OOS windows overlap within the declared "
                      "purge + embargo horizon", "insufficient",
                      "nothing", "timestamps unreadable")
    bim = stats["bar_interval_minutes"]
    bar_seconds = bim * 60.0
    purge = int(data.get("purge_horizon_bars", 0) or 0)
    embargo = int(data.get("embargo_horizon_bars", 0) or 0)
    required_bars = purge + embargo
    gap_seconds = (oos_start - is_end).total_seconds()
    gap_bars = gap_seconds / bar_seconds
    overlap = gap_seconds <= 0
    # Cross-check declared OOS bar count against the timestamps.
    derived_oos_bars = (oos_end - oos_start).total_seconds() / bar_seconds
    declared_oos_bars = int(data.get("n_bars_oos", 0) or 0)
    drift = (abs(derived_oos_bars - declared_oos_bars) / declared_oos_bars
             if declared_oos_bars > 0 else None)
    stat = {
        "is_start": is_start.isoformat(), "is_end": is_end.isoformat(),
        "oos_start": oos_start.isoformat(), "oos_end": oos_end.isoformat(),
        "purge_horizon_bars": purge, "embargo_horizon_bars": embargo,
        "required_gap_bars": required_bars, "observed_gap_bars": _round(gap_bars, 3),
        "purge_applied_declared": data.get("purge_applied"),
        "derived_oos_bars": _round(derived_oos_bars, 3),
        "declared_oos_bars": declared_oos_bars,
        "bar_count_drift_fraction": _round(drift, 6) if drift is not None else None,
    }
    if overlap:
        verdict = "fail"
    elif gap_bars + 1e-9 < required_bars:
        verdict = "fail"
    elif drift is not None and drift > 0.20:
        verdict = "warn"
    else:
        verdict = "pass"
    return _check(
        "purged_embargo_integrity", "Purge/embargo integrity of the IS/OOS split",
        stat,
        "H0: the IS and OOS windows overlap within the declared purge + embargo "
        "horizon (labels near the boundary leak into the test window)",
        verdict,
        "if it passes: the actual timestamps leave at least purge+embargo bars "
        "between the end of IS and the start of OOS — no boundary label leakage at "
        "the declared horizons",
        "it does not prove the horizon itself is long enough for the label length "
        "(that is the caller's modelling choice), nor that features, not just "
        "labels, avoid the boundary")


def check_cost_sensitivity(record: Dict[str, Any], stats: Dict[str, Any]) -> Dict[str, Any]:
    perf = _get(record, "performance", default={}) or {}
    series = perf.get("cost_sensitivity")
    net = perf.get("net_sharpe_annual")
    gross = perf.get("gross_sharpe_annual")
    if not isinstance(series, list) or not series:
        return _check("cost_sensitivity", "Gross/net collapse and cost robustness",
                      {"cost_sensitivity_present": False},
                      "H0: the edge does not survive the declared transaction costs",
                      "insufficient",
                      "nothing", "without a cost-sensitivity series the reviewer "
                      "cannot verify that the edge survives realistic costs")
    points = sorted(
        ((float(p["cost_multiple"]), float(p.get("net_sharpe",
            p.get("net_return_annual", float("nan"))))) for p in series),
        key=lambda x: x[0])
    multiples = [p[0] for p in points]
    values = [p[1] for p in points]
    break_even = None
    for i in range(len(points) - 1):
        m1, v1 = points[i]
        m2, v2 = points[i + 1]
        if v1 >= 0 > v2 and v1 != v2:
            break_even = m1 + (m2 - m1) * (v1 / (v1 - v2))
            break
    if break_even is None and values and all(v > 0 for v in values):
        break_even = float("inf")  # survives every tested multiple
    base_net = None
    for m, v in points:
        if abs(m - 1.0) < 1e-9:
            base_net = v
    if base_net is None and net is not None:
        base_net = float(net)
    collapse = None
    if gross not in (None, 0) and net is not None:
        collapse = (float(gross) - float(net)) / abs(float(gross))
    stat = {
        "cost_multiples_tested": multiples,
        "break_even_cost_multiple": (None if break_even is None or
                                     (isinstance(break_even, float) and
                                      math.isinf(break_even)) else _round(break_even)),
        "break_even_display": (f"> {max(multiples)}x (edge survives every tested "
                               "multiple)" if break_even is not None and
                               math.isinf(break_even) else
                               (_round(break_even) if break_even is not None else
                                "does not break even within tested multiples")),
        "net_sharpe_at_base_cost": _round(base_net),
        "gross_to_net_sharpe_drop_fraction": _round(collapse),
    }
    if base_net is not None and base_net <= 0:
        verdict = "fail"
    elif break_even is not None and not math.isinf(break_even) and break_even < 1.0:
        verdict = "fail"
    elif collapse is not None and collapse > COST_COLLAPSE_FAIL:
        verdict = "fail"
    elif (break_even is not None and
          (math.isinf(break_even) or break_even >= COST_BREAK_EVEN_WARN)) and \
            (collapse is None or collapse <= COST_COLLAPSE_WARN):
        verdict = "pass"
    else:
        verdict = "warn"
    return _check(
        "cost_sensitivity", "Gross/net collapse and cost robustness",
        stat,
        "H0: the net edge is zero or negative at a modest multiple of the declared "
        "base costs (the gross-to-net gap is the whole story)",
        verdict,
        "if it passes: the reported net Sharpe survives at least 2x the declared "
        "base costs and the gross->net drop is under 50%",
        "it cannot prove the declared costs are realistic (fee schedule, slippage "
        "and impact modelling belong to the producer of the record)")


def check_stability(record: Dict[str, Any], stats: Dict[str, Any]) -> Dict[str, Any]:
    perf = _get(record, "performance", default={}) or {}
    subs = perf.get("subwindows")
    windows: List[Tuple[str, float]] = []
    mode = None
    if isinstance(subs, list) and subs:
        mode = "declared_subwindows"
        for s in subs:
            val = s.get("net_return", s.get("sharpe"))
            if val is not None:
                windows.append((str(s.get("label", "")), float(val)))
    else:
        returns = perf.get("oos_returns")
        if isinstance(returns, list) and len(returns) >= 16:
            mode = "sliced_oos_returns"
            k = 8
            n = len(returns)
            for i in range(k):
                chunk = returns[i * n // k:(i + 1) * n // k]
                windows.append((f"slice{i + 1}", float(sum(chunk))))
    if not windows:
        return _check("stability", "Profitability across sub-windows",
                      {"mode": None}, "H0: the strategy's profit is concentrated in "
                      "a minority of sub-windows (regime luck)", "insufficient",
                      "nothing", "no sub-window information available")
    wins = sum(1 for _, v in windows if v > 0)
    frac = wins / len(windows)
    if frac >= STABILITY_PASS:
        verdict = "pass"
    elif frac >= STABILITY_WARN:
        verdict = "warn"
    else:
        verdict = "fail"
    return _check(
        "stability", "Profitability across sub-windows",
        {"mode": mode, "n_subwindows": len(windows), "fraction_profitable": frac,
         "subwindow_values": [_round(v) for _, v in windows]},
        "H0: the strategy is profitable only in a minority of sub-windows "
        "(profits are regime luck, not an edge)",
        verdict,
        "if it passes: the strategy is profitable in at least 2/3 of its "
        "sub-windows, so the result is not one lucky regime",
        "sub-windows are still drawn from the same sample; a strategy can be stable "
        "and still overfit to the whole period")


def check_lookahead(record: Dict[str, Any], stats: Dict[str, Any]) -> Dict[str, Any]:
    strat = _get(record, "strategy", default={}) or {}
    perf = _get(record, "performance", default={}) or {}
    lag = strat.get("signal_lag_bars")
    exe = strat.get("execution_price")
    turnover = perf.get("turnover_per_bar")
    change_rate = strat.get("signal_change_rate_per_bar")
    problems: List[str] = []
    stat = {"signal_lag_bars": lag, "execution_price": exe,
            "turnover_per_bar": _round(turnover) if turnover is not None else None,
            "signal_change_rate_per_bar": change_rate}
    if not isinstance(lag, int):
        problems.append("signal_lag_bars not declared (contract violation)")
    elif lag == 0 and exe != "next_open":
        problems.append("signal_lag_bars=0 with execution at "
                        f"{exe!r} uses same-bar information (look-ahead)")
    elif lag == 0:
        problems.append("signal_lag_bars=0: only defensible with next_open "
                        "execution; verify fills manually")
    if turnover is not None:
        if float(turnover) < 0:
            problems.append("negative turnover_per_bar is impossible")
        elif float(turnover) > TURNOVER_IMPLAUSIBLE:
            problems.append(
                f"turnover_per_bar={turnover} exceeds 1.0: the whole portfolio is "
                "replaced more than once per bar — implausible for a lagged signal "
                "and a classic look-ahead/misreported-fills signature")
        if change_rate is not None and float(turnover) > 2.0 * float(change_rate):
            problems.append(
                f"turnover_per_bar={turnover} exceeds 2x the declared "
                f"signal_change_rate_per_bar={change_rate}: observed trading is "
                "faster than the declared signal can legally change — consistent "
                "with look-ahead or with fills that do not match the signal")
    verdict = "pass"
    if any("contract violation" in p or "look-ahead" in p or
           "faster than the declared signal" in p or "impossible" in p
           for p in problems):
        verdict = "fail"
    elif problems:
        verdict = "warn"
    elif turnover is not None and change_rate is None:
        verdict = "warn"
        problems.append("turnover_per_bar given without signal_change_rate_per_bar: "
                        "turnover-vs-lag consistency cannot be verified")
    return _check(
        "look_ahead_red_flags", "Look-ahead red flags in the signal layer",
        {**stat, "problems": problems},
        "H0: the observed turnover/behaviour is inconsistent with the declared "
        "signal lag and change rate (the signal layer peeks at the future)",
        verdict,
        "if it passes: the declared lag, execution price and turnover are mutually "
        "consistent — no free lunch visible in the reported trading pattern",
        "it cannot prove the absence of look-ahead inside feature construction; it "
        "only cross-checks the declared parameters against the observed trading "
        "statistics the record reports")


def check_regime_transfer(record: Dict[str, Any], stats: Dict[str, Any]) -> Dict[str, Any]:
    perf = _get(record, "performance", default={}) or {}
    is_reg = perf.get("is_regime_stats")
    oos_reg = perf.get("oos_regime_stats")
    if not isinstance(is_reg, list) or not isinstance(oos_reg, list) \
            or not is_reg or not oos_reg:
        return _check("regime_transfer", "IS vs OOS regime distribution shift",
                      {"is_regimes": None, "oos_regimes": None},
                      "H0: the OOS regime statistics come from a different "
                      "distribution than the IS ones (non-stationarity)",
                      "insufficient", "nothing",
                      "no regime statistics on both sides of the split")
    oos_by_name = {str(r.get("name", "")): r for r in oos_reg}
    rows = []
    worst_verdict = "pass"
    for r in is_reg:
        name = str(r.get("name", ""))
        o = oos_by_name.get(name)
        if o is None:
            rows.append({"regime": name, "note": "missing in oos_regime_stats"})
            worst_verdict = "warn"
            continue
        v_is = float(r.get("vol_per_bar", 0.0) or 0.0)
        v_oos = float(o.get("vol_per_bar", 0.0) or 0.0)
        m_is = float(r.get("mean_return_per_bar", 0.0) or 0.0)
        m_oos = float(o.get("mean_return_per_bar", 0.0) or 0.0)
        n_is = max(1, int(r.get("n_bars", 1) or 1))
        n_oos = max(1, int(o.get("n_bars", 1) or 1))
        vol_ratio = (v_oos / v_is) if v_is > 0 else None
        se_diff = math.sqrt((v_is ** 2) / n_is + (v_oos ** 2) / n_oos)
        shift_z = abs(m_oos - m_is) / se_diff if se_diff > 0 else 0.0
        rows.append({"regime": name,
                     "vol_ratio_oos_over_is": _round(vol_ratio),
                     "mean_shift_z": _round(shift_z),
                     "is_bars": n_is, "oos_bars": n_oos})
        bad = False
        if vol_ratio is not None and (vol_ratio > REGIME_VOL_RATIO_FAIL_HI or
                                      vol_ratio < REGIME_VOL_RATIO_FAIL_LO):
            bad = True
        if shift_z > REGIME_SHIFT_Z_FAIL:
            bad = True
        warn = False
        if vol_ratio is not None and (vol_ratio > REGIME_VOL_RATIO_WARN_HI or
                                      vol_ratio < REGIME_VOL_RATIO_WARN_LO):
            warn = True
        if shift_z > REGIME_SHIFT_Z_WARN:
            warn = True
        if bad:
            worst_verdict = "fail"
        elif warn and worst_verdict != "fail":
            worst_verdict = "warn"
    return _check(
        "regime_transfer", "IS vs OOS regime distribution shift",
        {"regimes": rows},
        "H0: the OOS regime statistics are shifted beyond tolerance relative to IS "
        "(volatility ratio outside [0.6, 1.67], or mean shift z > 2.5)",
        worst_verdict,
        "if it passes: the in-sample and out-of-sample regime statistics agree "
        "within tolerance, so the IS fit is not obviously regime-specific",
        "with few bars per regime the mean-shift z has low power; the check is "
        "mainly sensitive to volatility/shape shifts, and cannot rule out unseen "
        "future regimes (crypto regimes differ from the original Chinese-futures "
        "sample — that transfer risk is NOT covered here)")


def check_feature_drift(record: Dict[str, Any], stats: Dict[str, Any]) -> Dict[str, Any]:
    """Advisory OOD check: feature PSI / KS drift between train and OOS folds.

    This is the financial analogue of the Credal Transformer paper's OOD
    uncertainty separation. Absence of the optional block is advisory
    insufficient, not an evidence gap, so legacy records remain reviewable.
    """
    data = _get(record, "data", default={}) or {}
    rows = data.get("feature_drift")
    if not isinstance(rows, list) or not rows:
        return _check(
            "feature_drift", "Feature-level OOD drift (PSI / KS)",
            {"feature_drift_available": False},
            "H0: OOS feature distributions are not shifted relative to the train fold",
            "insufficient",
            "nothing — the record has no feature_drift block",
            "it cannot certify that features are in-distribution on OOS",
            advisory=True)
    parsed: List[Dict[str, Any]] = []
    flagged: List[str] = []
    max_psi: Optional[float] = None
    min_ks: Optional[float] = None
    for row in rows:
        if not isinstance(row, dict):
            continue
        feat = str(row.get("feature", "unknown"))
        psi = row.get("psi")
        ks_p = row.get("ks_pvalue")
        psi_f = float(psi) if isinstance(psi, (int, float)) else None
        ks_f = float(ks_p) if isinstance(ks_p, (int, float)) else None
        bad = ((psi_f is not None and psi_f > FEATURE_DRIFT_PSI_WARN)
               or (ks_f is not None and ks_f < FEATURE_DRIFT_KS_P_WARN))
        if bad:
            flagged.append(feat)
        if psi_f is not None:
            max_psi = psi_f if max_psi is None else max(max_psi, psi_f)
        if ks_f is not None:
            min_ks = ks_f if min_ks is None else min(min_ks, ks_f)
        parsed.append({"feature": feat, "psi": _round(psi_f), "ks_pvalue": _round(ks_f),
                       "flagged": bad, "window": row.get("window")})
    verdict = "warn" if flagged else "pass"
    return _check(
        "feature_drift", "Feature-level OOD drift (PSI / KS)",
        {"feature_drift_available": True,
         "features_checked": len(parsed),
         "flagged_features": flagged,
         "max_psi": _round(max_psi),
         "min_ks_pvalue": _round(min_ks),
         "psi_threshold": FEATURE_DRIFT_PSI_WARN,
         "ks_pvalue_threshold": FEATURE_DRIFT_KS_P_WARN,
         "features": parsed},
        "H0: OOS feature distributions are not shifted relative to the train fold "
        "(any PSI > 0.20 or KS p < 0.01 flags OOD risk)",
        verdict,
        "if it passes: reported features show no material PSI/KS shift on the "
        "reported windows, so the OOS point is not obviously OOD at feature level",
        "it only covers reported features/windows; drift can be legitimate or "
        "unreported, and it is advisory, not a blocker by itself",
        advisory=True)


def check_data_snooping(record: Dict[str, Any], stats: Dict[str, Any],
                        n_eff: int) -> Dict[str, Any]:
    hs = _get(record, "hypothesis_search", default={}) or {}
    reuse = bool(hs.get("same_bars_reused_across_rounds", False))
    rounds = int(hs.get("n_rounds_on_same_data", 0) or 0)
    selection_used_oos = bool(hs.get("selection_used_oos", False))
    stat = {"same_bars_reused_across_rounds": reuse,
            "n_rounds_on_same_data": rounds,
            "selection_used_oos": selection_used_oos,
            "effective_hypotheses": n_eff}
    if selection_used_oos:
        verdict = "fail"
    elif reuse and rounds >= 2:
        verdict = "warn"
    else:
        verdict = "pass"
    return _check(
        "data_snooping_reuse", "Data snooping / reuse across rounds",
        stat,
        "H0: the same bars were reused for selection across rounds without the "
        "reuse being counted in the hypothesis budget (the OOS window has quietly "
        "become part of the training set)",
        verdict,
        "if it passes: the record declares no cross-round reuse of the same bars "
        "and no selection on the OOS window",
        "it audits only what the record declares; undeclared reuse cannot be "
        "detected from a JSON record — pair it with the effective-hypotheses "
        "deflation, which at least prices the declared search")


def check_hyperparameter_load(record: Dict[str, Any], stats: Dict[str, Any]) -> Dict[str, Any]:
    hs = _get(record, "hypothesis_search", default={}) or {}
    n_feat = int(hs.get("n_features_selected", 0) or 0)
    n_thr = int(hs.get("n_thresholds_tuned", 0) or 0)
    n_params = n_feat + n_thr
    t_oos = stats["oos_bars"]
    ratio = (t_oos / (1 + n_params)) if t_oos > 0 else None
    stat = {"n_features_selected": n_feat, "n_thresholds_tuned": n_thr,
            "oos_bars": t_oos,
            "oos_bars_per_tuned_parameter": _round(ratio) if ratio is not None else None}
    if ratio is None:
        verdict = "insufficient"
    elif ratio >= HYPERPARAM_RATIO_PASS:
        verdict = "pass"
    elif ratio >= HYPERPARAM_RATIO_WARN:
        verdict = "warn"
    else:
        verdict = "fail"
    return _check(
        "hyperparameter_load", "Feature/threshold selection load vs OOS size",
        stat,
        "H0: the number of hand-selected features and thresholds is too large "
        "relative to the OOS sample for the reported fit to be distinguishable "
        "from selection noise",
        verdict,
        "if it passes: the OOS window carries at least ~100 bars per "
        "feature/threshold knob that was selected, so per-knob selection noise is "
        "small",
        "it is a crude load ratio, not a formal degrees-of-freedom correction; "
        "correlated features make the real load smaller, hand-tuning on IS makes "
        "the effective load larger")


# --------------------------------------------------------------------------- #
# Verdict assembly
# --------------------------------------------------------------------------- #

def review_record(record: Dict[str, Any], min_oos_bars: int = MIN_OOS_BARS_DEFAULT
                  ) -> Dict[str, Any]:
    """Review one validated round record and return the verdict dict."""
    errors = validate_record(record)
    if errors:
        raise RecordValidationError(errors)

    stats = _sharpe_stats(record)
    n_eff, n_eff_basis = _effective_hypotheses(record)
    dsr = _deflated_sharpe(stats, n_eff, record)

    checks = [
        check_deflated_sharpe(record, stats, n_eff, dsr),
        check_credal_bounds(record, stats, n_eff, dsr),
        check_credal_win_rate(record, stats),
        check_sample_size(record, stats),
        check_purge_embargo(record, stats),
        check_cost_sensitivity(record, stats),
        check_stability(record, stats),
        check_lookahead(record, stats),
        check_regime_transfer(record, stats),
        check_feature_drift(record, stats),
        check_data_snooping(record, stats, n_eff),
        check_hyperparameter_load(record, stats),
    ]

    fails = [c for c in checks if c["verdict"] == "fail" and not c.get("advisory")]
    warns = [c for c in checks if c["verdict"] == "warn" and not c.get("advisory")]
    gaps = [c for c in checks if c["verdict"] == "insufficient"
            and not c.get("advisory")]
    advisory_warns = [c for c in checks if c["verdict"] == "warn"
                      and c.get("advisory")]

    # Credal bounds (named lower bound) — the verdict is driven by the lower end.
    bounds = next(c for c in checks if c["name"] == "credal_sharpe_bounds")
    credal_lower = bounds["statistic"].get("credal_sharpe_lower")
    credal_upper = bounds["statistic"].get("credal_sharpe_upper")
    point_sharpe = stats["sharpe_annual"]

    blocking_reasons: List[str] = []
    for c in fails:
        blocking_reasons.append(f"{c['name']}: check failed — {c['null_hypothesis']}")

    evidence_gaps = [f"{c['name']}: insufficient evidence in record"
                     for c in gaps]
    sample_too_small = stats["oos_bars"] < min_oos_bars
    if sample_too_small:
        evidence_gaps.append(
            f"oos_n_bars={stats['oos_bars']} < required minimum {min_oos_bars}")

    adj_p = dsr.get("adjusted_p_value")
    # Lane 1: integrity violations always reject.
    integrity_fail = any(c["name"] in INTEGRITY_CHECKS for c in fails)
    # Lane 2: the claim is consistent with pure selection bias.
    selection_reject = (
        n_eff >= SELECTION_REJECT_MIN_TRIALS
        and adj_p is not None and adj_p > ADJ_P_REJECT
        and point_sharpe > 0
    )
    # Lane 3: not enough evidence to judge at all.
    evidence_insufficient = len(evidence_gaps) >= 2 or sample_too_small
    lower_nonpositive = credal_lower is not None and credal_lower <= 0

    if integrity_fail:
        verdict = "reject"
    elif selection_reject:
        verdict = "reject"
        blocking_reasons.append(
            "selection_bias: the reported Sharpe is consistent with the best of "
            f"N_eff={n_eff} noise trials (adjusted_p={adj_p} > {ADJ_P_REJECT}); "
            "the selection is biased upward and the claim does not survive "
            "multiple-testing adjustment")
    elif evidence_insufficient:
        verdict = "insufficient_evidence"
    elif fails:
        verdict = "reject"
    elif lower_nonpositive:
        verdict = "reject"
        blocking_reasons.append(
            f"credal_bounds: {CREDAL_LOWER_NAME}={credal_lower} <= 0 — the worst "
            "case consistent with the evidence is a non-positive edge")
    elif not warns and not advisory_warns \
            and (dsr.get("deflated_sharpe_probability") or 0) >= DSR_ACCEPT \
            and (adj_p is not None and adj_p <= ADJ_P_ACCEPT):
        verdict = "accept"
    else:
        verdict = "accept_with_caution"

    if verdict == "insufficient_evidence":
        blocking_reasons = []  # abstention is not a rejection
    required_next_actions = _next_actions(verdict, checks, stats, dsr, min_oos_bars)

    record_sha = hashlib.sha256(
        json.dumps(record, sort_keys=True, ensure_ascii=False,
                   separators=(",", ":")).encode("utf-8")).hexdigest()

    out = {
        "verdict": verdict,
        "credal_sharpe_lower": _round(credal_lower),
        "credal_sharpe_upper": _round(credal_upper),
        "credal_sharpe_lower_name": CREDAL_LOWER_NAME,
        "credal_sharpe_lower_description": CREDAL_LOWER_DESCRIPTION,
        "point_sharpe": _round(point_sharpe),
        "effective_hypotheses": n_eff,
        "effective_hypotheses_basis": n_eff_basis,
        "adjusted_p_value": _round(adj_p),
        "deflated_sharpe_probability": _round(dsr.get("deflated_sharpe_probability")),
        "minimum_detectable_sharpe": _round(
            next(c for c in checks if c["name"] == "sample_size_adequacy")
            ["statistic"].get("minimum_detectable_sharpe")),
        "cost_break_even_multiple": _round(
            next(c for c in checks if c["name"] == "cost_sensitivity")
            ["statistic"].get("break_even_cost_multiple")),
        "stability_fraction_profitable": _round(
            next(c for c in checks if c["name"] == "stability")
            ["statistic"].get("fraction_profitable")),
        "oos_bars": stats["oos_bars"],
        "evidence_gaps": evidence_gaps,
        "checks": checks,
        "blocking_reasons": blocking_reasons,
        "required_next_actions": required_next_actions,
        "provenance": {
            "round_id": record.get("round_id"),
            "source": record.get("source"),
            "created_at": record.get("created_at"),
            "record_sha256": record_sha,
            "code_version": CREDAL_VERSION,
            "schema_version": SCHEMA_VERSION,
        },
    }
    return out


def _next_actions(verdict: str, checks: List[Dict[str, Any]],
                  stats: Dict[str, Any], dsr: Dict[str, Any],
                  min_oos_bars: int) -> List[str]:
    actions: List[str] = []
    by_name = {c["name"]: c for c in checks}
    if verdict in ("accept", "accept_with_caution"):
        pass
    if by_name["purged_embargo_integrity"]["verdict"] != "pass":
        actions.append(
            "re-run the round with the declared purge+embargo gap actually present "
            "between IS end and OOS start (check timestamps, not flags)")
    if by_name["look_ahead_red_flags"]["verdict"] != "pass":
        actions.append(
            "audit the signal layer: declare signal_lag_bars and "
            "signal_change_rate_per_bar, execute at next_open, and explain any "
            "turnover above 1.0 per bar")
    if by_name["deflated_sharpe"]["verdict"] != "pass":
        actions.append(
            "report every trial (expressions, thresholds, rounds) and re-estimate "
            "the Sharpe with multiple-testing deflation, or pre-register the "
            "strategy before touching new data")
    if by_name["sample_size_adequacy"]["verdict"] == "fail":
        n_needed = by_name["sample_size_adequacy"]["statistic"].get(
            "oos_bars_needed_for_80pct_power")
        if n_needed is None:
            # A non-positive claimed Sharpe can never be detected at 80% power
            # by lengthening the window — the shortfall is the sign, not the
            # sample size.  Say that instead of rendering ">= None bars".
            actions.append(
                "the claimed OOS Sharpe is not positive, so no window length "
                "makes it detectable — fix the strategy before asking for more "
                "data (the minimum detectable Sharpe for this window is "
                f"{by_name['sample_size_adequacy']['statistic'].get('minimum_detectable_sharpe')})")
        else:
            actions.append(
                f"extend the OOS window to >= {n_needed} bars (or lower the claimed "
                "Sharpe) so the claim is detectable at 5% significance / 80% power")
    elif by_name["sample_size_adequacy"]["verdict"] == "warn":
        actions.append(
            "extend the OOS window: the claimed Sharpe is significant at 5% but "
            "under-powered (below the minimum detectable Sharpe)")
    if by_name["cost_sensitivity"]["verdict"] != "pass":
        actions.append(
            "re-run cost sensitivity to >= 2x base costs and report the "
            "gross/net decomposition; if the edge dies at 1x, kill the strategy")
    if by_name["stability"]["verdict"] != "pass":
        actions.append(
            "report per-sub-window (half-year / vol-regime) performance; a strategy "
            "profitable in < 2/3 of sub-windows is regime luck")
    if by_name["regime_transfer"]["verdict"] != "pass":
        actions.append(
            "compare IS vs OOS regime statistics and either re-fit per regime or "
            "state explicitly that the edge is regime-conditional")
    if by_name.get("feature_drift", {}).get("verdict") == "warn":
        actions.append(
            "review feature PSI/KS drift between train and OOS; retrain or "
            "recalibrate, or disclose OOD/regime dependence before promotion")
    if by_name["data_snooping_reuse"]["verdict"] != "pass":
        actions.append(
            "stop reusing the same bars for selection across rounds without "
            "counting each round in the hypothesis budget; hold out a truly "
            "untouched final window")
    if by_name["hyperparameter_load"]["verdict"] != "pass":
        actions.append(
            "reduce the number of hand-selected features/thresholds or extend the "
            "sample; report the full selection path so the load is auditable")
    if verdict == "insufficient_evidence":
        actions.append(
            "resubmit the record with full evidence: OOS period >= "
            f"{min_oos_bars} bars, return moments (or raw oos_returns), the full "
            "trial distribution, cost_sensitivity, subwindows and regime stats")
    # De-duplicate while preserving order.
    seen = set()
    return [a for a in actions if not (a in seen or seen.add(a))]


# --------------------------------------------------------------------------- #
# Human-readable report
# --------------------------------------------------------------------------- #

def render_report(verdicts: List[Dict[str, Any]]) -> str:
    """Render one or more verdicts as a Markdown report (deterministic)."""
    lines: List[str] = ["# Credal review report", "",
                        f"reviewer: src/yuka/credal.py v{CREDAL_VERSION} "
                        f"(schema {SCHEMA_VERSION})", ""]
    if len(verdicts) > 1:
        lines += ["## Comparison", "",
                  "| round | verdict | point Sharpe | S_worst | S_best | DSR | "
                  "adj. p | N_eff | blockers |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for v in verdicts:
            lines.append(
                f"| {v['provenance']['round_id']} | {v['verdict']} | "
                f"{v['point_sharpe']} | {v['credal_sharpe_lower']} | "
                f"{v['credal_sharpe_upper']} | {v['deflated_sharpe_probability']} | "
                f"{v['adjusted_p_value']} | {v['effective_hypotheses']} | "
                f"{len(v['blocking_reasons'])} |")
        lines.append("")
    for v in verdicts:
        lines += [f"## Round `{v['provenance']['round_id']}`", "",
                  f"**Verdict: {v['verdict'].upper()}**", ""]
        lines += ["| field | value |", "|---|---|",
                  f"| point_sharpe | {v['point_sharpe']} |",
                  f"| {v['credal_sharpe_lower_name']} (credal lower) | "
                  f"{v['credal_sharpe_lower']} |",
                  f"| credal upper | {v['credal_sharpe_upper']} |",
                  f"| effective_hypotheses | {v['effective_hypotheses']} |",
                  f"| deflated_sharpe_probability | "
                  f"{v['deflated_sharpe_probability']} |",
                  f"| adjusted_p_value | {v['adjusted_p_value']} |",
                  f"| minimum_detectable_sharpe | "
                  f"{v['minimum_detectable_sharpe']} |",
                  f"| cost_break_even_multiple | {v['cost_break_even_multiple']} |",
                  f"| stability_fraction_profitable | "
                  f"{v['stability_fraction_profitable']} |",
                  f"| oos_bars | {v['oos_bars']} |", ""]
        lines += ["### Checks", "",
                  "| check | verdict | null hypothesis | proves / does not prove |",
                  "|---|---|---|---|"]
        for c in v["checks"]:
            stat = json.dumps(c["statistic"], sort_keys=True,
                              ensure_ascii=False)[:160]
            lines.append(
                f"| `{c['name']}` | {c['verdict']} | {c['null_hypothesis']} | "
                f"**proves:** {c['proves']} — **does not prove:** "
                f"{c['does_not_prove']} |")
            lines.append(f"|  | statistic | `{stat}` |  |")
        lines.append("")
        if v["blocking_reasons"]:
            lines.append("### Blocking reasons")
            lines += [f"- {b}" for b in v["blocking_reasons"]] + [""]
        if v["evidence_gaps"]:
            lines.append("### Evidence gaps")
            lines += [f"- {g}" for g in v["evidence_gaps"]] + [""]
        if v["required_next_actions"]:
            lines.append("### Required next actions")
            lines += [f"- {a}" for a in v["required_next_actions"]] + [""]
        lines.append("### Provenance")
        lines += [f"- {k}: {val}" for k, val in
                  sorted(v["provenance"].items())] + [""]
    return "\n".join(lines)


def review_file(path: str, min_oos_bars: int = MIN_OOS_BARS_DEFAULT) -> Dict[str, Any]:
    return review_record(load_record(path), min_oos_bars=min_oos_bars)


def verdict_to_json(verdict: Dict[str, Any]) -> str:
    """Canonical, deterministic JSON text for a verdict."""
    return json.dumps(verdict, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
