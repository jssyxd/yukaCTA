import numpy as np
import pandas as pd
from yuka_rdagent.factor_io import save_result


def calculate_asym_120():
    """
    Tail-risk asymmetry factor over a fixed 120-bar window.

    asym_120_t = downside_semivol_t(120) / upside_semivol_t(120) - 1

    downside_semivol_t(120) = sqrt( (1/120) * sum_{i=1..120} r_{t-i+1}^2 * 1[r_{t-i+1} < 0] )
    upside_semivol_t(120)   = sqrt( (1/120) * sum_{i=1..120} r_{t-i+1}^2 * 1[r_{t-i+1} >= 0] )

    where r_t = ln($close_t / $close_{t-1}) is the 1h log return.

    Fixed hyperparameter: window = 120 bars (trailing 120 returns, current/past only).
    """
    df = pd.read_hdf("daily_pv.h5")
    df = df.reset_index().sort_values(["instrument", "datetime"]).set_index(["datetime", "instrument"])

    window = 120
    close = df["$close"].astype(float)

    # 1h log return per instrument: r_t = ln(close_t / close_{t-1})
    log_ret = close.groupby(level="instrument", group_keys=False).transform(
        lambda x: np.log(x / x.shift(1))
    )

    # Squared returns split into downside (r < 0) and upside (r >= 0) parts.
    # Where the return itself is NaN (first bar of each instrument) keep NaN so
    # that the first valid window starts after 120 usable returns.
    neg_sq = (log_ret ** 2).where(log_ret < 0, 0.0).where(log_ret.notna(), np.nan)
    pos_sq = (log_ret ** 2).where(log_ret >= 0, 0.0).where(log_ret.notna(), np.nan)

    # Trailing 120-bar sums of squared negative / non-negative returns.
    neg_sq_sum = neg_sq.groupby(level="instrument", group_keys=False).transform(
        lambda x: x.rolling(window, min_periods=window).sum()
    )
    pos_sq_sum = pos_sq.groupby(level="instrument", group_keys=False).transform(
        lambda x: x.rolling(window, min_periods=window).sum()
    )

    # Semideviations (denominator fixed at the window length 120).
    downside_semivol = np.sqrt(neg_sq_sum / window)
    upside_semivol = np.sqrt(pos_sq_sum / window)

    # Guard against a zero upside semideviation (all 120 returns non-negative).
    factor = downside_semivol / upside_semivol.replace(0.0, np.nan) - 1.0
    factor.name = "asym_120"

    save_result(factor.to_frame("asym_120"))


if __name__ == "__main__":
    calculate_asym_120()
