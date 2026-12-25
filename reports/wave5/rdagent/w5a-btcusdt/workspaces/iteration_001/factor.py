import numpy as np
import pandas as pd

from yuka_rdagent.factor_io import save_result


def calculate_neg_realized_volatility_16():
    """Negated 16-bar realized volatility of log close-to-close returns.

    r_t = ln(C_t / C_{t-1})
    factor_t = -sqrt( (1/15) * sum_{i=0}^{15} (r_{t-i} - mean_16(r))^2 )
             = -rolling_std_16(log_ret, ddof=1)
    """
    # Load source data and restore flat columns for easy manipulation
    df = pd.read_hdf("daily_pv.h5")
    df = df.reset_index()
    df = df.sort_values(["instrument", "datetime"]).reset_index(drop=True)

    # Log close-to-close returns per instrument
    prev_close = df.groupby("instrument")["$close"].shift(1)
    df["_log_ret"] = np.log(df["$close"] / prev_close)

    # 16-bar sample std (ddof=1 => denominator N-1 = 15) of log returns, negated
    factor_vals = -df.groupby("instrument")["_log_ret"].transform(
        lambda s: s.rolling(16, min_periods=16).std(ddof=1)
    )

    out = df[["datetime", "instrument"]].copy()
    out["neg_realized_volatility_16"] = factor_vals.values
    out = out.set_index(["datetime", "instrument"]).sort_index()

    save_result(out)
    return out


if __name__ == "__main__":
    calculate_neg_realized_volatility_16()
