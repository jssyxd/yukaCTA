import numpy as np
import pandas as pd
from yuka_rdagent.factor_io import save_result


def calculate_volreg_f12():
    df = pd.read_hdf("daily_pv.h5")
    df = df.reset_index().sort_values("datetime").set_index(["datetime", "instrument"])

    close = df["$close"].astype("float64")
    log_ret = np.log(close).groupby(level="instrument").diff()

    sigma_12 = log_ret.groupby(level="instrument").transform(
        lambda x: x.rolling(12, min_periods=12).std()
    )
    sigma_48 = log_ret.groupby(level="instrument").transform(
        lambda x: x.rolling(48, min_periods=48).std()
    )

    f12 = df["$F12"].astype("float64")

    factor = f12 * (sigma_12 / sigma_48 - 1.0)
    factor = factor.replace([np.inf, -np.inf], np.nan)
    factor = factor.rename("VOLREG_F12")

    save_result(factor.to_frame("VOLREG_F12"))
    return factor.to_frame("VOLREG_F12")


if __name__ == "__main__":
    result = calculate_volreg_f12()
    print(result)
