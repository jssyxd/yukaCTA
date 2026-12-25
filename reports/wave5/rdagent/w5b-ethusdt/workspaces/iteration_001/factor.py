import pandas as pd
import numpy as np
from yuka_rdagent.factor_io import save_result


def calculate_channel_pos_64():
    df = pd.read_hdf("daily_pv.h5")
    df = df.reset_index().sort_values(["instrument", "datetime"]).set_index(["datetime", "instrument"])

    close = df["$close"]
    low = df["$low"]
    high = df["$high"]

    min_low = low.groupby(level="instrument", group_keys=False).rolling(64).min().reset_index(level=0, drop=True)
    max_high = high.groupby(level="instrument", group_keys=False).rolling(64).max().reset_index(level=0, drop=True)

    denom = max_high - min_low
    denom = denom.replace(0.0, np.nan)

    factor = (close - min_low) / denom - 0.5

    # Restore the full (datetime, instrument) MultiIndex ordering used by input
    factor = factor.reindex(df.index)

    save_result(factor.to_frame("channel_pos_64"))


if __name__ == "__main__":
    calculate_channel_pos_64()
