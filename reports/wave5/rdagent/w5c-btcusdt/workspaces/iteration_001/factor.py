import numpy as np
import pandas as pd
from yuka_rdagent.factor_io import save_result


def calculate_channel_pos_24():
    df = pd.read_hdf("daily_pv.h5")
    df = df.reset_index().sort_values(["instrument", "datetime"])

    grouped = df.groupby("instrument", sort=False)
    rolling_max_high = (
        grouped["$high"].rolling(24, min_periods=24).max().reset_index(level=0, drop=True)
    )
    rolling_min_low = (
        grouped["$low"].rolling(24, min_periods=24).min().reset_index(level=0, drop=True)
    )

    channel_range = rolling_max_high - rolling_min_low
    channel_range = channel_range.replace(0.0, np.nan)

    factor = (df["$close"] - rolling_min_low) / channel_range - 0.5

    result = factor.to_frame("channel_pos_24")
    result.index = pd.MultiIndex.from_arrays(
        [df["datetime"], df["instrument"]], names=["datetime", "instrument"]
    )
    result = result.sort_index()

    save_result(result)


if __name__ == "__main__":
    calculate_channel_pos_24()
