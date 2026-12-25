import pandas as pd
from yuka_rdagent.factor_io import save_result

def calculate_volume_trend_24_168():
    df = pd.read_hdf("daily_pv.h5")
    df = df.reset_index().sort_values(["instrument", "datetime"])
    df = df.set_index(["datetime", "instrument"])

    vol = df["$volume"].astype("float64")

    # Trailing 24-bar and 168-bar arithmetic means of volume, per instrument
    mean_24 = vol.groupby(level="instrument").transform(
        lambda s: s.rolling(window=24, min_periods=24).mean()
    )
    mean_168 = vol.groupby(level="instrument").transform(
        lambda s: s.rolling(window=168, min_periods=168).mean()
    )

    factor = mean_24 / mean_168 - 1.0
    factor = factor.replace([float("inf"), float("-inf")], float("nan"))

    result = factor.to_frame("volume_trend_24_168").sort_index()
    save_result(result)

if __name__ == "__main__":
    calculate_volume_trend_24_168()
