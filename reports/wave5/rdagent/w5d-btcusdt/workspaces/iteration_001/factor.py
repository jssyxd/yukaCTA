import pandas as pd
from yuka_rdagent.factor_io import save_result


def calculate_range_rev_4():
    df = pd.read_hdf("daily_pv.h5")
    df = df.reset_index()
    df = df.sort_values(["instrument", "datetime"])

    range_denom = df["$high"] - df["$low"] + 1e-12
    df["intrabar_ratio"] = (df["$close"] - df["$open"]) / range_denom

    df["range_rev_4"] = -df.groupby("instrument")["intrabar_ratio"].transform(
        lambda s: s.rolling(window=4, min_periods=4).mean()
    )

    result = df.set_index(["datetime", "instrument"])[["range_rev_4"]]
    result = result.sort_index()
    save_result(result)


if __name__ == "__main__":
    calculate_range_rev_4()
