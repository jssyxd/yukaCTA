import pandas as pd
from yuka_rdagent.factor_io import save_result


def calculate_meanrev_12h_z():
    df = pd.read_hdf("daily_pv.h5")
    df = df.reset_index().sort_values(["instrument", "datetime"]).set_index(["datetime", "instrument"])

    close = df["$close"]
    grouped = df.groupby(level="instrument")

    mean_12 = grouped["$close"].transform(lambda s: s.rolling(12, min_periods=12).mean())
    std_12 = grouped["$close"].transform(lambda s: s.rolling(12, min_periods=12).std())

    factor = -(close - mean_12) / std_12
    factor = factor.replace([float("inf"), float("-inf")], float("nan"))
    factor = factor.rename("meanrev_12h_z")

    save_result(factor.to_frame("meanrev_12h_z"))


if __name__ == "__main__":
    calculate_meanrev_12h_z()
