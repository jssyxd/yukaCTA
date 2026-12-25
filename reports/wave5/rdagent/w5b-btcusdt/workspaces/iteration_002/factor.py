import pandas as pd

from yuka_rdagent.factor_io import save_result

def calculate_yuka_mom_spread_F4_F6():
    df = pd.read_hdf("daily_pv.h5")
    df = df.reset_index().sort_values("datetime").set_index(["datetime", "instrument"])

    factor = df["$F4"] - df["$F6"]
    factor.name = "yuka_mom_spread_F4_F6"

    save_result(factor.to_frame("yuka_mom_spread_F4_F6"))

    return factor

if __name__ == "__main__":
    factor = calculate_yuka_mom_spread_F4_F6()
    print(factor.to_frame("yuka_mom_spread_F4_F6"))
