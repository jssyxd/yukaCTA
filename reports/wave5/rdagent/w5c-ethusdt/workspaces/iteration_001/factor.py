import pandas as pd
from yuka_rdagent.factor_io import save_result

def calculate_range_f12_4():
    df = pd.read_hdf("daily_pv.h5")
    df = df.reset_index().sort_values("datetime").set_index(["datetime", "instrument"])

    factor = df["$F12"].astype("float64")
    factor = factor.rename("RANGE_F12_4")

    save_result(factor.to_frame("RANGE_F12_4"))
    return factor.to_frame("RANGE_F12_4")

if __name__ == "__main__":
    result = calculate_range_f12_4()
    print(result)
