#!/usr/bin/env python3
"""build_qlib_crypto 的自检：合成一份 CHD 形状的 trades parquet，验证聚合逻辑。

    python scripts/selftest.py

覆盖：毫秒时间戳、十进制字符串价格/数量、open=first / close=last / high / low / volume=sum、
      符号 → Qlib 标的代码映射。
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from build_qlib_crypto import qlib_symbol, trades_to_daily  # noqa: E402


def main() -> int:
    # CHD trades 的真实形状：时间戳毫秒、价格/数量是十进制字符串
    rows = [
        # symbol, trade_time(ms), price, quantity
        ("XYZ:AAPL", 1_700_000_000_000, "190.10", "3"),
        ("XYZ:AAPL", 1_700_000_060_000, "191.40", "1"),
        ("XYZ:AAPL", 1_700_000_120_000, "189.90", "5"),
        ("XYZ:AAPL", 1_700_086_400_000, "195.00", "2"),  # 次日（+24h）
        ("BTCUSDT", 1_700_000_000_000, "42000.5", "0.5"),
    ]
    df = pd.DataFrame(
        {
            "symbol": [r[0] for r in rows],
            "trade_time": [r[1] for r in rows],
            "price": [r[2] for r in rows],
            "quantity": [r[3] for r in rows],
            "is_buyer_maker": [False, True, False, True, False],
        }
    )

    daily = trades_to_daily(df)
    print(daily.to_string(index=False))

    aapl = daily[daily["symbol"] == "XYZ:AAPL"]
    assert len(aapl) == 2, f"应有两个交易日，实际 {len(aapl)}"

    d0 = aapl.iloc[0]
    assert d0["open"] == 190.10, d0["open"]
    assert d0["high"] == 191.40, d0["high"]
    assert d0["low"] == 189.90, d0["low"]
    assert d0["close"] == 189.90, d0["close"]
    assert abs(d0["volume"] - 9.0) < 1e-9, d0["volume"]  # 3+1+5
    assert d0["factor"] == 1.0

    d1 = aapl.iloc[1]
    assert d1["open"] == 195.00 and d1["close"] == 195.00

    btc = daily[daily["symbol"] == "BTCUSDT"]
    assert len(btc) == 1 and abs(btc.iloc[0]["volume"] - 0.5) < 1e-9

    assert qlib_symbol("XYZ:AAPL") == "XYZ_AAPL", qlib_symbol("XYZ:AAPL")
    assert qlib_symbol("BTCUSDT") == "BTCUSDT"
    assert qlib_symbol("CASH:AMZN") == "CASH_AMZN"

    # parquet 往返（真数据是 parquet）
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "xyz_futures" / "2026-09-02" / "12" / "XYZ_AAPL_trades.parquet"
        p.parent.mkdir(parents=True)
        df.to_parquet(p)
        back = pd.read_parquet(p)
        d2 = trades_to_daily(back)
        assert len(d2[d2["symbol"] == "XYZ:AAPL"]) == 2

    print("\n全部断言通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
