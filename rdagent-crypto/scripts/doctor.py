#!/usr/bin/env python3
"""全链路体检：变量 → 端点 → 模型。

    python scripts/doctor.py            # 只查变量与端点
    python scripts/doctor.py --llm      # 额外发一次真实 chat 请求（主模型 + 复核模型）

只读操作：不写任何文件、不下单。密钥只显示前 4 位。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

OK, WARN, FAIL = "OK", "WARN", "FAIL"
results: list[tuple[str, str, str, str]] = []  # (level, 组, 项目, 详情)


def env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def mask(v: str) -> str:
    if not v:
        return "(未设置)"
    return v[:4] + "…" + v[-2:] if len(v) > 8 else "***"


def add(level: str, group: str, item: str, detail: str) -> None:
    results.append((level, group, item, detail))


def check_var(name: str, group: str, required: bool = True, hint: str = "") -> None:
    v = env(name)
    if v:
        add(OK, group, name, f"已设置 {mask(v)}")
    elif required:
        add(FAIL, group, name, f"未设置 —— {hint}" if hint else "未设置")
    else:
        add(WARN, group, name, f"未设置（可选）—— {hint}" if hint else "未设置（可选）")


def http(
    group: str,
    item: str,
    url: str,
    headers: dict | None = None,
    method: str = "GET",
    body: dict | None = None,
    hint: str = "",
) -> None:
    data = json.dumps(body).encode() if body is not None else None
    h = {"Content-Type": "application/json", "User-Agent": "rdagent-crypto-doctor/1.0"}
    h.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read(400).decode("utf-8", "ignore")
            add(OK, group, item, f"HTTP {r.status} · {raw[:120]}")
    except urllib.error.HTTPError as e:
        detail = f"HTTP {e.code}"
        if e.code in (401, 403):
            detail += " · 凭据无效/缺失"
        detail += f" · {hint}" if hint else ""
        add(FAIL if e.code in (401, 403) else WARN, group, item, detail)
    except Exception as e:  # noqa: BLE001
        add(WARN, group, item, f"{type(e).__name__}: {str(e)[:90]}" + (f" · {hint}" if hint else ""))


def chat(group: str, item: str, base: str, model: str, key: str) -> None:
    if not key:
        add(WARN, group, item, "无 key，跳过真实请求")
        return
    url = base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "reply with exactly: PONG"}],
        "max_tokens": 32,
        "temperature": 0,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            body = json.loads(r.read().decode("utf-8", "ignore"))
            text = body["choices"][0]["message"].get("content", "")
            add(OK, group, item, f"{model} → {text.strip()[:40]!r}")
    except urllib.error.HTTPError as e:
        add(FAIL, group, item, f"HTTP {e.code} · {e.read().decode('utf-8','ignore')[:160]}")
    except Exception as e:  # noqa: BLE001
        add(FAIL, group, item, f"{type(e).__name__}: {str(e)[:140]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="额外发真实 chat 请求")
    args = ap.parse_args()

    # ---- 1. LLM 主模型 ------------------------------------------------------
    check_var("CHAT_MODEL", "LLM-主", hint="应为 openai/MiniMax-M3.1-Flash")
    check_var("OPENAI_API_BASE", "LLM-主")
    check_var("OPENAI_API_KEY", "LLM-主", hint="MiniMax 开放平台 key")
    # ---- 2. 复核模型（DeepSeek 官方 deepseek-flash = DeepSeek V4.1 Flash）----
    check_var("REVIEW_MODEL", "LLM-复核", required=False, hint="默认 deepseek-flash")
    check_var("REVIEW_API_BASE", "LLM-复核", required=False, hint="默认 https://api.deepseek.com")
    check_var("REVIEW_API_KEY", "LLM-复核", required=False, hint="留空则用 DEEPSEEK_API_KEY")
    check_var("DEEPSEEK_API_KEY", "LLM-复核", required=False, hint="DeepSeek 官方 key")
    # ---- 3. Embedding ------------------------------------------------------
    em = env("EMBEDDING_MODEL")
    if not em:
        add(FAIL, "LLM-向量", "EMBEDDING_MODEL", "未设置")
    elif not em.startswith("litellm_proxy/"):
        add(FAIL, "LLM-向量", "EMBEDDING_MODEL", f"{em} 缺少 litellm_proxy/ 前缀 → 会误发到 {env('OPENAI_API_BASE') or 'chat base'}")
    else:
        add(OK, "LLM-向量", "EMBEDDING_MODEL", em)
    check_var("LITELLM_PROXY_API_BASE", "LLM-向量")
    check_var("LITELLM_PROXY_API_KEY", "LLM-向量", required=False, hint="硅基流动 key")

    # ---- 4. 数据源 ---------------------------------------------------------
    check_var("CRYPTOHFTDATA_API_KEY", "数据", required=False, hint="免费注册可去限速；不填走 60/min 限流档")
    http("数据", "CryptoHFTData status",
         (env("CRYPTOHFTDATA_API_BASE") or "https://api.cryptohftdata.com") + "/v1/status",
         hint="主数据源")
    http("数据", "CryptoHFTData symbols", (env("CRYPTOHFTDATA_API_BASE") or "https://api.cryptohftdata.com")
         + "/v1/symbols?exchange=hyperliquid_futures&data_type=trades")
    http("数据", "Binance 归档", "https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-10.zip")
    http("数据", "OKX candles", "https://www.okx.com/api/v5/market/candles?instId=BTC-USDT-SWAP&bar=1H&limit=1")
    http("数据", "Hyperliquid perpDexs", "https://api.hyperliquid.xyz/info", method="POST",
         body={"type": "perpDexs"})
    http("数据", "Alpaca 现货参考 AAPL", "https://data.alpaca.markets/v2/stocks/AAPL/bars"
         "?timeframe=1Day&start=2026-11-01&end=2026-11-10&limit=2&feed=sip",
         headers={"APCA-API-KEY-ID": env("ALPACA_API_KEY"), "APCA-API-SECRET-KEY": env("ALPACA_API_SECRET")})
    http("数据", "Alpaca 加密（免鉴权）", "https://data.alpaca.markets/v1beta3/crypto/us/bars"
         "?symbols=BTC/USD&timeframe=1Day&start=2026-11-01&end=2026-11-05&limit=2")

    # ---- 5. 运行时 ---------------------------------------------------------
    for v in ("QLIB_FACTOR_TRAIN_START", "QLIB_FACTOR_TEST_END", "FACTOR_CoSTEER_DATA_FOLDER",
              "MODEL_CoSTEER_ENV_TYPE", "QLIB_CRYPTO_DATA"):
        check_var(v, "运行时")

    # ---- 6. 真实模型调用 ---------------------------------------------------
    if args.llm:
        chat("LLM-实测", "主模型 " + (env("CHAT_MODEL") or "?").split("/")[-1],
             env("OPENAI_API_BASE") or "https://api.minimaxi.com/v1",
             (env("CHAT_MODEL") or "").split("/")[-1], env("OPENAI_API_KEY"))
        chat("LLM-实测", "复核模型 " + (env("REVIEW_MODEL") or "deepseek-flash"),
             env("REVIEW_API_BASE") or "https://api.deepseek.com",
             env("REVIEW_MODEL") or "deepseek-flash",
             env("REVIEW_API_KEY") or env("DEEPSEEK_API_KEY"))

    # ---- 输出 --------------------------------------------------------------
    width = max(len(r[2]) for r in results)
    group = None
    for level, g, item, detail in results:
        if g != group:
            print(f"\n=== {g} ===")
            group = g
        print(f"  [{level:4}] {item:<{width}}  {detail}")

    n_fail = sum(1 for r in results if r[0] == FAIL)
    n_warn = sum(1 for r in results if r[0] == WARN)
    print(f"\n{len(results)} 项检查：{n_fail} FAIL / {n_warn} WARN")
    if n_fail:
        print("先修 FAIL 项，再跑 RD-Agent。")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
