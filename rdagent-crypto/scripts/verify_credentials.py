#!/usr/bin/env python3
"""凭据最小探测台：每个凭据只发 1 个最小请求，输出 PASS/FAIL/SKIP 表。

    bash scripts/env.sh python scripts/verify_credentials.py
    bash scripts/env.sh python scripts/verify_credentials.py --only okx,chd,deepseek

密钥只从环境变量读；没配的凭据显示 SKIP 而不是无意义的 401。
输出永远脱敏（不打印任何 key 内容）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

ROWS: list[tuple[str, str, str]] = []  # (name, status, detail)


def env(*names: str) -> str:
    for n in names:
        v = (os.environ.get(n) or "").strip()
        if v:
            return v
    return ""


def hit(name: str, url: str, headers=None, method="GET", body=None, timeout=25, ok=(200,)) -> None:
    h = {"User-Agent": "verify-credentials/1.0", "Accept": "*/*"}
    h.update(headers or {})
    data = json.dumps(body).encode() if body is not None else None
    if data:
        h["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read(240).decode("utf-8", "ignore")
            ROWS.append((name, "PASS" if r.status in ok else "FAIL", f"HTTP {r.status} {raw[:90]}"))
    except urllib.error.HTTPError as e:
        raw = e.read(240).decode("utf-8", "ignore")
        ROWS.append((name, "PASS" if e.code in ok else "FAIL", f"HTTP {e.code} {raw[:110]}"))
    except Exception as e:  # noqa: BLE001
        ROWS.append((name, "FAIL", f"{type(e).__name__}: {str(e)[:90]}"))


def skip(name: str, why: str) -> None:
    ROWS.append((name, "SKIP", why))


def bearer(name: str, url: str, key: str, method="GET", body=None, extra=None, timeout=25) -> None:
    if not key:
        skip(name, "未配置 key")
        return
    headers = {"Authorization": f"Bearer {key}"}
    headers.update(extra or {})
    hit(name, url, headers, method, body, timeout)


def chat(name: str, base: str, model: str, key: str) -> None:
    if not key:
        skip(name, "未配置 key")
        return
    hit(name, base.rstrip("/") + "/chat/completions",
        {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, "POST",
        {"model": model, "messages": [{"role": "user", "content": "reply PONG"}], "max_tokens": 16}, timeout=60)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="逗号分隔的服务名过滤")
    args = ap.parse_args()
    only = {s.strip().lower() for s in args.only.split(",") if s.strip()}

    def want(tag: str) -> bool:
        return not only or tag in only

    # ---------------- LLM ----------------
    if want("minimax"):
        chat("MiniMax M3.1-Flash（主）", env("OPENAI_API_BASE") or "https://api.minimaxi.com/v1",
             (env("CHAT_MODEL") or "openai/MiniMax-M3.1-Flash").split("/")[-1], env("OPENAI_API_KEY"))
    if want("minimax-m4"):
        chat("MiniMax M4（复核备选）", "https://api.minimaxi.com/v1", "MiniMax-M4", env("OPENAI_API_KEY"))
    if want("deepseek"):
        chat("DeepSeek deepseek-flash（复核）", env("REVIEW_API_BASE") or "https://api.deepseek.com",
             env("REVIEW_MODEL") or "deepseek-flash", env("REVIEW_API_KEY", "DEEPSEEK_API_KEY"))
    if want("gemini"):
        key = env("LITELLM_PROXY_API_KEY", "GEMINI_API_KEY")
        base = env("LITELLM_PROXY_API_BASE") or "https://generativelanguage.googleapis.com/v1beta/openai"
        if not key:
            skip("Gemini embedding", "未配置 key")
        else:
            hit("Gemini embedding gemini-embedding-001", base.rstrip("/") + "/embeddings",
                {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, "POST",
                {"model": "gemini-embedding-001", "input": ["hello"]})
    if want("openrouter"):
        bearer("OpenRouter models", "https://openrouter.ai/api/v1/models", env("OPENROUTER_API_KEY"))
    if want("xai"):
        bearer("xAI grok models", "https://api.x.ai/v1/models", env("XAI_API_KEY"))
    if want("cerebras"):
        bearer("Cerebras models", "https://api.cerebras.ai/v1/models", env("CEREBRAS_API_KEY"))
    if want("nvidia"):
        bearer("NVIDIA NIM models", "https://integrate.api.nvidia.com/v1/models", env("NVIDIA_API_KEY"))
    if want("mimo"):
        bearer("xiaomi mimo models", "https://api.xiaomimimo.com/v1/models", env("MIMO_API_KEY"))
    if want("groq"):
        bearer("Groq models", "https://api.groq.com/openai/v1/models", env("GROQ_API_KEY"))
    if want("hf"):
        bearer("HuggingFace whoami", "https://huggingface.co/api/whoami-v2", env("HF_TOKEN"))
    if want("siliconflow"):
        bearer("SiliconFlow models", "https://api.siliconflow.cn/v1/models", env("SILICONFLOW_API_KEY"))
    if want("notion"):
        bearer("Notion users/me", "https://api.notion.com/v1/users/me", env("NOTION_API_KEY"),
               extra={"Notion-Version": "2022-06-28"})
    if want("vercel"):
        bearer("Vercel user", "https://api.vercel.com/v2/user", env("VERCEL_TOKEN"))
    if want("cloudflare"):
        bearer("Cloudflare token verify", "https://api.cloudflare.com/client/v4/user/tokens/verify",
               env("CLOUDFLARE_API_TOKEN"))
    if want("context7"):
        bearer("Context7 search", "https://api.context7.com/v1/search?query=python&tokens=2000",
               env("CONTEXT7_API_KEY"))
    if want("exa"):
        key = env("EXA_API_KEY")
        if not key:
            skip("Exa search", "未配置 key")
        else:
            hit("Exa search", "https://api.exa.ai/search", {"x-api-key": key}, "POST",
                {"query": "RD-Agent", "numResults": 1})

    # ---------------- 数据 / 交易 ----------------
    if want("chd"):
        base = env("CRYPTOHFTDATA_API_BASE") or "https://api.cryptohftdata.com"
        k = env("CRYPTOHFTDATA_API_KEY")
        hit("CryptoHFTData（带 key）", base + "/v1/status", {"X-API-Key": k} if k else {})
        hit("CryptoHFTData（无 key 免费档）", base + "/v1/status")
    if want("binance"):
        hit("Binance 公开归档", "https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-2026-10.zip")
    if want("okx"):
        hit("OKX 公共行情", "https://www.okx.com/api/v5/market/candles?instId=BTC-USDT-SWAP&bar=1H&limit=1")
    if want("hyperliquid"):
        hit("Hyperliquid perpDexs", "https://api.hyperliquid.xyz/info", {"Content-Type": "application/json"},
            "POST", {"type": "perpDexs"})
    if want("alpaca"):
        key, sec = env("ALPACA_API_KEY"), env("ALPACA_API_SECRET")
        if not (key and sec):
            skip("Alpaca TradFi 参考行情", "未配置 key")
        else:
            hit("Alpaca TradFi 参考行情 AAPL 日线", "https://data.alpaca.markets/v2/stocks/AAPL/bars"
                "?timeframe=1Day&start=2026-11-01&end=2026-11-20&limit=3&feed=iex",
                {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec})
            hit("Alpaca 最新报价", "https://data.alpaca.markets/v2/stocks/quotes/latest?symbols=AAPL",
                {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec})
            hit("Alpaca 新闻", "https://data.alpaca.markets/v1beta1/news?symbols=AAPL"
                "&start=2026-12-01&end=2026-12-12&limit=1",
                {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec})
        hit("Alpaca 加密历史（免鉴权）", "https://data.alpaca.markets/v1beta3/crypto/us/bars"
            "?symbols=BTC/USD&timeframe=1Day&start=2026-11-01&end=2026-11-05&limit=2")
    if want("etherscan"):
        key = env("ETHERSCAN_API_KEY")
        if not key:
            skip("Etherscan V2", "未配置 key")
        else:
            hit("Etherscan V2", "https://api.etherscan.io/v2/api?chainid=1&module=account&action=balance"
                "&address=0x0000000000000000000000000000000000000000&tag=latest&apikey=" + key)
    if want("birdeye"):
        key = env("BIRDEYE_API_KEY")
        if not key:
            skip("BirdEye", "未配置 key")
        else:
            hit("BirdEye", "https://public-api.birdeye.so/defi/token_overview"
                "?address=So11111111111111111111111111111111111111112&token=" + key)
    if want("github"):
        bearer("GitHub user", "https://api.github.com/user", env("GITHUB_TOKEN"))
    if want("kaggle"):
        bearer("Kaggle competitions", "https://www.kaggle.com/api/v1/competitions/list?page=1",
               env("KAGGLE_TOKEN"))
    if want("youtube"):
        key = env("YOUTUBE_API_KEY")
        if not key:
            skip("YouTube channels", "未配置 key")
        else:
            hit("YouTube channels", "https://www.googleapis.com/youtube/v3/channels?part=snippet"
                "&id=UC_x5XG1OV2P6uZZ5FSM9Ttw&key=" + key)
    if want("supabase"):
        bearer("Supabase organizations", "https://api.supabase.com/v1/organizations", env("SUPABASE_TOKEN"))
    if want("render"):
        bearer("Render services", "https://api.render.com/v1/services", env("RENDER_API_KEY"))
    if want("twitter"):
        bearer("X/Twitter app-only", "https://api.twitter.com/2/users/me", env("TWITTER_BEARER_TOKEN"))
    if want("mongodb"):
        skip("MongoDB", "需 pymongo 驱动，未装")

    w = max((len(r[0]) for r in ROWS), default=10)
    for name, status, detail in ROWS:
        print(f"[{status:4}] {name:<{w}}  {detail}")
    npass = sum(1 for r in ROWS if r[1] == "PASS")
    nfail = sum(1 for r in ROWS if r[1] == "FAIL")
    print(f"\n{len(ROWS)} 项：{npass} PASS / {nfail} FAIL / {sum(1 for r in ROWS if r[1]=='SKIP')} SKIP")
    return 0


if __name__ == "__main__":
    sys.exit(main())
