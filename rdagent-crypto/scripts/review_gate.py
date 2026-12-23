#!/usr/bin/env python3
"""DeepSeek 复核门禁：把 RD-Agent 的产出交给复核模型挑刺，输出结构化结论。

    python scripts/review_gate.py --in logs/fin_factor/xxx.md --out logs/review/xxx.json
    python scripts/review_gate.py --in xxx.md --rubric "重点看样本外稳健性与换手" --strict

退出码：0 = 通过；2 = 需返工；1 = 调用失败（网络/凭据）。
门禁本身不做任何交易动作，只输出意见。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request

SYSTEM = """你是量化研究流程的独立复核人（red-team）。
你拿到的是研究助手（factor/model/quant 场景）产出的材料。
请以严格、具体、可证伪的方式挑毛病，不要客套，不要复述原文。

只输出 JSON，结构：
{
  "verdict": "pass" | "revise" | "reject",
  "score": 0-100,
  "issues": [{"severity": "high|medium|low", "issue": "...", "why_it_matters": "...", "suggested_fix": "..."}],
  "checklist": {
    "data_leakage": "ok|problem|na",
    "lookahead_bias": "ok|problem|na",
    "cost_assumption": "ok|problem|na",
    "sample_robustness": "ok|problem|na",
    "overfitting": "ok|problem|na",
    "reproducibility": "ok|problem|na"
  },
  "summary": "三句话以内"
}"""

USER_TMPL = """待复核材料（可能很长，节选）：

{body}

额外要求：
{rubric}

只输出上述 JSON。"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="待复核文件")
    ap.add_argument("--out", default="", help="输出 JSON 路径（默认打印到 stdout）")
    ap.add_argument("--rubric", default="无特别要求，按通用标准复核。")
    ap.add_argument("--max-chars", type=int, default=40000)
    ap.add_argument("--strict", action="store_true", help="verdict != pass 时退出码 2")
    args = ap.parse_args()

    # 默认走 DeepSeek 官方；REVIEW_* 留空则依次回退 DEEPSEEK_API_KEY / OPENAI_API_KEY
    base = (os.environ.get("REVIEW_API_BASE") or "https://api.deepseek.com").rstrip("/")
    model = os.environ.get("REVIEW_MODEL") or "deepseek-flash"
    key = (os.environ.get("REVIEW_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
           or os.environ.get("OPENAI_API_KEY", ""))
    if not base or not key:
        print("缺少 REVIEW_API_KEY 且 OPENAI_API_KEY 也为空（见 env/11-llm-reviewer.env 与 env/90-local.env）", file=sys.stderr)
        return 1

    body = open(args.inp, encoding="utf-8", errors="ignore").read()[: args.max_chars]
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER_TMPL.format(body=body, rubric=args.rubric)},
        ],
        "temperature": float(os.environ.get("REVIEW_TEMPERATURE", "0.1")),
        "max_tokens": int(os.environ.get("REVIEW_MAX_TOKENS", "8192")),
    }
    req = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=int(os.environ.get("REVIEW_TIMEOUT", "180"))) as r:
            data = json.loads(r.read().decode("utf-8", "ignore"))
    except urllib.error.HTTPError as e:
        print(f"复核模型 HTTP {e.code}: {e.read().decode('utf-8','ignore')[:300]}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001
        print(f"复核模型调用失败：{type(e).__name__}: {e}", file=sys.stderr)
        return 1

    text = data["choices"][0]["message"].get("content", "").strip()
    # MiniMax-M3 会把 <think> 混进 content（M4/M3.1-Flash 不会），这里统一剥掉
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.split("\n", 1)[1] if "\n" in text else text
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = {"verdict": "unknown", "raw": text}

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(parsed, f, ensure_ascii=False, indent=2)
        print(f"复核结论已写入 {args.out}")
    else:
        print(json.dumps(parsed, ensure_ascii=False, indent=2))

    verdict = str(parsed.get("verdict", "")).lower()
    if args.strict and verdict != "pass":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
