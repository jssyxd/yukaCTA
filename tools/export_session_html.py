#!/usr/bin/env python3
"""Export an OMP session JSONL transcript to a self-contained HTML file.

Only user/assistant messages and tool-call summaries are rendered.  Thinking
blocks and raw tool outputs are intentionally omitted; secrets that appeared in
user prompts or tool arguments are redacted before output.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path
from typing import Any

SECRET_PATTERNS = [
    re.compile(r"KGAT_[A-Za-z0-9]+"),
    re.compile(r"hf_[A-Za-z0-9]{8,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{8,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{6,}"),
    re.compile(r"AQ\.[A-Za-z0-9_.-]{8,}"),
    re.compile(r"(?i)Bearer\s+[A-Za-z0-9._-]{8,}"),
    re.compile(r"\b[0-9a-fA-F]{48,}\b"),
    re.compile(r"(?i)((?:api[_-]?key|token|secret)\s*[:=]\s*)([^\s,;]+)"),
]


def redact(text: str) -> str:
    out = str(text)
    for pat in SECRET_PATTERNS[:-1]:
        out = pat.sub("[REDACTED]", out)
    out = SECRET_PATTERNS[-1].sub(r"\1[REDACTED]", out)
    return out


def rich_text_to_text(rich: Any) -> str:
    if not isinstance(rich, list):
        return ""
    parts: list[str] = []
    for item in rich:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            typ = item.get("type")
            if typ == "paste":
                content = item.get("content")
                if isinstance(content, list):
                    parts.append("\n".join(str(x) for x in content))
                elif content:
                    parts.append(str(content))
            elif typ == "text":
                parts.append(str(item.get("text", "")))
            elif typ == "skill":
                parts.append(f"[skill: {item.get('name')}]")
    return "\n".join(p for p in parts if p)


def content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "\n".join(parts)


def tool_summary(tc: dict[str, Any]) -> str:
    name = tc.get("name", "tool")
    args = tc.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {"raw": args}
    keep = {}
    if isinstance(args, dict):
        for k in ("i", "intent", "command", "path", "query", "url"):
            if k in args:
                keep[k] = args[k]
    body = json.dumps(keep, ensure_ascii=False)
    if len(body) > 1800:
        body = body[:1800] + "…"
    return f"{name}: {body}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    session = Path(args.session)
    out = Path(args.out)
    records: list[dict[str, Any]] = []
    for line in session.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except Exception:
            continue

    messages: list[dict[str, Any]] = []
    for rec in records:
        rtype = rec.get("type")
        ts = rec.get("timestamp") or ""
        if rtype == "custom_message" and rec.get("customType") == "skill-prompt":
            details = rec.get("details")
            rich = details.get("richText") if isinstance(details, dict) else None
            if rich is None and isinstance(rec.get("display"), dict):
                rich = rec["display"].get("richText")
            text = rich_text_to_text(rich)
            if text.strip():
                messages.append({"role": "user", "ts": ts, "text": text, "tools": []})
            continue
        if rtype != "message":
            continue
        msg = rec.get("message") or {}
        role = msg.get("role")
        if role == "user":
            text = content_text(msg.get("content"))
            if text.strip():
                messages.append({"role": "user", "ts": ts, "text": text, "tools": []})
        elif role == "assistant":
            content = msg.get("content")
            texts: list[str] = []
            tools: list[str] = []
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    typ = block.get("type")
                    if typ == "text":
                        texts.append(str(block.get("text", "")))
                    elif typ == "toolCall":
                        tools.append(tool_summary(block))
            elif isinstance(content, str):
                texts.append(content)
            text = "\n\n".join(t for t in texts if t.strip())
            if text.strip() or tools:
                messages.append({"role": "assistant", "ts": ts, "text": text, "tools": tools})

    title = "yukaCTA research session"
    for rec in records:
        if rec.get("type") in ("title", "title_change") and rec.get("title"):
            title = rec["title"]
            break

    body: list[str] = []
    for idx, m in enumerate(messages, 1):
        role = m["role"]
        label = "用户" if role == "user" else "助手"
        text = html.escape(redact(m["text"])).replace("\n", "<br>\n")
        tools_html = ""
        if m["tools"]:
            items = "".join(
                "<li><code>" + html.escape(redact(t)) + "</code></li>" for t in m["tools"]
            )
            tools_html = (
                f"<details class='tools'><summary>工具调用 ({len(m['tools'])})</summary>"
                f"<ul>{items}</ul></details>"
            )
        body.append(
            f"<section class='msg {role}' id='m{idx}'>"
            f"<div class='meta'><span>{label}</span><time>{html.escape(str(m['ts']))}</time></div>"
            f"<div class='text'>{text}</div>{tools_html}</section>"
        )

    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ color-scheme: light dark; }}
body {{ font: 15px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif; max-width: 980px; margin: 0 auto; padding: 24px; }}
h1 {{ font-size: 1.4rem; }}
.note {{ border: 1px solid var(--border,#bbb); border-radius: 8px; padding: 10px 14px; background: rgba(127,127,127,.08); }}
.msg {{ border: 1px solid var(--border,#ccc); border-radius: 10px; padding: 12px 16px; margin: 14px 0; }}
.msg.user {{ border-left: 4px solid #3b82f6; }}
.msg.assistant {{ border-left: 4px solid #10b981; }}
.meta {{ display: flex; gap: 12px; font-size: .8rem; opacity: .65; margin-bottom: 6px; }}
.text {{ white-space: normal; word-break: break-word; }}
.tools {{ margin-top: 8px; font-size: .8rem; }}
.tools ul {{ margin: 6px 0; padding-left: 20px; }}
code {{ white-space: pre-wrap; word-break: break-word; }}
</style></head><body>
<h1>{html.escape(title)}</h1>
<p class="note">本文件由 OMP session JSONL 自动导出，包含用户与助手可见文本及折叠的工具调用摘要；思考块与工具原始输出已省略。所有 token / API key / 长十六进制密钥已在导出前脱敏（[REDACTED]）。共 {len(messages)} 条消息。</p>
{''.join(body)}
</body></html>
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    print(f"wrote {out} with {len(messages)} messages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
