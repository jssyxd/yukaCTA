#!/usr/bin/env python3
"""Fetch the five public TradingView Pine scripts into local folders.

Each strategy gets its own folder under ``strategies/tradingview/`` containing
exactly one source file (``<slug>.pine``) plus ``meta.json``.  The source is
retrieved from TradingView's public Pine Facade using the script's public
identifier (``PUB;<hash>``) found in the page's embedded initial data.

Usage:
    python tools/fetch_tradingview.py
    python tools/fetch_tradingview.py --out strategies/tradingview
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO / "strategies" / "tradingview"

# (slug, URL) in the order given in the research plan.
TARGETS = [
    (
        "btc-4h-volume-breakout-momentum-atr-trail",
        "https://www.tradingview.com/script/bdncbD5T-BTC-4h-Volume-Breakout-Momentum-ATR-Trail/",
    ),
    (
        "market-regime-transition-map-strategy",
        "https://www.tradingview.com/script/sC964a3T-Market-Regime-Transition-Map-Strategy-BOSWaves-PineIndicators/",
    ),
    (
        "ag-btc-momentum-48-h1-v2",
        "https://in.tradingview.com/script/tzuBDghI-AG-BTC-Momentum-48-H1-v2/",
    ),
    (
        "crypto-momentum-rotation-strategy",
        "https://www.tradingview.com/script/lqVKZssy-Crypto-Momentum-Rotation-Strategy/",
    ),
    (
        "btc-volatility-aligned-momentum-engine",
        "https://www.tradingview.com/script/K0LVfw5K-BTC-Volatility-Aligned-Momentum-Engine/",
    ),
    # Re-screened open-source candidates supplied by the user (2026-12-22).
    (
        "bitcoin-momentum-strategy-zenandtheartoftrading",
        "https://www.tradingview.com/script/Tce7SnL7-Bitcoin-Momentum-Strategy/",
    ),
    (
        "smart-trend-candles-strategy",
        "https://www.tradingview.com/script/30IluTI7-Smart-Trend-Candles-Strategy-tradewsamet-X-PineIndicators/",
    ),
    (
        "stair-reversal-ladder-strategy",
        "https://www.tradingview.com/script/iyNAS66o-Stair-Reversal-Ladder-Strategy-BullByte-X-PineIndicators/",
    ),
    (
        "btc-mean-reversion-rsi-bollinger",
        "https://www.tradingview.com/script/95JBkzXV-BTC-Mean-Reversion-RSI-Bollinger/",
    ),
]

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15"
)
INIT_RE = re.compile(
    r'<script[^>]*type="application/prs\.init-data\+json"[^>]*>(.*?)</script>',
    re.S,
)


def get_text(url: str, *, timeout: int = 40, attempts: int = 3) -> str:
    req = Request(
        url,
        headers={
            "User-Agent": UA,
            "Origin": "https://www.tradingview.com",
            "Referer": "https://www.tradingview.com/",
            "X-Requested-With": "XMLHttpRequest",
        },
    )
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            with urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            last = exc
            if attempt + 1 < attempts:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"fetch failed for {url}: {last}")


def get_json(url: str) -> dict:
    raw = get_text(url)
    return json.loads(raw)


def parse_page(html: str) -> dict:
    """Extract the script metadata block from a TradingView publication page."""
    for match in INIT_RE.finditer(html):
        try:
            data = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            for value in data.values():
                if isinstance(value, dict) and isinstance(value.get("ssrIdeaData"), dict):
                    ssr = value["ssrIdeaData"]
                    script = ssr.get("script") or {}
                    if script.get("script_id_part"):
                        user = ssr.get("user") or {}
                        return {
                            "script_id_part": script["script_id_part"],
                            "script_type": script.get("script_type"),
                            "script": script,
                            "title": ssr.get("name"),
                            "author": user.get("username"),
                            "author_url": user.get("uri"),
                            "description": ssr.get("description") or "",
                            "script_terms": ssr.get("script_terms") or "",
                            "chart_url": ssr.get("chart_url"),
                            "created_at": ssr.get("created_at"),
                            "updated_at": ssr.get("updated_at"),
                            "language": ssr.get("language"),
                        }
    raise RuntimeError("no ssrIdeaData script block with script_id_part found")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--slugs", nargs="+", default=None,
                    help="fetch only these slugs; merge results into existing index.json")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    targets = TARGETS
    if args.slugs:
        wanted = set(args.slugs)
        targets = [(s, u) for s, u in TARGETS if s in wanted]
        missing = wanted.difference(s for s, _ in TARGETS)
        if missing:
            raise SystemExit(f"unknown slug(s): {sorted(missing)}")

    index_path = out / "index.json"
    existing: dict[str, dict] = {}
    if args.slugs and index_path.exists():
        try:
            prior = json.loads(index_path.read_text(encoding="utf-8"))
            existing = {r["slug"]: r for r in prior.get("strategies", []) if r.get("slug")}
        except (json.JSONDecodeError, OSError):
            existing = {}

    index = []
    for slug, url in targets:
        folder = out / slug
        folder.mkdir(parents=True, exist_ok=True)
        fetched_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        meta = {}
        try:
            page = get_text(url)
            meta = parse_page(page)
            script_id = meta["script_id_part"]
            facade_url = f"https://pine-facade.tradingview.com/pine-facade/get/{script_id}/last"
            payload = get_json(facade_url)
            source = payload.get("source")
            if not isinstance(source, str) or not source.strip():
                raise RuntimeError(f"empty source for {slug} ({script_id})")

            source_name = f"{slug}.pine"
            source_path = folder / source_name
            source_path.write_text(source, encoding="utf-8")

            record = {
                "slug": slug,
                "title": payload.get("scriptName") or meta.get("title"),
                "author": meta.get("author"),
                "author_url": meta.get("author_url"),
                "url": url,
                "canonical_chart_url": meta.get("chart_url"),
                "script_id_part": script_id,
                "script_type": payload.get("extra", {}).get("kind") or meta.get("script_type"),
                "source_file": source_name,
                "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
                "source_bytes": len(source.encode("utf-8")),
                "source_lines": source.count("\n") + 1,
                "script_access": payload.get("scriptAccess"),
                "last_version_maj": payload.get("lastVersionMaj"),
                "created": payload.get("created"),
                "fetched_at_utc": fetched_at,
                "license": "TradingView public script; no license field in page metadata; TradingView Terms of Use apply",
                "script_terms": meta.get("script_terms") or "",
                "description": (meta.get("description") or "")[:2000],
                "status": "fetched",
            }
            print(f"ok {slug} {source_name} {record['source_lines']} lines {record['source_sha256'][:12]}")
        except Exception as exc:  # keep going; record unavailable evidence
            record = {
                "slug": slug,
                "title": meta.get("title"),
                "author": meta.get("author"),
                "author_url": meta.get("author_url"),
                "url": url,
                "canonical_chart_url": meta.get("chart_url"),
                "script_id_part": meta.get("script_id_part"),
                "script_type": meta.get("script_type"),
                "source_file": None,
                "fetched_at_utc": fetched_at,
                "license": "TradingView public page; source not accessible without authorization",
                "script_terms": meta.get("script_terms") or "",
                "description": (meta.get("description") or "")[:2000],
                "status": "unavailable",
                "error": str(exc),
            }
            print(f"unavailable {slug}: {exc}", file=sys.stderr)
        (folder / "meta.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        index.append(record)

    if existing:
        for record in index:
            existing[record["slug"]] = record
        index = [existing[s] for s, _ in TARGETS if s in existing]
    (out / "index.json").write_text(
        json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    "strategies": index}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
