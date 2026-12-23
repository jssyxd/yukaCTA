"""OpenAI-compatible LLM shim backed by the local ``pi`` CLI.

We have no OpenAI key.  The machine does have a working ``pi`` CLI with
provider credentials already configured, so this module turns ``pi`` into an
LLM endpoint that AlphaGPT's proposer can call:

* :class:`PiLLMClient` — the direct API (what the mining loop uses).  It
  shells out to ``pi --print --provider <p> --model <m>`` and returns the
  assistant text.
* :func:`serve` — a tiny ``http.server`` that exposes
  ``POST /v1/chat/completions`` in the OpenAI wire format, so any OpenAI
  client (or a future AlphaGPT integration that expects ``openai``) can talk
  to ``pi`` without changing anything else.  Run it with::

      python -m alphagpt.llm_shim serve --port 8123

Both paths share the same on-disk cache (``alphagpt/cache/llm``), keyed by a
hash of the request.  A cached run is therefore reproducible and a crashed
run resumes without re-paying for the same completions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

__all__ = ["PiLLMClient", "LLMError", "serve", "DEFAULT_PROVIDER", "DEFAULT_MODEL",
           "DEFAULT_CACHE_DIR"]

DEFAULT_PROVIDER = os.environ.get("ALPHAGPT_LLM_PROVIDER", "minimax-cn")
DEFAULT_MODEL = os.environ.get("ALPHAGPT_LLM_MODEL", "MiniMax-M3.1-Flash")

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "cache" / "llm"


class LLMError(RuntimeError):
    """Raised when the LLM backend cannot produce a completion."""


@dataclass
class PiLLMClient:
    """Call the local ``pi`` CLI as an LLM.

    Parameters
    ----------
    provider, model:
        Passed to ``pi --provider`` / ``--model``.
    timeout_s:
        Hard timeout for one call.  Never wait forever on a wedged CLI.
    cache_dir:
        Where completions are cached (set to ``None`` to disable caching).
    extra_args:
        Extra CLI flags appended to every call.
    """

    provider: str = DEFAULT_PROVIDER
    model: str = DEFAULT_MODEL
    timeout_s: int = 240
    cache_dir: Path | None = DEFAULT_CACHE_DIR
    extra_args: tuple[str, ...] = ()
    binary: str = "pi"

    # -- public API ------------------------------------------------------
    def complete(self, prompt: str, system: str | None = None) -> str:
        """Return the assistant text for a single user prompt."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages)

    def chat(self, messages: Sequence[dict[str, str]]) -> str:
        """OpenAI-style ``chat(messages) -> assistant text``."""
        key = self._cache_key(messages)
        cached = self._cache_get(key)
        if cached is not None:
            return cached
        text = self._call_pi(messages)
        self._cache_put(key, text)
        return text

    # -- internals -------------------------------------------------------
    def _cache_key(self, messages: Sequence[dict[str, str]]) -> str:
        blob = json.dumps(
            {
                "provider": self.provider,
                "model": self.model,
                "messages": list(messages),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]

    def _cache_path(self, key: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return Path(self.cache_dir) / f"{key}.json"

    def _cache_get(self, key: str) -> str | None:
        p = self._cache_path(key)
        if p is None or not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))["text"]
        except Exception:
            return None

    def _cache_put(self, key: str, text: str) -> None:
        p = self._cache_path(key)
        if p is None:
            return
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                json.dumps({"text": text, "created_at": time.time()}, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _build_prompt(self, messages: Sequence[dict[str, str]]) -> str:
        """Flatten the chat into one prompt for ``pi --print``.

        ``pi`` is a coding agent with a big system prompt; we ask it to behave
        as a plain text generator and put the actual task last.
        """
        parts = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                parts.append(f"[INSTRUCTIONS]\n{content}\n[/INSTRUCTIONS]")
            else:
                parts.append(content)
        parts.append(
            "Respond with the requested content only. "
            "No preamble, no explanation, no markdown fences."
        )
        return "\n\n".join(parts)

    def _call_pi(self, messages: Sequence[dict[str, str]]) -> str:
        binary = shutil.which(self.binary) or self.binary
        cmd = [
            binary,
            "--print",
            "--provider",
            self.provider,
            "--model",
            self.model,
            "--no-session",
            "--no-tools",
            "--no-extensions",
            "--no-skills",
            "--no-prompt-templates",
            "--no-context-files",
        ]
        cmd.extend(self.extra_args)
        cmd.append(self._build_prompt(messages))
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise LLMError(f"pi timed out after {self.timeout_s}s") from exc
        except FileNotFoundError as exc:
            raise LLMError(f"pi binary not found: {self.binary}") from exc
        out = (proc.stdout or "").strip()
        if not out:
            err = (proc.stderr or "").strip()
            raise LLMError(f"pi produced no output (rc={proc.returncode}): {err[-500:]}")
        return out


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP server
# ---------------------------------------------------------------------------
def serve(host: str = "127.0.0.1", port: int = 8123, provider: str = DEFAULT_PROVIDER,
          model: str = DEFAULT_MODEL) -> None:
    """Serve ``POST /v1/chat/completions`` backed by ``pi``."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    client = PiLLMClient(provider=provider, model=model)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):  # noqa: D401 - quiet
            pass

        def do_POST(self):  # noqa: N802
            if not self.path.rstrip("/").endswith("/chat/completions"):
                self.send_error(404, "unknown endpoint")
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
                messages = payload.get("messages", [])
                text = client.chat(messages)
            except Exception as exc:
                body = json.dumps({"error": {"message": str(exc)}}).encode()
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps(
                {
                    "id": "chatcmpl-local",
                    "object": "chat.completion",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = HTTPServer((host, port), Handler)
    print(f"alphagpt llm shim listening on http://{host}:{port}/v1/chat/completions")
    print(f"  provider={provider} model={model}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AlphaGPT LLM shim (pi-backed)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="run the OpenAI-compatible HTTP server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8123)
    s.add_argument("--provider", default=DEFAULT_PROVIDER)
    s.add_argument("--model", default=DEFAULT_MODEL)
    p = sub.add_parser("ask", help="one-shot completion (for smoke tests)")
    p.add_argument("prompt")
    p.add_argument("--provider", default=DEFAULT_PROVIDER)
    p.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args(argv)
    if args.cmd == "serve":
        serve(args.host, args.port, args.provider, args.model)
        return 0
    client = PiLLMClient(provider=args.provider, model=args.model)
    print(client.complete(args.prompt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
