#!/usr/bin/env python3
"""Local OpenAI-compatible load-balancing proxy for DP vLLM Thinking-Mode evaluation.

Routes requests across N local vLLM OpenAI servers (least-inflight) and enforces
official Qwen3.5-4B Thinking Mode sampling parameters on every /v1/chat/completions
request so stock lmms-eval `async_openai` works cleanly across multiple GPUs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import urllib.request
from typing import Any

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web


def wait_for_backends(backends: list[str], timeout_s: int = 1200) -> None:
    import time

    deadline = time.time() + timeout_s
    ready: set[str] = set()
    while len(ready) < len(backends):
        for ep in backends:
            if ep in ready:
                continue
            try:
                with urllib.request.urlopen(f"{ep.rstrip('/')}/models", timeout=3) as resp:
                    if resp.status == 200:
                        ready.add(ep)
                        print(f"[proxy] backend ready: {ep}", flush=True)
            except Exception:
                pass
        if len(ready) < len(backends):
            if time.time() > deadline:
                raise TimeoutError(f"vLLM backends not ready: {set(backends) - ready}")
            time.sleep(5)


class ThinkingLoadBalancer:
    def __init__(self, backends: list[str], overrides: dict[str, Any], timeout_s: int) -> None:
        self.backends = [b.rstrip("/") for b in backends]
        self.inflight = {b: 0 for b in self.backends}
        self.rr_idx = 0
        self.overrides = overrides
        self.timeout_s = timeout_s
        self.session: ClientSession | None = None

    async def start(self) -> None:
        timeout = ClientTimeout(total=self.timeout_s)
        connector = TCPConnector(limit=512)
        self.session = ClientSession(timeout=timeout, connector=connector)

    async def stop(self) -> None:
        if self.session is not None:
            await self.session.close()
            self.session = None

    def _pick_backend(self) -> str:
        min_load = min(self.inflight.values())
        candidates = [b for b in self.backends if self.inflight[b] == min_load]
        chosen = candidates[self.rr_idx % len(candidates)]
        self.rr_idx += 1
        return chosen

    async def handle_models(self, request: web.Request) -> web.Response:
        assert self.session is not None
        backend = self.backends[0]
        async with self.session.get(f"{backend}/models") as resp:
            body = await resp.read()
            return web.Response(status=resp.status, body=body, content_type=resp.content_type)

    async def handle_health(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "backends": self.backends, "inflight": self.inflight})

    async def handle_chat_completions(self, request: web.Request) -> web.Response:
        assert self.session is not None
        payload = await request.json()
        # Enforce official Thinking Mode sampling parameters regardless of task YAML defaults.
        for k, v in self.overrides.items():
            payload[k] = v
        # Remove task-level stop strings that could prematurely truncate <think>...</think>.
        payload.pop("stop", None)

        backend = self._pick_backend()
        self.inflight[backend] += 1
        try:
            async with self.session.post(f"{backend}/chat/completions", json=payload) as resp:
                body = await resp.read()
                return web.Response(status=resp.status, body=body, content_type=resp.content_type)
        finally:
            self.inflight[backend] -= 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--backends", nargs="+", required=True)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=1.5)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--timeout-s", type=int, default=1800)
    parser.add_argument("--wait-ready-s", type=int, default=1800)
    args = parser.parse_args()

    wait_for_backends(args.backends, timeout_s=args.wait_ready_s)

    overrides: dict[str, Any] = {
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "presence_penalty": args.presence_penalty,
        "repetition_penalty": args.repetition_penalty,
        "chat_template_kwargs": {"enable_thinking": bool(args.enable_thinking)},
    }
    print(f"[proxy] listening on http://{args.host}:{args.port}/v1 -> {args.backends}", flush=True)
    print(f"[proxy] enforced params: {json.dumps(overrides)}", flush=True)

    lb = ThinkingLoadBalancer(args.backends, overrides=overrides, timeout_s=args.timeout_s)
    app = web.Application(client_max_size=128 * 1024 * 1024)
    app.router.add_get("/health", lb.handle_health)
    app.router.add_get("/v1/models", lb.handle_models)
    app.router.add_post("/v1/chat/completions", lb.handle_chat_completions)

    async def on_startup(_app: web.Application) -> None:
        await lb.start()

    async def on_cleanup(_app: web.Application) -> None:
        await lb.stop()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)

    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
