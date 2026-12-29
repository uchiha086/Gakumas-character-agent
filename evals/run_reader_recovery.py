"""Offline QQ incident replay. No live mode, saved credentials, production database or QQ client."""
from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.llm_router_client import MultiProviderLLMClient, ProviderEndpoint
from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.llm_provider_service import (
    LLMProviderStoredConfig,
    ProviderProfile,
    apply_stored_models,
    build_runtime_endpoints,
)
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.orchestrator import TurnOrchestrator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/reviews/reader_recovery"
PROMPT = "大家想怎么欢迎新朋友？"
TEXT = "先问问她喜欢怎么称呼吧！"
# Six incident offsets, two healthy requests and four turns without a working reader.
STEPS = [
    (0, "room"), (9, "mention"), (62, "private"), (149, "room"), (190, "mention"), (198, "private"),
    (220, "mention"), (224, "room"), (240, "private"), (250, "mention"), (260, "room"), (271, "quote"),
]


class SimulatedTransport:
    def __init__(self, opencode_only: bool = False) -> None:
        self.opencode_only = opencode_only
        self.hosts: set[str] = set()
        self.index = 0
        self.generations = 0
        self.deliveries: list[str] = []
        self.receipt = ""
        self.requests: list[str] = []

    async def send_reply(self, msg: QQIncomingMessage, text: str, msg_seq: int) -> str:
        self.deliveries.append(text)
        self.receipt = f"fake-{msg.msg_id}-{msg_seq}"
        return self.receipt

    async def handle(self, request: httpx.Request) -> httpx.Response:
        self.hosts.add(request.url.host)
        body = json.loads(request.content)
        if self.opencode_only:
            assert request.url.host == "opencode.ai" and request.url.path == "/zen/go/v1/chat/completions"
            primary = body["model"] == "deepseek-v4.1-flash-fast"
            if body.get("stream"):
                assert body["model"] == "kimi-k3.1-pro"
            elif "检索查询改写器" in body["messages"][0]["content"]:
                assert primary or body["model"] == "glm-5.3-flash"
        else:
            assert request.url.host in {"primary.invalid", "backup.invalid"}
            primary = request.url.host == "primary.invalid"
            assert body["model"] == ("deepseek-chat" if primary else "kimi-k3.1-pro")
        if body.get("stream"):
            assert not primary and body["stream_options"]["include_usage"]
            self.generations += 1
            reply = "叫她自己挑个昵称怎么样？" if self.index == 11 else TEXT
            part = json.dumps({
                "id": "fake", "model": body["model"], "object": "chat.completion.chunk", "created": 0,
                "choices": [{"delta": {"content": "[expr:happy]" + reply}, "index": 0, "finish_reason": "stop"}],
            })
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                                  text=f"data: {part}\n\ndata: [DONE]\n\n")
        if "response_format" not in body or "检索查询改写器" not in body["messages"][0]["content"]:
            return httpx.Response(503, json={"error":{"message":"simulated ancillary failure"}})
        self.requests.append("primary" if primary else "fallback")
        if primary and self.index not in {6, 7}:
            # Exercise real, cancellable wall-clock timeouts on both the group and private path.
            if self.index in {0, 2}:
                await asyncio.Event().wait()
            raise httpx.ReadTimeout("simulated outage", request=request)
        if self.index >= 8:
            return httpx.Response(503, json={"error":{"message":"simulated fallback reader failure"}})
        plan = {"intent":"chat", "participation":"react", "confidence":"high", "target":"room"}
        return httpx.Response(200, json={
            "id":"fake", "model":body["model"], "object":"chat.completion", "created":0,
            "choices":[{"index":0, "message":{"role":"assistant","content":json.dumps(plan)},
                        "finish_reason":"stop"}],
        })


async def exercise(bridge: QQBotBridge, fake: SimulatedTransport) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, (offset, kind) in enumerate(STEPS):
        fake.index = index
        fake.requests.clear()
        sent, generated = len(fake.deliveries), fake.generations
        # Only the last turn returns to a prior room and quotes the confirmed reply.
        mid = f"test-{index}"
        if kind == "private":
            msg = QQIncomingMessage(channel_type="c2c", user_openid=mid, msg_id=mid, content=PROMPT)
        elif kind == "quote":
            msg = QQIncomingMessage(channel_type="group", group_openid="test-9", member_openid="member",
                                    msg_id=mid, content="那你觉得叫什么合适？", ref_msg_idx=fake.receipt)
        else:
            msg = QQIncomingMessage(channel_type="group", group_openid=mid, member_openid="member",
                                    msg_id=mid, content=PROMPT, mentioned=kind == "mention")
        start = time.monotonic()
        with patch("backend.engine.layer1_perception.reader_resilience.monotonic",
                   new=lambda t=offset, base=start: t + time.monotonic() - base):
            await bridge.handle_incoming(msg)
            await bridge.drain_all()
        rec = bridge.telemetry.get_snapshot(limit=1)["records"][0]
        data = rec["resilience"]
        print(index+1, kind, fake.requests, data, rec["reply_sent"], flush=True)
        assert not rec["error"] and data and rec["msg_id"] == mid
        expected = "fallback" if index < 6 else "primary" if index < 8 else "degraded"
        assert data["route"] == expected and data["probe"] == (index in {3, 6})
        assert data["primary_status"] == ("open" if index in {4, 5, 11} else "ok" if index in {6, 7} else "timeout")
        assert data["fallback_status"] == ("ok" if index < 6 else "skipped" if index < 8 else "unavailable")
        assert fake.requests == (["fallback"] if index in {4, 5, 11} else ["primary"] if index in {6, 7}
                                 else ["primary", "fallback"])
        deliver = index != 10
        assert rec["reply_sent"] == deliver and fake.generations - generated == int(deliver)
        expected_text = "叫她自己挑个昵称怎么样？" if kind == "quote" else TEXT
        assert fake.deliveries[sent:] == ([expected_text] if deliver else [])
        if not deliver:
            assert rec["group_decision"]["silence_reason"] == "understanding_failed"
        rows.append(dict(offset=offset, channel=kind, sent=deliver, **data))
    return rows


async def run(opencode_only: bool = False) -> None:
    assets = FileSystemAssetProvider(ROOT)
    pipe = assets.get_config().pipeline
    pipe.web_search.enabled = False
    endpoints = {
        "deepseek": ProviderEndpoint("deepseek", "fake", "https://primary.invalid"),
        "opencode-go": ProviderEndpoint("opencode-go", "fake", "https://backup.invalid", "opencode_zen"),
    }
    apply_stored_models(pipe, LLMProviderStoredConfig(
        enabled=True, slot_mode="per_slot",
        slots={"understanding": "deepseek-chat", "dialogue_generator": "kimi-k3.1-pro"},
        slot_providers={"understanding": "deepseek", "dialogue_generator": "opencode-go"},
    ), active_provider_ids=set(endpoints))
    if opencode_only:
        stored = LLMProviderStoredConfig(opencode_only=True, providers={
            "opencode-go": ProviderProfile(
                id="opencode-go", api_key="fake", base_url="https://opencode.ai/zen/go/v1", api_format="opencode_zen",
            ),
        })
        endpoints, _ = build_runtime_endpoints(stored, env_key="", default_base_url="")
        apply_stored_models(pipe, stored, active_provider_ids=set(endpoints))
    store = SQLiteSessionStore(":memory:")
    await store.initialize()
    fake = SimulatedTransport(opencode_only)
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handle), trust_env=False) as http:
        llm = MultiProviderLLMClient(endpoints, http_client=http, max_retries=0)
        engine = TurnOrchestrator(assets=assets, store=store, llm_client=llm)
        with tempfile.TemporaryDirectory(prefix="mock-reader-") as folder:
            bridge = QQBotBridge(
                config=QQBotConfig(bindings_file="", aliases_file="", runtime_settings_file="", sticker_dir=folder,
                                   random_reply_enabled=True, vision_enabled=False, send_bubbles_separately=False),
                assets=assets, store=store, orchestrator=engine, sender=fake, rng=lambda: 0.9999,
            )
            bridge.stickers.roll = lambda: 0.9999
            try:
                async with asyncio.timeout(90):
                    rows = await exercise(bridge, fake)
            finally:
                await bridge.shutdown()
                await engine.shutdown()
                await store.close()
                await llm.close()
    OUT.mkdir(parents=True, exist_ok=True)
    if opencode_only:
        assert fake.hosts == {"opencode.ai"}
    result = dict(offline=True, simulated_replies=len(fake.deliveries), turns=rows, mock_hosts=sorted(fake.hosts))
    (OUT / ("opencode_only.json" if opencode_only else "replay.json")).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(rows)} verified, {len(fake.deliveries)} simulated deliveries, no external requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opencode-only", action="store_true")
    asyncio.run(run(parser.parse_args().opencode_only))
