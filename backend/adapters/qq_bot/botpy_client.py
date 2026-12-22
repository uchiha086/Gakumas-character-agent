"""Official qq-botpy WebSocket client adapter (lazy-imported to keep core tests lightweight)."""

from __future__ import annotations

import asyncio
from typing import Any

from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.session_router import QQIncomingMessage


class BotpyReplySender:
    """Sends passive text replies via official botpy API with incrementing msg_seq."""

    def __init__(self, api: Any) -> None:
        self._api = api

    async def send_reply(self, msg: QQIncomingMessage, text: str, msg_seq: int) -> None:
        if msg.channel_type == "c2c":
            await self._api.post_c2c_message(
                openid=msg.user_openid,
                msg_type=0,
                msg_id=msg.msg_id,
                msg_seq=msg_seq,
                content=text,
            )
        else:
            await self._api.post_group_message(
                group_openid=msg.group_openid,
                msg_type=0,
                msg_id=msg.msg_id,
                msg_seq=msg_seq,
                content=text,
            )


def create_botpy_client(config: QQBotConfig, bridge: QQBotBridge) -> Any:
    """Build a botpy.Client subclass listening to C2C and Group @ events."""
    try:
        import botpy  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            'qq-botpy is not installed. Run: pip install -e ".[qq]"'
        ) from exc

    intents = botpy.Intents(public_messages=True)

    class AnimeCharacterQQClient(botpy.Client):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__(intents=intents, is_sandbox=config.sandbox)
            self._sender = BotpyReplySender(self.api)
            bridge.sender = self._sender

        async def on_ready(self) -> None:
            print(f"[QQBot] WebSocket ready: {getattr(self.robot, 'name', 'robot')}")

        async def on_c2c_message_create(self, message: Any) -> None:
            author = getattr(message, "author", None)
            incoming = QQIncomingMessage(
                channel_type="c2c",
                msg_id=str(getattr(message, "id", "")),
                content=str(getattr(message, "content", "")),
                user_openid=str(getattr(author, "user_openid", "") or ""),
            )
            # Fire-and-forget task so WebSocket heartbeat is never blocked
            asyncio.create_task(bridge.handle_incoming(incoming))

        async def on_group_at_message_create(self, message: Any) -> None:
            author = getattr(message, "author", None)
            incoming = QQIncomingMessage(
                channel_type="group",
                msg_id=str(getattr(message, "id", "")),
                content=str(getattr(message, "content", "")),
                group_openid=str(getattr(message, "group_openid", "") or ""),
                member_openid=str(getattr(author, "member_openid", "") or ""),
            )
            asyncio.create_task(bridge.handle_incoming(incoming))

    return AnimeCharacterQQClient()


async def run_botpy_client(config: QQBotConfig, bridge: QQBotBridge) -> None:
    if not config.appid or not config.secret:
        raise RuntimeError(
            "QQ_BOT_APPID and QQ_BOT_SECRET must be set in .env (or use --mock)."
        )
    client = create_botpy_client(config, bridge)
    await client.start(appid=config.appid, secret=config.secret)
