"""Official qq-botpy WebSocket client adapter (lazy-imported to keep core tests lightweight)."""

from __future__ import annotations

import asyncio
import re
from collections import OrderedDict
from typing import Any

from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.session_router import QQIncomingMessage

_LEADING_AT_RE = re.compile(r"^(?:<@!?\w+>|@\S+)")


def group_content_mentions_bot(content: str, bot_id: str, bot_name: str) -> bool:
    """Detect @-bot mentions in full-reception GROUP_MESSAGE_CREATE content.

    Exact bot markup / @name matches win; a leading @ placeholder or @name whose
    target cannot be verified is also treated as a mention so @-replies keep
    working across client markup variants (plain group chatter stays ignored).
    """
    text = content.strip()
    if bot_id and re.search(rf"<@!?{re.escape(bot_id)}>", text):
        return True
    if bot_name and text.startswith(f"@{bot_name}"):
        return True
    return bool(_LEADING_AT_RE.match(text))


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

    # botpy's ConnectionState ships no parser for non-@ GROUP_MESSAGE_CREATE, so every
    # plain group message logs "_parser unknown event group_message_create". Register a
    # passthrough parser (mirroring parse_group_at_message_create) so the event reaches
    # our explicit ignore handler instead of spamming ERROR logs.
    import botpy.connection as _botpy_connection

    if not hasattr(_botpy_connection.ConnectionState, "parse_group_message_create"):

        def _parse_group_message_create(self: Any, payload: dict) -> None:
            _message = _botpy_connection.GroupMessage(
                self.api, payload.get("id", None), payload.get("d", {})
            )
            self._dispatch("group_message_create", _message)

        _botpy_connection.ConnectionState.parse_group_message_create = (  # type: ignore[attr-defined]
            _parse_group_message_create
        )

    class AnimeCharacterQQClient(botpy.Client):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__(intents=intents, is_sandbox=config.sandbox)
            self._sender = BotpyReplySender(self.api)
            self._seen_group_msgs: OrderedDict[str, None] = OrderedDict()
            bridge.sender = self._sender

        async def on_ready(self) -> None:
            print(f"[QQBot] WebSocket ready: {getattr(self.robot, 'name', 'robot')}")

        def _seen_group_msg(self, msg_id: str) -> bool:
            """Dedupe in case the platform emits both at- and full- group events."""
            if not msg_id:
                return False
            if msg_id in self._seen_group_msgs:
                return True
            self._seen_group_msgs[msg_id] = None
            if len(self._seen_group_msgs) > 512:
                self._seen_group_msgs.popitem(last=False)
            return False

        async def _forward_group_message(self, message: Any, *, mentioned: bool = True) -> None:
            msg_id = str(getattr(message, "id", "") or "")
            if self._seen_group_msg(msg_id):
                return
            author = getattr(message, "author", None)
            incoming = QQIncomingMessage(
                channel_type="group",
                msg_id=msg_id,
                content=str(getattr(message, "content", "") or ""),
                group_openid=str(getattr(message, "group_openid", "") or ""),
                member_openid=str(getattr(author, "member_openid", "") or ""),
                mentioned=mentioned,
            )
            # Fire-and-forget task so WebSocket heartbeat is never blocked
            asyncio.create_task(bridge.handle_incoming(incoming))

        async def on_group_message_create(self, message: Any) -> None:
            # Full-reception mode: the platform may deliver @-bot messages only as
            # GROUP_MESSAGE_CREATE. Forward everything; the bridge replies only to
            # mentions and keeps plain chatter as group context history.
            content = str(getattr(message, "content", "") or "")
            robot = getattr(self, "robot", None)
            bot_id = str(getattr(robot, "id", "") or "")
            bot_name = str(getattr(robot, "name", "") or "")
            mentioned = group_content_mentions_bot(content, bot_id, bot_name)
            await self._forward_group_message(message, mentioned=mentioned)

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
            await self._forward_group_message(message)

    return AnimeCharacterQQClient()


async def run_botpy_client(config: QQBotConfig, bridge: QQBotBridge) -> None:
    if not config.appid or not config.secret:
        raise RuntimeError(
            "QQ_BOT_APPID and QQ_BOT_SECRET must be set in .env (or use --mock)."
        )
    client = create_botpy_client(config, bridge)
    await client.start(appid=config.appid, secret=config.secret)
