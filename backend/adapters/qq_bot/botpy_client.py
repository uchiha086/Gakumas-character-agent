"""Official qq-botpy WebSocket client adapter (lazy-imported to keep core tests lightweight)."""

from __future__ import annotations

import asyncio
import re
from collections import OrderedDict
from typing import Any

from backend.adapters.qq_bot.bridge import QQBotBridge
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.formatter import group_text_payload
from backend.adapters.qq_bot.session_router import QQIncomingMessage, QQMention
from backend.adapters.qq_bot.sticker_transport import (
    QQStickerTransport,
    message_id,
    rejected,
    response_fields,
)

_LEADING_AT_RE = re.compile(r"^(?:<@!?\w+>|@\S+)")
_RAW_GROUP_PAYLOADS: OrderedDict[str, dict[str, Any]] = OrderedDict()
_RAW_PAYLOAD_CACHE_MAX = 512


def _cache_raw_group_payload(payload: dict[str, Any]) -> None:
    d = payload.get("d")
    if not isinstance(d, dict):
        return
    msg_id = str(d.get("id") or "").strip()
    if not msg_id:
        return
    _RAW_GROUP_PAYLOADS[msg_id] = d
    _RAW_GROUP_PAYLOADS.move_to_end(msg_id)
    while len(_RAW_GROUP_PAYLOADS) > _RAW_PAYLOAD_CACHE_MAX:
        _RAW_GROUP_PAYLOADS.popitem(last=False)


def _extract_raw_mentions(raw_payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(raw_payload, dict):
        return []
    raw_list = raw_payload.get("mentions")
    if not isinstance(raw_list, list):
        return []
    return [dict(item) for item in raw_list if isinstance(item, dict)]


def _raw_dict_list(raw_payload: dict[str, Any] | None, key: str) -> list[dict[str, Any]]:
    if not isinstance(raw_payload, dict):
        return []
    raw_list = raw_payload.get(key)
    if not isinstance(raw_list, list):
        return []
    return [dict(item) for item in raw_list if isinstance(item, dict)]


def _raw_dict(raw_payload: dict[str, Any] | None, key: str) -> dict[str, Any]:
    if not isinstance(raw_payload, dict):
        return {}
    val = raw_payload.get(key)
    return dict(val) if isinstance(val, dict) else {}


def _scene_idx(payload: dict[str, Any] | None, key: str) -> str:
    if not isinstance(payload, dict):
        return ""
    ext = _raw_dict(payload, "message_scene").get("ext")
    if isinstance(ext, list):
        for item in ext:
            if isinstance(item, str) and item.startswith(key + "="):
                return item.split("=", 1)[1].strip()
            if isinstance(item, dict) and item.get(key):
                return str(item[key]).strip()
    return str(payload.get(key) or "").strip()


def _raw_msg_idx(raw_payload: dict[str, Any] | None) -> str:
    return _scene_idx(raw_payload, "msg_idx")


def _raw_ref_msg_idx(raw_payload: dict[str, Any] | None) -> str:
    return _scene_idx(raw_payload, "ref_msg_idx") or str(
        _raw_dict(raw_payload, "message_reference").get("message_id") or ""
    ).strip()


def _author_is_bot(raw_payload: dict[str, Any] | None, author: Any) -> bool:
    raw = _raw_dict(raw_payload, "author")
    return any(raw.get(k) or getattr(author, k, False) for k in ("bot", "is_bot"))


def _raw_sender_name(raw_payload: dict[str, Any] | None) -> str:
    author = _raw_dict(raw_payload, "author")
    return str(
        author.get("member_nickname") or author.get("username") or author.get("nickname") or ""
    ).strip()


def _obj_attachments_fallback(message: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for att in getattr(message, "attachments", None) or []:
        if isinstance(att, dict):
            out.append(dict(att))
        else:
            d = {
                k: getattr(att, k)
                for k in ("content_type", "filename", "width", "height", "size", "url", "sub_type")
                if getattr(att, k, None) is not None
            }
            if d:
                out.append(d)
    return out


def extract_botpy_mentions(
    message: Any, raw_payload: dict[str, Any] | None = None
) -> list[QQMention]:
    """Extract QQ mentions, preferring raw WS payload d.mentions over botpy's lossy _User."""
    raw_mentions: Any = None
    if isinstance(raw_payload, dict):
        candidate = raw_payload.get("mentions")
        if isinstance(candidate, list) and candidate:
            raw_mentions = candidate
    if raw_mentions is None:
        raw_mentions = getattr(message, "mentions", None)
    if not raw_mentions:
        return []
    result: list[QQMention] = []
    for item in raw_mentions:
        is_you: bool | None = None
        if isinstance(item, dict):
            openid = str(
                item.get("id")
                or item.get("member_openid")
                or item.get("user_openid")
                or item.get("union_openid")
                or item.get("openid")
                or ""
            ).strip()
            name = str(item.get("username") or item.get("nick") or item.get("name") or "").strip()
            is_bot = bool(item.get("bot") if "bot" in item else item.get("is_bot", False))
            if "is_you" in item:
                is_you = item["is_you"] is True and item.get("bot") is True
        else:
            openid = str(
                getattr(item, "id", None)
                or getattr(item, "member_openid", None)
                or getattr(item, "user_openid", None)
                or getattr(item, "union_openid", None)
                or getattr(item, "openid", None)
                or ""
            ).strip()
            name = str(
                getattr(item, "username", None)
                or getattr(item, "nick", None)
                or getattr(item, "name", None)
                or ""
            ).strip()
            is_bot = bool(
                getattr(item, "bot", None)
                if hasattr(item, "bot")
                else getattr(item, "is_bot", False)
            )
        if openid or name:
            result.append(QQMention(openid=openid, name=name, is_bot=is_bot, is_you=is_you))
    return result


def group_content_mentions_bot(
    content: str,
    bot_id: str,
    bot_name: str,
    mentions: list[QQMention] | None = None,
) -> bool:
    """Detect @-bot mentions in full-reception GROUP_MESSAGE_CREATE content.

    When structured ``mentions`` are present, only treat the message as mentioning
    us if one entry matches QQ's self flag or our identity (never mistake @someone_else
    for @bot). When ``mentions`` are absent, match explicit bot markup/@name when
    bot identity is known; only fall back to ``_LEADING_AT_RE`` if both are empty.
    """
    if mentions:
        return any(m.matches_self(bot_id, bot_name) for m in mentions)
    text = content.strip()
    if bot_id and re.search(rf"<@!?{re.escape(bot_id)}>", text):
        return True
    if bot_name and re.search(rf"@{re.escape(bot_name)}(?:\s|$)", text):
        return True
    if bot_id or bot_name:
        return False
    return bool(_LEADING_AT_RE.match(text))


class BotpyReplySender:
    """Send passive replies, applying the live mention switch to each group message."""

    def __init__(self, api: Any, config: QQBotConfig | None = None) -> None:
        self._api = api
        self._config = config
        self.stickers = QQStickerTransport(api, config=config)

    async def send_reply(self, msg: QQIncomingMessage, text: str, msg_seq: int) -> str | None:
        if msg.channel_type == "c2c":
            result = await self._api.post_c2c_message(
                openid=msg.user_openid,
                msg_type=0,
                msg_id=msg.msg_id,
                msg_seq=msg_seq,
                content=text,
            )
            return require_receipt(result, "c2c")
        result = await self._api.post_group_message(
            group_openid=msg.group_openid,
            msg_id=msg.msg_id,
            msg_seq=msg_seq,
            **group_text_payload(
                text, msg.reply_mention_openid, self._config, mention=msg.group_reply_mention
            ),
        )
        return require_receipt(result, "group")


def require_receipt(result: object, channel: str) -> str:
    fields = response_fields(result)
    if rejected(fields):
        from backend.adapters.qq_bot.bridge_delivery import PlatformRejected
        raise PlatformRejected(f"{channel} send rejected")
    if value := message_id(fields):
        return value
    raise RuntimeError(f"{channel} send unconfirmed")


def create_botpy_client(config: QQBotConfig, bridge: QQBotBridge) -> Any:
    """Build a botpy.Client subclass listening to C2C and Group @ events."""
    try:
        import botpy  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            'qq-botpy is not installed. Run: pip install -e ".[qq]"'
        ) from exc

    intents = botpy.Intents(public_messages=True)

    # Hook BOTH group parsers so we capture raw payload["d"] (botpy's GroupMessage._User
    # strips id/username/bot from mentions!) and handle non-@ GROUP_MESSAGE_CREATE.
    import botpy.connection as _botpy_connection

    def _parse_group_message_create(self: Any, payload: dict) -> None:
        _cache_raw_group_payload(payload)
        _message = _botpy_connection.GroupMessage(
            self.api, payload.get("id", None), payload.get("d", {})
        )
        self._dispatch("group_message_create", _message)

    def _parse_group_at_message_create(self: Any, payload: dict) -> None:
        _cache_raw_group_payload(payload)
        _message = _botpy_connection.GroupMessage(
            self.api, payload.get("id", None), payload.get("d", {})
        )
        self._dispatch("group_at_message_create", _message)

    _botpy_connection.ConnectionState.parse_group_message_create = (  # type: ignore[attr-defined]
        _parse_group_message_create
    )
    _botpy_connection.ConnectionState.parse_group_at_message_create = (  # type: ignore[method-assign]
        _parse_group_at_message_create
    )

    def _parse_c2c_message_create(self: Any, payload: dict) -> None:
        _cache_raw_group_payload(payload)
        _message = _botpy_connection.C2CMessage(
            self.api, payload.get("id", None), payload.get("d", {})
        )
        self._dispatch("c2c_message_create", _message)

    _botpy_connection.ConnectionState.parse_c2c_message_create = (  # type: ignore[attr-defined]
        _parse_c2c_message_create
    )

    class AnimeCharacterQQClient(botpy.Client):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__(intents=intents, is_sandbox=config.sandbox)
            self._sender = BotpyReplySender(self.api, config=config)
            self._seen_group_msgs: OrderedDict[str, None] = OrderedDict()
            bridge.sender = self._sender

        async def on_ready(self) -> None:
            robot = getattr(self, "robot", None)
            bot_id = str(getattr(robot, "id", "") or "")
            bot_name = str(getattr(robot, "name", "") or "")
            bridge.set_bot_identity(bot_id=bot_id, bot_name=bot_name)
            print(f"[QQBot] WebSocket ready: {bot_name or 'robot'} (id={bot_id or '-'})")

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
            robot = getattr(self, "robot", None)
            if robot is not None and not bridge._self_bot_id:
                bridge.set_bot_identity(
                    bot_id=str(getattr(robot, "id", "") or ""),
                    bot_name=str(getattr(robot, "name", "") or ""),
                )
            author = getattr(message, "author", None)
            raw_d = _RAW_GROUP_PAYLOADS.get(msg_id)
            incoming = QQIncomingMessage(
                channel_type="group",
                msg_id=msg_id,
                content=str(getattr(message, "content", "") or ""),
                group_openid=str(getattr(message, "group_openid", "") or ""),
                member_openid=str(getattr(author, "member_openid", "") or ""),
                author_is_bot=_author_is_bot(raw_d, author),
                mentioned=mentioned,
                mentions=extract_botpy_mentions(message, raw_payload=raw_d),
                raw_mentions=_extract_raw_mentions(raw_d),
                attachments=_raw_dict_list(raw_d, "attachments") or _obj_attachments_fallback(message),
                msg_elements=_raw_dict_list(raw_d, "msg_elements"),
                message_type=int(raw_d.get("message_type") or 0) if isinstance(raw_d, dict) else 0,
                ark_data=_raw_dict(raw_d, "ark_data"),
                msg_idx=_raw_msg_idx(raw_d),
                ref_msg_idx=_raw_ref_msg_idx(raw_d),
                sender_name=_raw_sender_name(raw_d),
            )
            # Fire-and-forget task so WebSocket heartbeat is never blocked
            asyncio.create_task(bridge.handle_incoming(incoming))

        async def on_group_message_create(self, message: Any) -> None:
            # Full-reception mode: the platform may deliver @-bot messages only as
            # GROUP_MESSAGE_CREATE. Forward everything; the bridge replies only to
            # mentions and keeps plain chatter as group context history.
            content = str(getattr(message, "content", "") or "")
            msg_id = str(getattr(message, "id", "") or "")
            raw_d = _RAW_GROUP_PAYLOADS.get(msg_id)
            parsed_mentions = extract_botpy_mentions(message, raw_payload=raw_d)
            robot = getattr(self, "robot", None)
            bot_id = str(getattr(robot, "id", "") or "")
            bot_name = str(getattr(robot, "name", "") or "")
            mentioned = group_content_mentions_bot(
                content, bot_id, bot_name, mentions=parsed_mentions
            )
            await self._forward_group_message(message, mentioned=mentioned)

        async def on_c2c_message_create(self, message: Any) -> None:
            author = getattr(message, "author", None)
            msg_id = str(getattr(message, "id", ""))
            raw_d = _RAW_GROUP_PAYLOADS.get(msg_id)
            incoming = QQIncomingMessage(
                channel_type="c2c",
                msg_id=msg_id,
                content=str(getattr(message, "content", "")),
                user_openid=str(getattr(author, "user_openid", "") or ""),
                author_is_bot=_author_is_bot(raw_d, author),
                attachments=_raw_dict_list(raw_d, "attachments") or _obj_attachments_fallback(message),
                msg_elements=_raw_dict_list(raw_d, "msg_elements"),
                message_type=int(raw_d.get("message_type") or 0) if isinstance(raw_d, dict) else 0,
                ark_data=_raw_dict(raw_d, "ark_data"),
                msg_idx=_raw_msg_idx(raw_d),
                ref_msg_idx=_raw_ref_msg_idx(raw_d),
                sender_name=_raw_sender_name(raw_d),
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
