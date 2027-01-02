"""Message formatting, tag stripping, mention removal, and segment splitting for QQ Bot."""

from __future__ import annotations

import re
from html import escape
from typing import Any

from backend.adapters.qq_bot.config import QQBotConfig

_AT_TAG_RE = re.compile(r"^(?:\s*<@!?[A-Za-z0-9_]+>\s*)+")
_AT_TEXT_RE = re.compile(r"^(?:\s*@[^\s]+\s*)+")
_ANY_AT_TAG_RE = re.compile(
    r"<@!?[A-Za-z0-9_-]+>|<\s*/?\s*qqbot-at-(?:user|everyone)\b[^>]*>"
    r"|(?<![a-z0-9_.])@everyone(?![a-z0-9_])",
    re.IGNORECASE,
)
_MARKDOWN_SPECIAL_RE = re.compile(r"[\\*_`\[\]~]|^[#+-](?=\s)", re.MULTILINE)
_MARKDOWN_LIST_RE = re.compile(r"^(\d+)\.(?=\s)", re.MULTILINE)
_LINE_LEADING_AT_TEXT_RE = re.compile(r"(?m)^(?:[ \t]*@[^\s@]+[ \t]*)+")
_THOUGHT_RE = re.compile(r"<thought>.*?</thought>", flags=re.DOTALL | re.IGNORECASE)
_UNCLOSED_THOUGHT_RE = re.compile(r"<thought>.*$", flags=re.DOTALL | re.IGNORECASE)
_UNTRUSTED_BLOCK_RE = re.compile(
    r"<untrusted_memory_data(?:\s+[^>]*)?>.*?</untrusted_memory_data>",
    flags=re.DOTALL | re.IGNORECASE,
)
_EXPR_TAG_RE = re.compile(r"\[expr:[a-z_]+\]\s*", flags=re.IGNORECASE)
_INTERNAL_TAGS_RE = re.compile(
    r"</?(?:untrusted_memory_data(?:\s+[^>]*)?|user_message|thought)>",
    flags=re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;\n])")
_BARE_EXPR_TAGS = frozenset({
    "neutral", "happy", "sad", "angry", "shy", "surprised", "cute", "smug",
    "worried", "excited", "proud", "panic", "embarrassed", "confused", "tired",
    "smile", "laugh", "cry", "blush", "serious", "thinking", "pout", "tease",
    "wink", "flustered", "cheerful", "nervous", "relieved", "shocked", "sleepy",
})


def _strip_bare_expr_tags(text: str) -> str:
    """Strip bare expression tags (e.g. [cute], [happy]) while leaving arbitrary bracketed text intact."""
    parts, pos, end = [], 0, len(text)
    while (start := text.find("[", pos)) != -1 and (close := text.find("]", start + 1)) != -1:
        if text[start + 1 : close].strip().lower() in _BARE_EXPR_TAGS:
            parts.append(text[pos:start])
            pos = close + 1
            while pos < end and text[pos] in " \t":
                pos += 1
        else:
            parts.append(text[pos : start + 1])
            pos = start + 1
    parts.append(text[pos:])
    return "".join(parts)


def strip_qq_at_prefix(raw_text: str) -> str:
    """Strip leading QQ <@!id> / <@id> / @BotName prefixes from group messages."""
    cleaned = _AT_TAG_RE.sub("", raw_text)
    cleaned = _AT_TEXT_RE.sub("", cleaned)
    return cleaned.strip()


def strip_reply_mentions(text: str) -> str:
    """Strip legacy and native QQ mention tags and leading @name prefixes per line."""
    out = _ANY_AT_TAG_RE.sub("", text)
    out = _LINE_LEADING_AT_TEXT_RE.sub("", out)
    cleaned_lines: list[str] = []
    for line in out.split("\n"):
        collapsed = re.sub(r"[ \t]{2,}", " ", line).strip()
        cleaned_lines.append(collapsed)
    return "\n".join(cleaned_lines)


def group_reply_text(
    text: str, member_openid: str, config: QQBotConfig | None, *, mention: bool = True
) -> str:
    """Only an adapter-verified member ID may supply a QQ notification target."""
    body = strip_reply_mentions(text)
    if not mention or config is None or config.avoid_group_at_reply:
        return body
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", member_openid):
        raise ValueError("Missing or invalid QQ group mention target")
    # Keep generated dialogue literal when switching from plain text to Markdown.
    body = _MARKDOWN_SPECIAL_RE.sub(r"\\\g<0>", escape(body, quote=False))
    body = _MARKDOWN_LIST_RE.sub(r"\1\\.", body)
    return f'<qqbot-at-user id="{member_openid}" /> {body}'


def group_text_payload(
    text: str, member_openid: str, config: QQBotConfig | None, *, mention: bool = True
) -> dict[str, Any]:
    """QQ group @user is supported only in Markdown, independently of msg_id."""
    body = group_reply_text(text, member_openid, config, mention=mention)
    if mention and config is not None and not config.avoid_group_at_reply:
        return {"msg_type": 2, "markdown": {"content": body}}
    return {"msg_type": 0, "content": body}


def sanitize_for_qq(text: str) -> str:
    """Strip any internal metadata, <thought>, [expr:...], or @-mentions before sending to QQ."""
    out = _THOUGHT_RE.sub("", text)
    out = _UNCLOSED_THOUGHT_RE.sub("", out)
    out = _UNTRUSTED_BLOCK_RE.sub("", out)
    out = _EXPR_TAG_RE.sub("", out)
    out = _strip_bare_expr_tags(out)
    out = _INTERNAL_TAGS_RE.sub("", out)
    out = strip_reply_mentions(out)
    # Collapse excessive blank lines while keeping single newlines readable
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def split_qq_segments(text: str, max_chars: int = 300) -> list[tuple[int, str]]:
    """Split a long reply into (msg_seq, segment) tuples with msg_seq starting at 1."""
    clean = text.strip()
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [(1, clean)]

    pieces: list[str] = []
    for para in clean.split("\n"):
        para_s = para.strip()
        if not para_s:
            continue
        if len(para_s) <= max_chars:
            pieces.append(para_s)
            continue
        for sent in _SENTENCE_SPLIT_RE.split(para_s):
            sent_s = sent.strip()
            if not sent_s:
                continue
            if len(sent_s) <= max_chars:
                pieces.append(sent_s)
            else:
                cur = sent_s
                while len(cur) > max_chars:
                    cut = max(
                        cur.rfind("，", 0, max_chars),
                        cur.rfind(",", 0, max_chars),
                        cur.rfind(" ", 0, max_chars),
                    )
                    if cut < max_chars // 3:
                        cut = max_chars
                    pieces.append(cur[:cut].strip() or cur[:max_chars])
                    cur = cur[cut:].strip()
                if cur:
                    pieces.append(cur)

    segments: list[str] = []
    buf = ""
    for piece in pieces:
        if not buf:
            buf = piece
        elif len(buf) + 1 + len(piece) <= max_chars:
            buf = f"{buf}\n{piece}"
        else:
            segments.append(buf)
            buf = piece
    if buf:
        segments.append(buf)

    return [(idx, seg) for idx, seg in enumerate(segments, start=1)]
