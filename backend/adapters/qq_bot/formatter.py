"""Message formatting, tag stripping, mention removal, and segment splitting for QQ Bot."""

from __future__ import annotations

import re

_AT_TAG_RE = re.compile(r"^(?:\s*<@!?[A-Za-z0-9_]+>\s*)+")
_AT_TEXT_RE = re.compile(r"^(?:\s*@[^\s]+\s*)+")
_ANY_AT_TAG_RE = re.compile(r"<@!?[A-Za-z0-9_]+>")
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


def strip_qq_at_prefix(raw_text: str) -> str:
    """Strip leading QQ <@!id> / <@id> / @BotName prefixes from group messages."""
    cleaned = _AT_TAG_RE.sub("", raw_text)
    cleaned = _AT_TEXT_RE.sub("", cleaned)
    return cleaned.strip()


def strip_reply_mentions(text: str) -> str:
    """Deterministically strip QQ <@!id> tags anywhere and leading @name prefixes per line."""
    out = _ANY_AT_TAG_RE.sub("", text)
    out = _LINE_LEADING_AT_TEXT_RE.sub("", out)
    cleaned_lines: list[str] = []
    for line in out.split("\n"):
        collapsed = re.sub(r"[ \t]{2,}", " ", line).strip()
        cleaned_lines.append(collapsed)
    return "\n".join(cleaned_lines)


def sanitize_for_qq(text: str) -> str:
    """Strip any internal metadata, <thought>, [expr:...], or @-mentions before sending to QQ."""
    out = _THOUGHT_RE.sub("", text)
    out = _UNCLOSED_THOUGHT_RE.sub("", out)
    out = _UNTRUSTED_BLOCK_RE.sub("", out)
    out = _EXPR_TAG_RE.sub("", out)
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
                for start in range(0, len(sent_s), max_chars):
                    pieces.append(sent_s[start : start + max_chars])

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
