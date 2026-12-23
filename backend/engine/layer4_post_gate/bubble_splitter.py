"""Layer 4 pure-engine multi-bubble reply splitter with human-like typing delays."""

from __future__ import annotations

import re

from backend.engine.shared.config import OutputBubblesConfig
from backend.engine.shared.models import OutputBubble, StreamEvent


class BubbleStream:
    """Append-only display segments. Once a bubble ends it is never repartitioned."""

    def __init__(self, config: OutputBubblesConfig) -> None:
        self.config = config
        self.parts: list[str] = []
        self._ended = False

    def feed(self, delta: str) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        for section in re.findall(r"[^\n。！？!?]+|[\n。！？!?]", delta):
            if section == "\n" and self.config.enabled and len(self.parts) < self.config.max_bubbles:
                events.extend(self.finish())
                continue
            if not self.parts or self._ended:
                if not section.strip():
                    continue
                self.parts.append("")
                self._ended = False
            self.parts[-1] += section
            events.append(StreamEvent(event="bubble_chunk", data={
                "index": len(self.parts) - 1, "delta": section,
            }))
            if (self.config.enabled and len(self.parts) < self.config.max_bubbles
                    and len(self.parts[-1]) >= self.config.min_split_chars
                    and section in "。！？!?"):
                events.extend(self.finish())
        return events

    def finish(self) -> list[StreamEvent]:
        if self._ended or not self.parts:
            return []
        self._ended = True
        return [StreamEvent(event="bubble_end", data={"index": len(self.parts) - 1})]

    def replace(self, text: str) -> None:
        self.parts = [text] if text else []
        self._ended = False

    def items(self) -> list[OutputBubble]:
        bubbles: list[OutputBubble] = []
        for idx, part in enumerate(self.parts):
            delay_ms = 0
            if idx > 0 and self.config.enabled and self.config.max_bubbles > 1:
                delay_ms = min(
                    self.config.max_delay_ms,
                    self.config.base_delay_ms + len(part) * self.config.per_char_delay_ms,
                )
            bubbles.append(OutputBubble(text=part, delay_ms=delay_ms))
        return bubbles

_SENTENCE_END_RE = re.compile(r"(……|[！？。～~♪]+)")
_END_PUNCT_RE = re.compile(r"(?:[！？。～~♪,，]|……)$")
_MIN_BUBBLE_CHARS = 6


def _split_sentences(text: str) -> list[str]:
    parts: list[str] = []
    start = 0
    for m in _SENTENCE_END_RE.finditer(text):
        end = m.end()
        seg = text[start:end].strip()
        if seg:
            parts.append(seg)
        start = end
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _join_pair(left: str, right: str) -> str:
    if not left:
        return right
    if not right:
        return left
    if _END_PUNCT_RE.search(left):
        return f"{left}{right}"
    return f"{left}，{right}"


def _merge_overflow(parts: list[str], max_bubbles: int) -> list[str]:
    cleaned = [p.strip() for p in parts if p.strip()]
    if not cleaned:
        return []
    while len(cleaned) > max_bubbles:
        # Iteratively merge the shortest adjacent pair to keep bubbles balanced
        best_idx = min(
            range(len(cleaned) - 1),
            key=lambda i: len(cleaned[i]) + len(cleaned[i + 1]),
        )
        merged = _join_pair(cleaned[best_idx], cleaned[best_idx + 1])
        cleaned[best_idx : best_idx + 2] = [merged]
    return cleaned


def _merge_tiny_fragments(parts: list[str]) -> list[str]:
    merged: list[str] = []
    for part in parts:
        p = part.strip()
        if not p:
            continue
        if merged and len(p) < _MIN_BUBBLE_CHARS:
            merged[-1] = _join_pair(merged[-1], p)
        elif merged and len(merged[-1]) < _MIN_BUBBLE_CHARS:
            merged[-1] = _join_pair(merged[-1], p)
        else:
            merged.append(p)
    return merged


def split_reply_bubbles(text: str, config: OutputBubblesConfig) -> list[OutputBubble]:
    """Split a validated reply into 1..max_bubbles short chat bubbles with typing delays."""
    clean = text.strip()
    if not clean:
        return []
    if not config.enabled or config.max_bubbles <= 1:
        return [OutputBubble(text=clean, delay_ms=0)]

    # 1. Prefer explicit newline splits written by the model (natural short bursts)
    raw_lines = [ln.strip() for ln in re.split(r"\n+", clean) if ln.strip()]
    parts: list[str]
    if len(raw_lines) >= 2:
        parts = _merge_overflow(raw_lines, config.max_bubbles)
    elif len(clean) >= config.min_split_chars:
        # 2. Gentle boundary split for single-line long replies
        rough = _split_sentences(clean)
        rough = _merge_tiny_fragments(rough)
        parts = _merge_overflow(rough, config.max_bubbles) if len(rough) >= 2 else [clean]
    else:
        parts = [clean]

    bubbles: list[OutputBubble] = []
    for idx, part in enumerate(parts):
        if idx == 0:
            delay_ms = 0
        else:
            delay_ms = min(
                config.max_delay_ms,
                config.base_delay_ms + len(part) * config.per_char_delay_ms,
            )
        bubbles.append(OutputBubble(text=part, delay_ms=delay_ms))
    return bubbles
