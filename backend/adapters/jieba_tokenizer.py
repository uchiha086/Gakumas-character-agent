"""Per-character isolated jieba.Tokenizer() adapter with Chinese stopword filtering."""

from __future__ import annotations

import re
from typing import Any

import jieba

_PUNCT_RE = re.compile(r"^[\s\W_]+$")

# High-frequency Chinese stopwords filtered on FTS5 query side (Phase 0A Spike finding)
CHINESE_STOPWORDS: frozenset[str] = frozenset(
    {
        "的", "了", "吗", "呢", "啊", "呀", "吧", "哦", "嗯", "哈", "哈哈", "嘿", "呵呵",
        "你", "我", "他", "她", "它", "你们", "我们", "他们", "咱", "您",
        "在", "是", "有", "就", "都", "也", "很", "还", "又", "只", "才", "把", "被", "给", "和", "跟",
        "那", "这", "那个", "这个", "什么", "怎么", "哪", "哪里", "谁", "为", "干嘛", "好吧",
        "真的", "真的假", "假的", "听", "说", "来", "去", "到", "上", "下", "过", "着", "不", "没", "别",
        "干嘛呢", "好", "啦", "嘛", "哇", "喂", "哎",
    }
)


class PerCharacterJiebaTokenizer:
    """Maintains strictly isolated jieba.Tokenizer() instances per character ID."""

    def __init__(self) -> None:
        self._tokenizers: dict[str, Any] = {}

    def _get_or_create(self, character_id: str) -> Any:
        tok = self._tokenizers.get(character_id)
        if tok is None:
            tok = jieba.Tokenizer()
            tok.initialize()
            self._tokenizers[character_id] = tok
        return tok

    def load_character_terms(self, character_id: str, terms: list[str]) -> None:
        """Rebuild character-isolated tokenizer with fresh Lorebook bilingual terms."""
        tok = jieba.Tokenizer()
        tok.initialize()
        for raw in terms:
            term = raw.strip()
            if term and len(term) >= 2:
                tok.add_word(term)
        self._tokenizers[character_id] = tok

    def segment_for_fts(
        self, character_id: str, text: str, *, filter_stopwords: bool = False
    ) -> list[str]:
        tok = self._get_or_create(character_id)
        tokens: list[str] = []
        seen: set[str] = set()
        for piece in tok.cut_for_search(text):
            cleaned = piece.strip().lower()
            if not cleaned or _PUNCT_RE.match(cleaned):
                continue
            if filter_stopwords and cleaned in CHINESE_STOPWORDS:
                continue
            if cleaned not in seen:
                seen.add(cleaned)
                tokens.append(cleaned)
        return tokens
