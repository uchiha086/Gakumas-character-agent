"""Read-only in-memory numpy + per-character jieba store for style exemplars (thin domain wrapper)."""

from __future__ import annotations

from pathlib import Path

from backend.adapters.inmemory_vector_store import BaseInMemoryVectorStore
from backend.engine.shared.models import StyleExemplar, StyleExemplarsPack
from backend.engine.shared.protocols import (
    AssetProviderProtocol,
    EmbeddingProviderProtocol,
    TokenizerProtocol,
)


def _exemplar_doc_text(ex: StyleExemplar) -> str:
    parts = [ex.situation]
    if ex.trigger_keywords:
        parts.append("关键词：" + " ".join(ex.trigger_keywords))
    parts.append(ex.zh_exemplar.replace("\n", " "))
    return "。".join(p for p in parts if p)


def _exemplar_hash_rows(exemplars: list[StyleExemplar]) -> list[object]:
    return [
        [e.id, e.mood_gear, e.situation, e.trigger_keywords, e.zh_exemplar]
        for e in exemplars
    ]


class InMemoryStyleStore(BaseInMemoryVectorStore[StyleExemplar]):
    """Per-character read-only semantic + lexical index for dynamic style few-shot exemplars."""

    def __init__(
        self,
        *,
        assets: AssetProviderProtocol,
        embedding_provider: EmbeddingProviderProtocol | None,
        tokenizer: TokenizerProtocol,
        cache_dir: Path | None = None,
    ) -> None:
        super().__init__(
            assets=assets,
            embedding_provider=embedding_provider,
            tokenizer=tokenizer,
            cache_dir=cache_dir,
            namespace="style_vec",
            pack_loader=assets.get_style_exemplars,
            pack_items=lambda pack: pack.exemplars,
            doc_text=_exemplar_doc_text,
            extra_terms=lambda ex: list(ex.trigger_keywords),
            hash_rows=_exemplar_hash_rows,
            idf_weighted=False,
            keyword_bonus=2.0,
        )

    def reload_character(self, character_id: str, pack: StyleExemplarsPack) -> None:
        super().reload_character(character_id, pack)

    def get_pack(self, character_id: str) -> StyleExemplarsPack | None:
        pack: StyleExemplarsPack | None = self._packs.get(character_id)
        return pack

    async def search_style_vectors(
        self,
        character_id: str,
        query_vector: list[float],
        *,
        top_k: int = 20,
    ) -> list[tuple[StyleExemplar, float]]:
        return await self._search_vectors(character_id, query_vector, top_k=top_k)

    async def search_style_lexical(
        self,
        character_id: str,
        query_text: str,
        *,
        top_k: int = 10,
    ) -> list[str]:
        return await self._search_lexical(character_id, query_text, top_k=top_k)
