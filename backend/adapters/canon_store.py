"""Read-only in-memory numpy + per-character jieba store for canon episodes (thin domain wrapper)."""

from __future__ import annotations

from pathlib import Path

from backend.adapters.inmemory_vector_store import BaseInMemoryVectorStore
from backend.engine.shared.models import CanonEpisode, CanonEpisodesPack
from backend.engine.shared.protocols import (
    AssetProviderProtocol,
    EmbeddingProviderProtocol,
    TokenizerProtocol,
)


def _episode_doc_text(ep: CanonEpisode) -> str:
    parts = [ep.title, ep.summary]
    if ep.participants:
        parts.append("人物：" + " ".join(ep.participants))
    terms = [*ep.entities, *ep.keywords]
    if terms:
        parts.append("关键词：" + " ".join(terms))
    return "。".join(p for p in parts if p)


def _episode_hash_rows(episodes: list[CanonEpisode]) -> list[object]:
    return [
        [e.id, e.title, e.summary, e.participants, e.entities, e.keywords]
        for e in episodes
    ]


class InMemoryCanonStore(BaseInMemoryVectorStore[CanonEpisode]):
    """Per-character read-only semantic + lexical index for distilled canon episodes."""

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
            namespace="canon_vec",
            pack_loader=assets.get_canon_episodes,
            pack_items=lambda pack: pack.episodes,
            doc_text=_episode_doc_text,
            extra_terms=lambda ep: [*ep.entities, *ep.keywords, *ep.participants],
            hash_rows=_episode_hash_rows,
            idf_weighted=True,
            keyword_bonus=2.0,
        )

    def reload_character(self, character_id: str, pack: CanonEpisodesPack) -> None:
        super().reload_character(character_id, pack)

    async def search_canon_vectors(
        self,
        character_id: str,
        query_vector: list[float],
        *,
        top_k: int = 20,
    ) -> list[tuple[CanonEpisode, float]]:
        return await self._search_vectors(character_id, query_vector, top_k=top_k)

    async def search_canon_lexical(
        self,
        character_id: str,
        query_text: str,
        *,
        top_k: int = 10,
    ) -> list[str]:
        return await self._search_lexical(character_id, query_text, top_k=top_k)
