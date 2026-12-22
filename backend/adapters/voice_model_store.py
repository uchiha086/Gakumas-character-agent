"""Read-only in-memory numpy + per-character jieba store for VoiceModelPack policies."""

from __future__ import annotations

from pathlib import Path

from backend.adapters.inmemory_vector_store import BaseInMemoryVectorStore
from backend.engine.shared.models import VoiceModelPack, VoicePolicy
from backend.engine.shared.protocols import (
    AssetProviderProtocol,
    EmbeddingProviderProtocol,
    TokenizerProtocol,
)


def _policy_doc_text(pol: VoicePolicy) -> str:
    parts = [pol.label, pol.situation_summary]
    if pol.trigger_keywords:
        parts.append("关键词：" + " ".join(pol.trigger_keywords))
    if pol.dialogue_pairs:
        parts.append(" ".join(p.other for p in pol.dialogue_pairs[:3]))
    return "。".join(p for p in parts if p)


def _policy_hash_rows(policies: list[VoicePolicy]) -> list[object]:
    return [
        [p.id, p.label, p.trigger_keywords, p.situation_summary]
        for p in policies
    ]


class InMemoryVoiceModelStore(BaseInMemoryVectorStore[VoicePolicy]):
    """Per-character semantic + lexical index for corpus-learned VoiceModelPack policies."""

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
            namespace="voice_vec",
            pack_loader=assets.get_voice_model,
            pack_items=lambda pack: pack.policies,
            doc_text=_policy_doc_text,
            extra_terms=lambda pol: list(pol.trigger_keywords),
            hash_rows=_policy_hash_rows,
            idf_weighted=False,
            keyword_bonus=3.0,
        )

    def get_pack(self, character_id: str) -> VoiceModelPack:
        pack: VoiceModelPack = self._get_or_load_pack(character_id)
        return pack

    async def search_policy_vectors(
        self,
        character_id: str,
        query_vector: list[float],
        *,
        top_k: int = 14,
    ) -> list[tuple[VoicePolicy, float]]:
        return await self._search_vectors(character_id, query_vector, top_k=top_k)

    async def search_policy_lexical(
        self,
        character_id: str,
        query_text: str,
        *,
        top_k: int = 8,
    ) -> list[str]:
        return await self._search_lexical(character_id, query_text, top_k=top_k)
