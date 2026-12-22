"""Read-only in-memory numpy + per-character jieba index for VoiceModelPack policies."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from backend.adapters.embedding_provider import FastEmbedProvider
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


def _content_hash(policies: list[VoicePolicy]) -> str:
    payload = json.dumps(
        [(p.id, p.label, p.trigger_keywords, p.situation_summary) for p in policies],
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


class InMemoryVoiceModelStore:
    """Per-character semantic + lexical index for corpus-learned VoiceModelPack policies."""

    def __init__(
        self,
        *,
        assets: AssetProviderProtocol,
        embedding_provider: EmbeddingProviderProtocol | None,
        tokenizer: TokenizerProtocol,
        cache_dir: Path | None = None,
    ) -> None:
        self._assets = assets
        self._embed = embedding_provider
        self._tokenizer = tokenizer
        self._cache_dir = cache_dir
        self._packs: dict[str, VoiceModelPack] = {}
        self._policies: dict[str, list[VoicePolicy]] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._doc_tokens: dict[str, list[set[str]]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def _lock_for(self, character_id: str) -> asyncio.Lock:
        lock = self._locks.get(character_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[character_id] = lock
        return lock

    def _can_use_disk_cache(self) -> bool:
        return self._cache_dir is not None and isinstance(self._embed, FastEmbedProvider)

    def _cache_path(self, character_id: str, digest: str) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / f"voice_vec_{character_id}_{digest}.npz"

    def get_pack(self, character_id: str) -> VoiceModelPack:
        pack = self._packs.get(character_id)
        if pack is None:
            pack = self._assets.get_voice_model(character_id)
            self._packs[character_id] = pack
        return pack

    def reload_character(self, character_id: str, pack: VoiceModelPack) -> None:
        self._packs[character_id] = pack
        self._policies.pop(character_id, None)
        self._vectors.pop(character_id, None)
        self._doc_tokens.pop(character_id, None)

    def reload_all(self) -> None:
        self._packs.clear()
        self._policies.clear()
        self._vectors.clear()
        self._doc_tokens.clear()

    async def ensure_indexed(self, character_id: str) -> None:
        if character_id in self._policies:
            return
        async with self._lock_for(character_id):
            if character_id in self._policies:
                return
            pack = self.get_pack(character_id)
            active = [p for p in pack.policies if p.enabled]
            self._policies[character_id] = active
            if not active:
                self._vectors[character_id] = np.empty((0, 0), dtype=np.float32)
                self._doc_tokens[character_id] = []
                return

            token_sets: list[set[str]] = []
            for pol in active:
                doc_text = _policy_doc_text(pol)
                toks = set(
                    self._tokenizer.segment_for_fts(character_id, doc_text, filter_stopwords=True)
                )
                for kw in pol.trigger_keywords:
                    norm = kw.strip().lower()
                    if norm:
                        toks.add(norm)
                token_sets.append(toks)
            self._doc_tokens[character_id] = token_sets

            if self._embed is None:
                self._vectors[character_id] = np.empty((0, 0), dtype=np.float32)
                return

            digest = _content_hash(active)
            cache_file = self._cache_path(character_id, digest) if self._can_use_disk_cache() else None
            if cache_file is not None and cache_file.exists():
                loaded = np.load(cache_file)
                mat = np.asarray(loaded["vectors"], dtype=np.float32)
                if mat.shape[0] == len(active):
                    self._vectors[character_id] = mat
                    return

            docs = [_policy_doc_text(pol) for pol in active]
            vecs = await self._embed.embed_documents(docs)
            mat = np.asarray(vecs, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms).astype(np.float32)
            mat = (mat / norms).astype(np.float32)
            self._vectors[character_id] = mat

            if cache_file is not None and self._cache_dir is not None:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache_file, vectors=mat)

    async def search_policy_vectors(
        self,
        character_id: str,
        query_vector: list[float],
        *,
        top_k: int = 14,
    ) -> list[tuple[VoicePolicy, float]]:
        await self.ensure_indexed(character_id)
        active = self._policies.get(character_id, [])
        mat = self._vectors.get(character_id)
        if not active or mat is None or mat.size == 0 or not query_vector:
            return []
        q = np.asarray(query_vector, dtype=np.float32)
        if q.shape[0] != mat.shape[1]:
            return []
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            return []
        sims = mat @ (q / q_norm)
        k = min(top_k, len(active))
        order = np.argsort(-sims)[:k]
        return [(active[int(idx)], float(sims[int(idx)])) for idx in order]

    async def search_policy_lexical(
        self,
        character_id: str,
        query_text: str,
        *,
        top_k: int = 8,
    ) -> list[str]:
        await self.ensure_indexed(character_id)
        active = self._policies.get(character_id, [])
        doc_tokens = self._doc_tokens.get(character_id, [])
        if not active or not doc_tokens or not query_text.strip():
            return []
        q_toks = set(
            self._tokenizer.segment_for_fts(character_id, query_text, filter_stopwords=True)
        )
        q_lower = query_text.lower()
        scores: Counter[str] = Counter()
        for pol, dtoks in zip(active, doc_tokens, strict=True):
            overlap = len(q_toks.intersection(dtoks))
            kw_bonus = sum(
                3 for kw in pol.trigger_keywords if len(kw.strip()) >= 2 and kw.strip().lower() in q_lower
            )
            total = overlap + kw_bonus
            if total > 0:
                scores[pol.id] = total
        return [pid for pid, _ in scores.most_common(top_k)]
