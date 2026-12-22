"""Read-only in-memory numpy + per-character jieba vector/lexical store for canon episodes.

Keeps concrete numpy/filesystem/tokenizer dependencies strictly inside backend/adapters/,
leaving backend/engine/layer2_context_rag/canon_retriever.py 100% pure engine code.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from backend.adapters.embedding_provider import FastEmbedProvider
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


def _content_hash(episodes: list[CanonEpisode]) -> str:
    payload = json.dumps(
        [(e.id, e.title, e.summary, e.participants, e.entities, e.keywords) for e in episodes],
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


class InMemoryCanonStore:
    """Per-character read-only semantic + lexical index for distilled canon episodes."""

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
        self._packs: dict[str, CanonEpisodesPack] = {}
        self._episodes: dict[str, list[CanonEpisode]] = {}
        self._ep_by_id: dict[str, dict[str, CanonEpisode]] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._doc_tokens: dict[str, list[set[str]]] = {}
        self._idf: dict[str, dict[str, float]] = {}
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
        return self._cache_dir / f"canon_vec_{character_id}_{digest}.npz"

    def reload_character(self, character_id: str, pack: CanonEpisodesPack) -> None:
        self._packs[character_id] = pack
        self._episodes.pop(character_id, None)
        self._ep_by_id.pop(character_id, None)
        self._vectors.pop(character_id, None)
        self._doc_tokens.pop(character_id, None)
        self._idf.pop(character_id, None)

    def reload_all(self) -> None:
        self._packs.clear()
        self._episodes.clear()
        self._ep_by_id.clear()
        self._vectors.clear()
        self._doc_tokens.clear()
        self._idf.clear()

    async def ensure_indexed(self, character_id: str) -> None:
        if character_id in self._episodes:
            return
        async with self._lock_for(character_id):
            if character_id in self._episodes:
                return
            pack = self._packs.get(character_id)
            if pack is None:
                pack = self._assets.get_canon_episodes(character_id)
                self._packs[character_id] = pack
            active = [ep for ep in pack.episodes if ep.enabled]
            self._episodes[character_id] = active
            self._ep_by_id[character_id] = {ep.id: ep for ep in active}
            if not active:
                self._vectors[character_id] = np.empty((0, 0), dtype=np.float32)
                self._doc_tokens[character_id] = []
                return

            # Build per-character jieba token sets for lexical overlap search
            token_sets: list[set[str]] = []
            for ep in active:
                doc_text = _episode_doc_text(ep)
                toks = set(
                    self._tokenizer.segment_for_fts(character_id, doc_text, filter_stopwords=True)
                )
                for term in (*ep.entities, *ep.keywords, *ep.participants):
                    norm = term.strip().lower()
                    if norm:
                        toks.add(norm)
                token_sets.append(toks)
            self._doc_tokens[character_id] = token_sets
            df = Counter(t for tokens in token_sets for t in tokens)
            self._idf[character_id] = {
                t: math.log1p((len(active) - n + 0.5) / (n + 0.5)) for t, n in df.items()
            }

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

            docs = [_episode_doc_text(ep) for ep in active]
            vecs = await self._embed.embed_documents(docs)
            mat = np.asarray(vecs, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms).astype(np.float32)
            mat = (mat / norms).astype(np.float32)
            self._vectors[character_id] = mat

            if cache_file is not None and self._cache_dir is not None:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache_file, vectors=mat)

    async def search_canon_vectors(
        self,
        character_id: str,
        query_vector: list[float],
        *,
        top_k: int = 20,
    ) -> list[tuple[CanonEpisode, float]]:
        await self.ensure_indexed(character_id)
        active = self._episodes.get(character_id, [])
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

    async def search_canon_lexical(
        self,
        character_id: str,
        query_text: str,
        *,
        top_k: int = 10,
    ) -> list[str]:
        await self.ensure_indexed(character_id)
        active = self._episodes.get(character_id, [])
        doc_tokens = self._doc_tokens.get(character_id, [])
        if not active or not doc_tokens or not query_text.strip():
            return []
        q_toks = set(
            self._tokenizer.segment_for_fts(character_id, query_text, filter_stopwords=True)
        )
        q_lower = query_text.lower()
        idf = self._idf.get(character_id, {})
        scores: dict[str, float] = {}
        for ep, dtoks in zip(active, doc_tokens, strict=True):
            overlap = sum(idf.get(t, 1.0) for t in q_toks.intersection(dtoks))
            entity_bonus = sum(
                2 * idf.get(term.strip().lower(), 1.0)
                for term in (*ep.entities, *ep.keywords, *ep.participants)
                if len(term.strip()) >= 2 and term.strip().lower() in q_lower
            )
            total = overlap + entity_bonus
            if total > 0:
                scores[ep.id] = total
        return sorted(scores, key=lambda key: -scores[key])[:top_k]
