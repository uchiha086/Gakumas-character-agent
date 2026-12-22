"""Read-only in-memory numpy + per-character jieba vector/lexical store for style exemplars.

Keeps concrete numpy/filesystem/tokenizer dependencies strictly inside backend/adapters/,
leaving backend/engine/layer2_context_rag/style_retriever.py 100% pure engine code.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from backend.adapters.embedding_provider import FastEmbedProvider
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


def _content_hash(exemplars: list[StyleExemplar]) -> str:
    payload = json.dumps(
        [(e.id, e.mood_gear, e.situation, e.trigger_keywords, e.zh_exemplar) for e in exemplars],
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


class InMemoryStyleStore:
    """Per-character read-only semantic + lexical index for dynamic style few-shot exemplars."""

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
        self._packs: dict[str, StyleExemplarsPack] = {}
        self._items: dict[str, list[StyleExemplar]] = {}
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
        return self._cache_dir / f"style_vec_{character_id}_{digest}.npz"

    def reload_character(self, character_id: str, pack: StyleExemplarsPack) -> None:
        self._packs[character_id] = pack
        self._items.pop(character_id, None)
        self._vectors.pop(character_id, None)
        self._doc_tokens.pop(character_id, None)

    def get_pack(self, character_id: str) -> StyleExemplarsPack | None:
        return self._packs.get(character_id)

    def reload_all(self) -> None:
        self._packs.clear()
        self._items.clear()
        self._vectors.clear()
        self._doc_tokens.clear()

    async def ensure_indexed(self, character_id: str) -> None:
        if character_id in self._items:
            return
        async with self._lock_for(character_id):
            if character_id in self._items:
                return
            pack = self._packs.get(character_id)
            if pack is None:
                pack = self._assets.get_style_exemplars(character_id)
                self._packs[character_id] = pack
            active = [ex for ex in pack.exemplars if ex.enabled]
            self._items[character_id] = active
            if not active:
                self._vectors[character_id] = np.empty((0, 0), dtype=np.float32)
                self._doc_tokens[character_id] = []
                return

            token_sets: list[set[str]] = []
            for ex in active:
                doc_text = _exemplar_doc_text(ex)
                toks = set(
                    self._tokenizer.segment_for_fts(character_id, doc_text, filter_stopwords=True)
                )
                for kw in ex.trigger_keywords:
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

            docs = [_exemplar_doc_text(ex) for ex in active]
            vecs = await self._embed.embed_documents(docs)
            mat = np.asarray(vecs, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms).astype(np.float32)
            mat = (mat / norms).astype(np.float32)
            self._vectors[character_id] = mat

            if cache_file is not None and self._cache_dir is not None:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache_file, vectors=mat)

    async def search_style_vectors(
        self,
        character_id: str,
        query_vector: list[float],
        *,
        top_k: int = 20,
    ) -> list[tuple[StyleExemplar, float]]:
        await self.ensure_indexed(character_id)
        active = self._items.get(character_id, [])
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

    async def search_style_lexical(
        self,
        character_id: str,
        query_text: str,
        *,
        top_k: int = 10,
    ) -> list[str]:
        await self.ensure_indexed(character_id)
        active = self._items.get(character_id, [])
        doc_tokens = self._doc_tokens.get(character_id, [])
        if not active or not doc_tokens or not query_text.strip():
            return []
        q_toks = set(
            self._tokenizer.segment_for_fts(character_id, query_text, filter_stopwords=True)
        )
        q_lower = query_text.lower()
        scores: Counter[str] = Counter()
        for ex, dtoks in zip(active, doc_tokens, strict=True):
            overlap = len(q_toks.intersection(dtoks))
            kw_bonus = sum(
                2 for kw in ex.trigger_keywords if len(kw.strip()) >= 2 and kw.strip().lower() in q_lower
            )
            total = overlap + kw_bonus
            if total > 0:
                scores[ex.id] = total
        return [eid for eid, _ in scores.most_common(top_k)]
