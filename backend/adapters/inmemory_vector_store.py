"""Shared per-character read-only in-memory vector + lexical index base (adapters layer).

Concrete numpy / filesystem / tokenizer / FastEmbed dependencies stay strictly here in adapters,
leaving pure engine retrievers protocol-only.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from backend.adapters.embedding_provider import FastEmbedProvider
from backend.engine.shared.protocols import (
    AssetProviderProtocol,
    EmbeddingProviderProtocol,
    TokenizerProtocol,
)


class _HasIdAndEnabled(Protocol):
    id: str
    enabled: bool




def stable_content_hash(rows: list[Any]) -> str:
    payload = json.dumps(rows, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


class BaseInMemoryVectorStore[T: _HasIdAndEnabled]:
    """Reusable numpy cosine + jieba lexical overlap index parameterized per domain."""

    def __init__(
        self,
        *,
        assets: AssetProviderProtocol,
        embedding_provider: EmbeddingProviderProtocol | None,
        tokenizer: TokenizerProtocol,
        cache_dir: Path | None = None,
        namespace: str,
        pack_loader: Callable[[str], Any],
        pack_items: Callable[[Any], list[T]],
        doc_text: Callable[[T], str],
        extra_terms: Callable[[T], list[str]],
        hash_rows: Callable[[list[T]], list[Any]],
        idf_weighted: bool = False,
        keyword_bonus: float = 2.0,
    ) -> None:
        self._assets = assets
        self._embed = embedding_provider
        self._tokenizer = tokenizer
        self._cache_dir = cache_dir
        self._namespace = namespace
        self._pack_loader = pack_loader
        self._pack_items = pack_items
        self._doc_text = doc_text
        self._extra_terms = extra_terms
        self._hash_rows = hash_rows
        self._idf_weighted = idf_weighted
        self._keyword_bonus = keyword_bonus
        self._packs: dict[str, Any] = {}
        self._items: dict[str, list[T]] = {}
        self._vectors: dict[str, np.ndarray[Any, Any]] = {}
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
        return self._cache_dir / f"{self._namespace}_{character_id}_{digest}.npz"

    def _clear_index(self, character_id: str) -> None:
        self._items.pop(character_id, None)
        self._vectors.pop(character_id, None)
        self._doc_tokens.pop(character_id, None)
        self._idf.pop(character_id, None)

    def reload_character(self, character_id: str, pack: Any) -> None:
        self._packs[character_id] = pack
        self._clear_index(character_id)

    def reload_all(self) -> None:
        self._packs.clear()
        self._items.clear()
        self._vectors.clear()
        self._doc_tokens.clear()
        self._idf.clear()

    def _get_or_load_pack(self, character_id: str) -> Any:
        pack = self._packs.get(character_id)
        if pack is None:
            pack = self._pack_loader(character_id)
            self._packs[character_id] = pack
        return pack

    async def ensure_indexed(self, character_id: str) -> None:
        if character_id in self._items:
            return
        async with self._lock_for(character_id):
            if character_id in self._items:
                return
            pack = self._get_or_load_pack(character_id)
            active = [it for it in self._pack_items(pack) if it.enabled]
            if not active:
                self._doc_tokens[character_id] = []
                self._idf.pop(character_id, None)
                self._vectors[character_id] = np.empty((0, 0), dtype=np.float32)
                self._items[character_id] = active
                return

            token_sets: list[set[str]] = []
            for item in active:
                doc_text = self._doc_text(item)
                toks = set(
                    self._tokenizer.segment_for_fts(character_id, doc_text, filter_stopwords=True)
                )
                for term in self._extra_terms(item):
                    norm = term.strip().lower()
                    if norm:
                        toks.add(norm)
                token_sets.append(toks)
            idf_map: dict[str, float] | None = None
            if self._idf_weighted:
                df = Counter(t for tokens in token_sets for t in tokens)
                idf_map = {
                    t: math.log1p((len(active) - n + 0.5) / (n + 0.5)) for t, n in df.items()
                }

            mat: np.ndarray[Any, Any]
            if self._embed is None:
                mat = np.empty((0, 0), dtype=np.float32)
            else:
                digest = stable_content_hash(self._hash_rows(active))
                cache_file = self._cache_path(character_id, digest) if self._can_use_disk_cache() else None
                cached_mat: np.ndarray[Any, Any] | None = None
                if cache_file is not None and cache_file.exists():
                    with np.load(cache_file) as loaded:
                        candidate = np.asarray(loaded["vectors"], dtype=np.float32)
                    if candidate.shape[0] == len(active):
                        cached_mat = candidate
                if cached_mat is not None:
                    mat = cached_mat
                else:
                    docs = [self._doc_text(item) for item in active]
                    vecs = await self._embed.embed_documents(docs)
                    mat = np.asarray(vecs, dtype=np.float32)
                    norms = np.linalg.norm(mat, axis=1, keepdims=True)
                    norms = np.where(norms == 0.0, 1.0, norms).astype(np.float32)
                    mat = (mat / norms).astype(np.float32)
                    if cache_file is not None and self._cache_dir is not None:
                        self._cache_dir.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(cache_file, vectors=mat)

            self._doc_tokens[character_id] = token_sets
            if idf_map is not None:
                self._idf[character_id] = idf_map
            else:
                self._idf.pop(character_id, None)
            self._vectors[character_id] = mat
            # Publish _items last so concurrent readers never observe an unindexed entry.
            self._items[character_id] = active

    async def _search_vectors(
        self, character_id: str, query_vector: list[float], *, top_k: int
    ) -> list[tuple[T, float]]:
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

    async def _search_lexical(
        self, character_id: str, query_text: str, *, top_k: int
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
        idf = self._idf.get(character_id, {})
        scores: dict[str, float] = {}
        for item, dtoks in zip(active, doc_tokens, strict=True):
            if self._idf_weighted:
                overlap = sum(idf.get(t, 1.0) for t in q_toks.intersection(dtoks))
                bonus = sum(
                    self._keyword_bonus * idf.get(term.strip().lower(), 1.0)
                    for term in self._extra_terms(item)
                    if len(term.strip()) >= 2 and term.strip().lower() in q_lower
                )
            else:
                overlap = float(len(q_toks.intersection(dtoks)))
                bonus = sum(
                    self._keyword_bonus
                    for term in self._extra_terms(item)
                    if len(term.strip()) >= 2 and term.strip().lower() in q_lower
                )
            total = overlap + bonus
            if total > 0:
                scores[item.id] = total
        return sorted(scores, key=lambda key: -scores[key])[:top_k]
