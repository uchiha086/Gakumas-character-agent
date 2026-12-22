"""Local fastembed adapter honoring v2.1 BGE prefixes and asyncio.to_thread()."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np

from backend.engine.shared.config import EmbeddingsConfig


class FastEmbedProvider:
    """Thread-offloaded local ONNX embedding provider (BAAI/bge-small-zh-v1.5)."""

    def __init__(self, config: EmbeddingsConfig, *, base_dir: Path | None = None) -> None:
        self._config = config
        cache_path = Path(config.local_cache_dir)
        if base_dir is not None and not cache_path.is_absolute():
            cache_path = base_dir / cache_path
        self._cache_dir = str(cache_path)
        self._model: Any = None
        self._init_lock = asyncio.Lock()

    def _load_sync(self) -> Any:
        from fastembed import TextEmbedding

        Path(self._cache_dir).mkdir(parents=True, exist_ok=True)
        return TextEmbedding(model_name=self._config.model, cache_dir=self._cache_dir)

    async def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        async with self._init_lock:
            if self._model is None:
                self._model = await asyncio.to_thread(self._load_sync)
        return self._model

    async def warmup(self) -> None:
        await self._ensure_model()

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = np.array(list(self._model.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        normalized = vecs / norms
        return [[float(x) for x in row] for row in normalized]

    async def embed_query(self, query: str) -> list[float]:
        await self._ensure_model()
        prefixed = f"{self._config.query_instruction_prefix}{query}"
        rows = await asyncio.to_thread(self._embed_sync, [prefixed])
        return rows[0] if rows else []

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        await self._ensure_model()
        doc_prefix = self._config.document_instruction_prefix
        prepared = [f"{doc_prefix}{t}" for t in texts]
        return await asyncio.to_thread(self._embed_sync, prepared)
