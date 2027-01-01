"""Concurrency and error-recovery tests for BaseInMemoryVectorStore."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from backend.adapters.inmemory_vector_store import BaseInMemoryVectorStore
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from pydantic import BaseModel


class _Item(BaseModel):
    id: str
    text: str
    enabled: bool = True


class _FlakyEmbedder:
    def __init__(self, *, fail_first: bool = False, delay: float = 0.0) -> None:
        self.fail_first = fail_first
        self.delay = delay
        self.calls = 0

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail_first and self.calls == 1:
            raise RuntimeError("transient embedding failure")
        return [[1.0, 0.0] for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]

    async def warmup(self) -> None:
        return None


def _make_store(embedder: Any, cache_dir: Path | None = None) -> BaseInMemoryVectorStore[_Item]:
    items = [_Item(id="i1", text="学园偶像大师排练室")]
    return BaseInMemoryVectorStore[_Item](
        assets=None,  # type: ignore[arg-type]
        embedding_provider=embedder,
        tokenizer=PerCharacterJiebaTokenizer(),
        cache_dir=cache_dir,
        namespace="dummy",
        pack_loader=lambda _cid: items,
        pack_items=lambda pack: pack,
        doc_text=lambda it: it.text,
        extra_terms=lambda _it: [],
        hash_rows=lambda rows: [it.model_dump() for it in rows],
    )


@pytest.mark.asyncio
async def test_concurrent_ensure_indexed_returns_non_empty_results() -> None:
    embed = _FlakyEmbedder(delay=0.05)
    store = _make_store(embed)
    res_a, res_b = await asyncio.gather(
        store._search_vectors("char_a", [1.0, 0.0], top_k=1),
        store._search_vectors("char_a", [1.0, 0.0], top_k=1),
    )
    assert len(res_a) == 1 and res_a[0][0].id == "i1"
    assert len(res_b) == 1 and res_b[0][0].id == "i1"
    assert embed.calls == 1


@pytest.mark.asyncio
async def test_ensure_indexed_recovers_after_transient_embedding_failure() -> None:
    embed = _FlakyEmbedder(fail_first=True)
    store = _make_store(embed)
    with pytest.raises(RuntimeError, match="transient embedding failure"):
        await store._search_vectors("char_a", [1.0, 0.0], top_k=1)

    res = await store._search_vectors("char_a", [1.0, 0.0], top_k=1)
    assert len(res) == 1 and res[0][0].id == "i1"
    assert embed.calls == 2
