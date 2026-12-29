"""Verify public catalogue matches. No user text, lyric bodies or model-generated URLs."""
from __future__ import annotations

import asyncio
import re
import unicodedata
from collections import defaultdict

from backend.engine.layer2_context_rag.research import ResearchOutcome
from backend.engine.shared.config import WebSearchConfig
from backend.engine.shared.errors import SearchClientError
from backend.engine.shared.models import SearchHit
from backend.engine.shared.models_canon import SongIndexRef
from backend.engine.shared.protocols import SongIndexProtocol, WebSearchProtocol
from backend.engine.shared.turn_budget import TurnDeadline


def title_key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def matched_pages(rows: list[SearchHit], title: str, ref: SongIndexRef) -> list[SearchHit]:
    """Reject ambiguous matches within each index, and never copy a web snippet."""
    hosts = {
        "UtaTen": r"https://utaten\.com/lyric/[a-z]{2}[0-9]{8}/",
        "J-Lyric": rf"https://j-lyric\.net/artist/{re.escape(ref.jlyric_id)}/l[0-9a-f]{{6}}\.html",
    }
    selected: dict[str, set[str]] = defaultdict(set)
    key = title_key(title)
    for row in rows:
        if not key or title_key(row.title) != key:
            continue
        for site, pattern in hosts.items():
            if re.fullmatch(pattern, row.url):
                selected[site].add(row.url)
    return [SearchHit(title=title, url=next(iter(selected[site])),
                      snippet=f"{site} 歌词目录，演唱者 {ref.artist}，仅核实曲名及页面出处，无原词。")
            for site in hosts if len(selected[site]) == 1]


async def lookup_song_index(
    provider: WebSearchProtocol | None, ref: SongIndexRef | None, title: str,
    ws: WebSearchConfig, deadline: TurnDeadline, outcome: ResearchOutcome,
) -> tuple[str, list[SearchHit]]:
    if not ref or not isinstance(provider, SongIndexProtocol):
        return "skipped", []
    timeout = deadline.seconds(ws.timeout_seconds)
    if not timeout:
        outcome.quality = "budget"
        return "timeout", []
    outcome.query = f"{ref.artist} {title}"[:ws.external_query_max_chars]
    attempt: dict[str, object] = {"query": outcome.query, "searched": False, "cache": False}
    outcome.rounds.append(attempt)
    try:
        rows = await asyncio.wait_for(provider.song_index(ref.artist, ref.utaten_id, ref.jlyric_id), timeout)
    except TimeoutError:
        attempt["status"] = "timeout"
        return "timeout", []
    except (SearchClientError, ValueError, OSError):
        attempt["status"] = "unavailable"
        return "unavailable", []
    hits = matched_pages(rows, title, ref)[:ws.max_results]
    outcome.quality = "catalogue_pair" if len(hits) > 1 else "catalogue" if hits else "unmatched"
    outcome.status = "ok" if hits else "empty"
    attempt.update(status=outcome.status, searched=True, cache=bool(getattr(rows, "cache_hit", False)),
                   quality=outcome.quality, matches=len(hits))
    return outcome.status, hits
