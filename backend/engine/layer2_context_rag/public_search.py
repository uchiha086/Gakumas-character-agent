"""Conservative evidence filters for keyless search snippets, never a generated brief."""
from __future__ import annotations

import re
import unicodedata
from datetime import date
from urllib.parse import urlsplit

from backend.engine.layer2_context_rag.research import _assess
from backend.engine.layer2_context_rag.web_retriever import _STOPWORD_PHRASES
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import FactDecision, ResearchBrief, SearchHit

_PROMOTIONAL = re.compile(
    r"\bapi\b|\bvpn\b|软件下载|免费下载|破解版|限时优惠|优惠券|一键注册|立即购买|充值平台",
    re.IGNORECASE,
)


def related_snippet(query: str, hit: SearchHit, *, allow_lyrics: bool = False) -> bool:
    """Demand subject overlap, not just common words like '今天' or '发布'."""
    try:
        url = urlsplit(hit.url)
        if (url.scheme not in {"https", "http"} or not url.hostname or "." not in url.hostname
                or url.username is not None or url.password is not None):
            return False
    except ValueError:
        return False
    if not hit.snippet.strip() or not hit.title.strip():
        return False
    body = unicodedata.normalize("NFKC", hit.title + " " + hit.snippet).casefold()
    asks_lyrics = bool(re.search(r"歌词|歌詞|唱|歌|\blyrics?\b", query, re.I))
    if not (allow_lyrics or asks_lyrics) and (
        re.search(r"歌词|歌詞|\blyrics?\b", body) or re.search(r"/lyrics?/", url.path, re.I)
    ):
        return False
    subject = unicodedata.normalize("NFKC", query).casefold()
    if any(marker.casefold() not in subject for marker in _PROMOTIONAL.findall(hit.title)):
        return False
    for word in (*_STOPWORD_PHRASES, "最新", "最近", "今天", "明天", "现在", "目前", "近期",
                 "消息", "新闻", "公告", "讲讲", "介绍一下", "的", "发布", "官方", "公布",
                 "歌词", "歌詞", "唱两句", "唱几句", "唱一下", "能唱", "开唱"):
        subject = subject.replace(word, " ")
    # Latin tokens must match whole words. Keep kana together with neighbouring kanji.
    parts = re.findall(r"[a-z0-9]{2,}|[\u3040-\u30ff\u3400-\u9fff]{2,}", subject)
    if not parts:
        return False
    for part in parts:
        if part.isascii():
            if not re.search(rf"(?<![a-z0-9]){part}(?![a-z0-9])", body):
                return False
        elif part not in body:
            return False
    return True


def assess_public_hits(
    hits: list[SearchHit], query: str, cfg: RuntimeConfig, decision: FactDecision, today: date,
    *, allow_lyrics: bool = False,
) -> tuple[str, list[SearchHit]]:
    """Check the actual bounded snippets. Do not promote a search ranking to verified evidence."""
    accepted: list[SearchHit] = []
    quality = "off_topic"
    for hit in hits:
        if not related_snippet(query, hit, allow_lyrics=allow_lyrics):
            continue
        brief = ResearchBrief(summary=f"{hit.title} {hit.snippet}", sources=[hit], searched=True)
        result, _ = _assess(brief, decision, cfg, query, today)
        if result == "official_source":
            accepted.insert(0, hit)
            quality = result
        elif result == "sourced":
            accepted.append(hit)
            if quality != "official_source":
                quality = result
        elif not accepted:
            quality = result
    return quality, accepted
