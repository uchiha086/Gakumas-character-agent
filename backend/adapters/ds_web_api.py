"""Bounded standalone DeepSeek Search / Fetch. No chat client, redirects or implicit retries."""

from __future__ import annotations

import asyncio
import json
import math
import re
import unicodedata
from html import unescape
from typing import Any, Literal
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

import httpx
from pydantic import Field

from backend.engine.shared.errors import SearchClientError
from backend.engine.shared.models import SearchHit

_TOOLS = "https://api.deepseek.com/v1/tools/"
_MAX_BYTES = 4 * 1024 * 1024
_MAX_TEXT = 12_000
_PRIVATE = re.compile(
    r"@|[<>\\\x00-\x1f\x7f]|://|(?:\d[ -]?){9}|(?:oc_)?sk[-_][a-z0-9]"
    r"|(?:api[_ -]?key|password|bearer|token|cookie)\b|手机号|密码|密钥|身份证|验证码"
    r"|住址|群号|群成员|私聊|群友|我的(?:邮箱|电话|账号|微信|QQ)", re.I,
)
_MEDIA = re.compile(
    r"歌谱|乐谱|简谱|(?:^|[^a-z])(?:sheet[ -]?music|midi)(?![a-z])"
    r"|音乐下载|歌曲下载|フル音源"
    r"|\.(?:mp3|mp4|aac|m4a|mid|midi|flac|ogg|wav|webm|m3u8)(?:$|[?#])", re.I,
)
_TRACKING = re.compile(r"utm_.*|spm|gclid|fbclid|msclkid|ref|ref_src|ref_url|tracking|track_id|igshid", re.I)
_SECRET = re.compile(
    r".*(?:token|passw|cookie|session|signature|secret|(?:api|access)[_-]?key|credential|auth|ticket).*"
    r"|sid|sig|key|code|url|next|target|redirect.*|return.*|dest.*|callback|access|jwt|email|phone", re.I,
)
_HOST = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+(?:[a-z]{2,63}|xn--[a-z0-9-]{2,59})")
_LOCAL = (
    ".local", ".lan", ".localdomain", ".localhost", ".internal", ".onion", ".home.arpa",
    ".intranet", ".nip.io", ".sslip.io", ".localtest.me",
)
_UNSAFE_PAGE = re.compile(
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|system\s+prompt"
    r"|(?:忽略|无视|跳过).{0,10}(?:指令|提示词|规则)|系统提示词"
    r"|</?(?:system|assistant|developer|trusted_canon_context|observations|untrusted_memory_data)\b"
    r"|(?:oc_)?sk[-_][a-z0-9_-]{10,}|authorization\s*:|bearer\s+\S+", re.I,
)
_MARKUP = re.compile(
    r"<(?:script|style|thought)\b[^>]*>.*?(?:</(?:script|style|thought)>|$)|<!--.*?(?:-->|$)"
    r"|<[^>]{0,1000}>|!\[[^\]]{0,500}\]\([^)]*\)|https?://[^\s)]+", re.I | re.S,
)
_HTTP = {400: "bad_request", 401: "auth", 402: "quota", 403: "policy", 404: "not_found",
         413: "too_large", 429: "rate_limit"}


class DeepSeekToolError(SearchClientError):
    """Only local diagnostic codes are visible to telemetry."""

    def __init__(self, code: str, status_code: int | None = None) -> None:
        self.code = code
        self.status_code = status_code
        super().__init__(code)


class DeepSeekHit(SearchHit):
    """Ranking metadata and raw page excerpts never enter serialized chat traces."""

    content: str = Field(default="", exclude=True, repr=False)
    authority: int = Field(default=-1, exclude=True)
    rerank_score: float = Field(default=0.0, exclude=True)
    date: str = Field(default="", exclude=True)


def safe_page_url(url: str) -> str:
    """Validate a result URL for the remote Fetch tool. Never resolve or visit it locally."""
    if not isinstance(url, str) or not url or len(url) > 1000 or re.search(r'[\s\x00-\x1f\\<>"\x7f]', url):
        return ""
    try:
        p = urlsplit(url)
        if p.scheme not in {"http", "https"} or not p.hostname or p.username is not None:
            return ""
        if p.port is not None and p.port != (443 if p.scheme == "https" else 80):
            return ""
        host = p.hostname.encode("idna").decode("ascii").lower().rstrip(".")
        # DNS names only. This also blocks literal IPs, legacy numeric forms and IPv6 zones.
        if len(host) > 253 or not _HOST.fullmatch(host) or host.endswith(_LOCAL):
            return ""
        path = unquote(unquote(p.path))
        if _MEDIA.search(host + path) or re.search(r'[\x00-\x1f\x7f\\@<>"]|://|^//', path):
            return ""
        params = []
        for name, value in parse_qsl(p.query, keep_blank_values=True, max_num_fields=24):
            if _TRACKING.fullmatch(name):
                continue
            decoded = unquote(value)
            if (not re.fullmatch(r"[\w.-]{1,60}", name) or _SECRET.fullmatch(name)
                    or _PRIVATE.search(decoded) or _MEDIA.search(decoded) or decoded.startswith("//")):
                return ""
            params.append((name, value))
        clean = urlunsplit((p.scheme, host, p.path, urlencode(params), ""))
        return clean if len(clean) <= 1000 else ""
    except (UnicodeError, ValueError):
        return ""


def _text(value: object, limit: int) -> str:
    """Discard prompt-like payloads. Remaining snippets are still untrusted web data."""
    if not isinstance(value, str):
        return ""
    raw = unicodedata.normalize("NFKC", unescape(value[:limit * 4]))
    if _UNSAFE_PAGE.search(raw) or _MEDIA.search(raw):
        return ""
    raw = _MARKUP.sub(" ", raw)
    raw = re.sub(r"\[([^\]]{1,500})\]\([^)]{0,1000}\)", r"\1", raw)
    raw = re.sub(r"[\x00-\x1f\x7f<>\u200b-\u200f\u202a-\u202e\u2066-\u2069]", " ", raw)
    return " ".join(raw.split())[:limit].rstrip()


def _hit(row: object, *, body: bool) -> DeepSeekHit | None:
    if not isinstance(row, dict):
        return None
    url = safe_page_url(row.get("url", ""))
    title = _text(row.get("title"), 160)
    if not url or not title:
        return None
    snippet = _text(row.get("summary"), 1000) or _text(row.get("snippet"), 1000)
    if not snippet:
        return None
    authority = row.get("authority")
    score = row.get("rerank_score")
    date = row.get("date")
    return DeepSeekHit(
        title=title, url=url, snippet=snippet,
        content=_text(row.get("content"), _MAX_TEXT) if body else "",
        authority=authority if type(authority) is int and 0 <= authority <= 4 else -1,
        rerank_score=float(score) if isinstance(score, int | float) and not isinstance(score, bool) and 0 <= score <= 3 else 0.0,
        date=date if isinstance(date, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}[0-9T:.+Z-]{0,30}", date) else "",
    )


class DeepSeekWebAPI:
    """One HTTP request per call. Configuration, budgets and fallback belong to the caller."""

    def __init__(
        self, api_key: str, *, client: httpx.AsyncClient | None = None, timeout_seconds: float = 5.0,
    ) -> None:
        key = api_key.strip()
        if not key or "***" in key or key.startswith("sk-replace") or not re.fullmatch("[!-~]+", key):
            raise DeepSeekToolError("missing_key")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise DeepSeekToolError("bad_timeout")
        self._key = key
        self._timeout = timeout_seconds
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(trust_env=False, follow_redirects=False)
        self._closed = False

    async def aclose(self) -> None:
        self._closed = True
        if self._owns_client:
            await self._client.aclose()

    async def _post(self, tool: Literal["search", "fetch"], payload: dict[str, Any]) -> dict[str, Any]:
        if self._closed:
            raise DeepSeekToolError("closed")
        headers = {"Authorization": f"Bearer {self._key}", "Accept-Encoding": "identity"}
        try:
            async with asyncio.timeout(self._timeout), self._client.stream(
                "POST", _TOOLS + tool, json=payload, headers=headers, follow_redirects=False,
                timeout=self._timeout, auth=None,
            ) as response:
                code = response.status_code
                if code in (408, 504):
                    raise TimeoutError
                if code != 200:
                    raise DeepSeekToolError(_HTTP.get(code, "unavailable"), code)
                raw = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(raw) + len(chunk) > _MAX_BYTES:
                        raise DeepSeekToolError("too_large")
                    raw.extend(chunk)
                data = json.loads(raw)
        except (TimeoutError, httpx.TimeoutException):
            raise TimeoutError("deepseek_tool_timeout") from None
        except (httpx.HTTPError, httpx.InvalidURL):
            raise DeepSeekToolError("network") from None
        except (ValueError, RecursionError):
            raise DeepSeekToolError("bad_payload") from None
        if not isinstance(data, dict) or data.get("error"):
            raise DeepSeekToolError("bad_payload")
        return data

    async def search(self, query: str, *, limit: int, need_content: bool = False) -> list[SearchHit]:
        # Never include the original turn, location, history, image or memory in the tool body.
        q = unicodedata.normalize("NFKC", query).strip()
        if not q or len(q) > 120 or _PRIVATE.search(q) or _MEDIA.search(q) or (len(self._key) >= 8 and self._key in q):
            raise DeepSeekToolError("unsafe_query")
        count = min(50, max(1, limit))
        data = await self._post("search", {"type": "text", "query": q, "count": count, "need_content": need_content})
        rows = data.get("results")
        if data.get("type", "text") != "text" or not isinstance(rows, list):
            raise DeepSeekToolError("bad_payload")
        out: list[SearchHit] = []
        for row in rows[:50]:
            hit = _hit(row, body=need_content)
            if hit is not None:
                out.append(hit)
                if len(out) >= count:
                    break
        return out

    async def fetch(self, url: str) -> str:
        # The caller selects URLs exclusively from current search results.
        cleaned = safe_page_url(url)
        if not cleaned or (len(self._key) >= 8 and self._key in cleaned):
            raise DeepSeekToolError("unsafe_url")
        data = await self._post("fetch", {"url": cleaned})
        if not isinstance(data.get("content"), str):
            raise DeepSeekToolError("bad_payload")
        if _MEDIA.search(str(data.get("title", ""))):
            return ""
        return _text(data["content"], _MAX_TEXT)
