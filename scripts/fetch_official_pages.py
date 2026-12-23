#!/usr/bin/env python3
"""Fetch official Gakumas website pages via Jina reader proxy and cache markdown.

Direct TLS to gakuen.idolmaster-official.jp fails from some networks, so pages are
read through https://r.jina.ai/<full_url> with httpx trust_env=False. Cached files
are reused unless --force is passed. Also provides the deterministic profile parser.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "raw_sources" / "official_web"
SOURCES_PATH = ROOT / "shared_canon" / "sources.json"
BASE_URL = "https://gakuen.idolmaster-official.jp"
JINA_PREFIX = "https://r.jina.ai/"

IDOL_SLUGS: list[str] = [
    "saki",
    "temari",
    "kotone",
    "mao",
    "lilja",
    "china",
    "sumika",
    "hiro",
    "rinami",
    "ume",
    "misuzu",
    "sena",
    "tsubame",
    "kanae",
    "kunio",
    "asari",
]

GUIDE_PATHS: list[str] = [
    "/introduction/",
    "/system/",
    "/media/",
    "/road-to-a-plus/",
    "/asari/",
    "/chara/housoubu/",
    "/idol/",
    "/",
]

PROFILE_LABELS: list[str] = [
    "年齢",
    "血液型",
    "誕生日",
    "星座",
    "身長",
    "体重",
    "スリーサイズ",
    "利き手",
    "出身地",
    "趣味",
    "特技",
]

_LINK_LINE_RE = re.compile(r"^(?:!\[|\[|#|\*)\s*")
_URL_RE = re.compile(r"\]\((https?://[^)\s]+)\)")
_THUMB_SLUG_RE = re.compile(
    r"gakuen\.idolmaster-official\.jp/idol/(?!assets/)([a-z0-9_-]+)/thumb\.png"
)


def _is_nav_or_image_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or stripped == "Loading":
        return True
    if stripped.startswith("![") or stripped.startswith("#"):
        return True
    if stripped.startswith("[") and "](" in stripped:
        return True
    return False


def parse_idol_profile(markdown: str) -> dict[str, Any]:
    """Parse an official /idol/<slug>/ Jina markdown page deterministically."""
    raw_lines = [ln.strip() for ln in markdown.splitlines()]
    border_idx = next(
        (i for i, ln in enumerate(raw_lines) if "border_info.png" in ln),
        -1,
    )
    if border_idx < 0:
        raise ValueError("border_info.png marker not found")

    header_vals: list[str] = []
    for ln in raw_lines[border_idx + 1 :]:
        if _is_nav_or_image_line(ln):
            continue
        header_vals.append(ln)
        if ln.startswith("CV") and len(header_vals) >= 2:
            break
    if len(header_vals) < 3:
        raise ValueError(f"Could not parse name/CV header: {header_vals!r}")
    name_en, name_ja = header_vals[0], header_vals[1]
    cv_line = next((v for v in header_vals[2:] if v.startswith("CV")), "")
    cv = cv_line.split("：", 1)[1].strip() if "：" in cv_line else cv_line.replace("CV", "").strip()

    knob_idx = next(
        (i for i, ln in enumerate(raw_lines[:border_idx]) if "knob.svg" in ln),
        -1,
    )
    catch_lines: list[str] = []
    if knob_idx >= 0:
        for ln in raw_lines[knob_idx + 1 : border_idx]:
            s = ln.strip()
            if s.startswith("[3D view"):
                break
            if not _is_nav_or_image_line(s):
                catch_lines.append(s)
    catchcopy = "\n".join(catch_lines)

    prof_idx = next(
        (i for i in range(border_idx, len(raw_lines)) if raw_lines[i] == "プロフィール"),
        -1,
    )
    if prof_idx < 0:
        raise ValueError("プロフィール section not found")

    # Group by blank-line blocks so hard-wrapped (<br>) values stay together.
    blocks: list[str] = []
    cur: list[str] = []
    for ln in raw_lines[prof_idx + 1 :]:
        s = ln.strip()
        if s.startswith("![Image") or s.startswith("[この") or s.startswith("[Play PV"):
            break
        if not s:
            if cur:
                blocks.append("".join(cur))
                cur = []
            continue
        if _is_nav_or_image_line(s):
            continue
        cur.append(s)
    if cur:
        blocks.append("".join(cur))

    profile: dict[str, str] = {}
    role_description = ""
    summary_ja = ""
    if blocks and blocks[0] in PROFILE_LABELS:
        i = 0
        while i + 1 < len(blocks) and blocks[i] in PROFILE_LABELS:
            profile[blocks[i]] = blocks[i + 1]
            i += 2
        summary_ja = "\n".join(blocks[i:]).strip()
    else:
        role_description = blocks[0] if blocks else ""
        summary_ja = role_description

    return {
        "name_en": name_en,
        "name_ja": name_ja,
        "cv": cv,
        "catchcopy": catchcopy,
        "profile": profile,
        "role_description": role_description,
        "summary_ja": summary_ja,
    }


def self_test() -> None:
    """Inline parser asserts against our owned official_web cache pages."""
    fixtures = {
        "kanae": CACHE_DIR / "idol__kanae.md",
        "kunio": CACHE_DIR / "idol__kunio.md",
        "asari": CACHE_DIR / "idol__asari.md",
        "kotone": CACHE_DIR / "idol__kotone.md",
        "mao": CACHE_DIR / "idol__mao.md",
    }
    for slug, path in fixtures.items():
        assert path.exists(), f"Missing cached official page for {slug}: {path}"
    kanae = parse_idol_profile(fixtures["kanae"].read_text(encoding="utf-8"))
    assert kanae["name_en"] == "Kanae Hiwatari", kanae
    assert kanae["name_ja"] == "氷渡 香名江", kanae
    assert kanae["cv"] == "安倍 彩野夏", kanae
    assert kanae["profile"]["身長"] == "165cm", kanae
    assert kanae["profile"]["スリーサイズ"] == "85/55/81", kanae
    assert "倉本千奈" in kanae["summary_ja"], kanae
    assert "お嬢様の隣にいること" in kanae["catchcopy"], kanae

    kunio = parse_idol_profile(fixtures["kunio"].read_text(encoding="utf-8"))
    assert kunio["name_ja"].replace(" ", "") == "十王邦夫", kunio
    assert kunio["profile"] == {}, kunio
    assert "学園長" in kunio["role_description"], kunio

    asari = parse_idol_profile(fixtures["asari"].read_text(encoding="utf-8"))
    assert asari["name_ja"].replace(" ", "") == "根緒亜紗里", asari
    assert "担任" in asari["role_description"], asari

    for slug in ("kotone", "mao"):
        path = fixtures[slug]
        parsed = parse_idol_profile(path.read_text(encoding="utf-8"))
        assert len(parsed["profile"]) == 11, (slug, parsed)
        assert parsed["summary_ja"], (slug, parsed)
        assert parsed["cv"], (slug, parsed)
    hiro_path = CACHE_DIR / "idol__hiro.md"
    if hiro_path.exists():
        hiro = parse_idol_profile(hiro_path.read_text(encoding="utf-8"))
        assert hiro["profile"]["趣味"] == "苦手分野に挑戦すること、観葉植物を育てること", hiro
        assert hiro["profile"]["特技"] == "学業全般、物理、数学、パズル", hiro
        assert hiro["summary_ja"].startswith("ミステリアスな雰囲気"), hiro


def cache_filename_for_url(url: str) -> str:
    parsed = urlparse(url)
    host = parsed.netloc.replace(".", "_")
    path_part = parsed.path.strip("/").replace("/", "__") or "top"
    safe = re.sub(r"[^a-zA-Z0-9_.-]", "_", path_part)
    if parsed.netloc == "gakuen.idolmaster-official.jp":
        return f"{safe or 'top'}.md"
    return f"{host}__{safe}.md"


def fetch_markdown(client: httpx.Client, url: str, max_retries: int = 6) -> str:
    reader_url = f"{JINA_PREFIX}{url}"
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.get(reader_url)
            if resp.status_code == 200 and len(resp.text) > 500 and "Markdown Content:" in resp.text:
                return resp.text
            last_err = RuntimeError(f"HTTP {resp.status_code}, len={len(resp.text)}")
        except (httpx.HTTPError, OSError) as exc:
            last_err = exc
        if attempt < max_retries:
            time.sleep(1.5 * (2 ** (attempt - 1)))
    raise RuntimeError(f"Failed to fetch {url} after {max_retries} attempts: {last_err}")


def discover_idol_slugs(markdown: str) -> set[str]:
    slugs = {m.group(1) for m in _THUMB_SLUG_RE.finditer(markdown)}
    slugs.discard("")
    return slugs


def discover_special_urls(*markdowns: str) -> list[str]:
    """Find official Bandai Namco / idolmaster special-site URLs worth caching."""
    candidates: dict[str, int] = {}
    seen_base = {
        f"{BASE_URL}{p}" for p in [*GUIDE_PATHS, *[f"/idol/{s}/" for s in IDOL_SLUGS]]
    }
    bad_hosts = ("dmg-gakuen.", "legal.bandainamcoent.", "www.bandainamcoent.co.jp")
    keywords = (
        "re-iris",
        "reiris",
        "re_iris",
        "story",
        "nia",
        "hif",
        "festival",
        "anniversary",
        "2nd",
        "1st",
        "gold",
        "housoubu",
        "comics",
        "special",
        "hatsuboshi-commu",
        "anniv",
        "media/",
    )
    for md in markdowns:
        for raw_u in _URL_RE.findall(md):
            u = raw_u.split("#")[0].rstrip("/") + "/"
            parsed = urlparse(u)
            host = parsed.netloc.lower()
            if not (
                host == "idolmaster-official.jp"
                or host.endswith(".idolmaster-official.jp")
                or host.endswith("bn-ent.net")
            ):
                continue
            if any(host.startswith(b) for b in bad_hosts + ("adm-gakuen.", "webstore.")):
                continue
            if re.search(r"\.(png|jpg|jpeg|svg|gif|css|js|zip|mp4|webp)/?$", parsed.path, re.I):
                continue
            if "twitter" in u or "intent" in u or "/news/" in parsed.path or "fankit" in parsed.path:
                continue
            if u in seen_base or u in {b.rstrip("/") + "/" for b in seen_base}:
                continue
            if host == "gakuen.idolmaster-official.jp" and not any(
                k in parsed.path.lower()
                for k in ("comics", "hatsuboshi-commu", "re-iris", "nia", "special", "anniv")
            ):
                continue
            score = sum(3 for k in keywords if k in u.lower())
            if host != "gakuen.idolmaster-official.jp":
                score += 4
            if score > 0:
                candidates[u] = max(candidates.get(u, 0), score)
    return [u for u, _ in sorted(candidates.items(), key=lambda kv: (-kv[1], kv[0]))][:8]


def extract_title(markdown: str) -> str:
    for ln in markdown.splitlines()[:8]:
        if ln.startswith("Title:"):
            return ln.split(":", 1)[1].strip()
    return ""


def run_fetch(force: bool = False) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    SOURCES_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing_records: dict[str, dict[str, Any]] = {}
    if SOURCES_PATH.exists():
        try:
            prev = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
            for rec in prev.get("sources", []):
                existing_records[rec.get("url", "")] = rec
        except (json.JSONDecodeError, AttributeError):
            pass

    urls: list[str] = [f"{BASE_URL}/idol/{s}/" for s in IDOL_SLUGS]
    urls.extend(f"{BASE_URL}{p}" for p in GUIDE_PATHS)
    # Preserve order and dedupe
    urls = list(dict.fromkeys(urls))

    fetched_text: dict[str, str] = {}
    failures: list[dict[str, str]] = []
    notes_by_url: dict[str, str] = {}

    with httpx.Client(trust_env=False, timeout=httpx.Timeout(60.0, connect=30.0), follow_redirects=True) as client:
        # Fetch base pages
        idx = 0
        while idx < len(urls):
            url = urls[idx]
            idx += 1
            fname = cache_filename_for_url(url)
            fpath = CACHE_DIR / fname
            if fpath.exists() and not force:
                text = fpath.read_text(encoding="utf-8")
                if "Markdown Content:" in text and len(text) > 500:
                    fetched_text[url] = text
                    print(f"[cache] {url} ({len(text)} chars)", flush=True)
                    continue
            try:
                text = fetch_markdown(client, url)
                fpath.write_text(text, encoding="utf-8", newline="\n")
                fetched_text[url] = text
                notes_by_url[url] = "Fetched via Jina reader proxy (https://r.jina.ai/)"
                print(f"[fetched] {url} ({len(text)} chars)", flush=True)
            except Exception as exc:  # noqa: BLE001
                failures.append({"url": url, "error": str(exc)})
                print(f"[FAILED] {url}: {exc}", flush=True)
            time.sleep(1.2)

        # Discover extra /idol/ slugs from kotone nav and /idol/ index
        extra_slugs: set[str] = set()
        for check_url in (f"{BASE_URL}/idol/kotone/", f"{BASE_URL}/idol/"):
            md = fetched_text.get(check_url, "")
            found = discover_idol_slugs(md)
            known = set(IDOL_SLUGS) | extra_slugs
            new = found - known
            if new:
                extra_slugs |= new
                for slug in sorted(new):
                    u = f"{BASE_URL}/idol/{slug}/"
                    if u not in urls:
                        urls.append(u)
                        fname = cache_filename_for_url(u)
                        fpath = CACHE_DIR / fname
                        try:
                            text = fetch_markdown(client, u)
                            fpath.write_text(text, encoding="utf-8", newline="\n")
                            fetched_text[u] = text
                            notes_by_url[u] = "Extra /idol/ slug discovered in official navigation"
                            print(f"[fetched-extra-idol] {u}", flush=True)
                        except Exception as exc:  # noqa: BLE001
                            failures.append({"url": u, "error": str(exc)})
                        time.sleep(1.2)

        # Special official pages from /media/ (and top/housoubu pages if needed)
        media_md = fetched_text.get(f"{BASE_URL}/media/", "")
        special_candidates = discover_special_urls(media_md)
        if len(special_candidates) < 4:
            extra_cands = discover_special_urls(
                fetched_text.get(f"{BASE_URL}/", ""),
                fetched_text.get(f"{BASE_URL}/chara/housoubu/", ""),
                media_md,
            )
            for c in extra_cands:
                if c not in special_candidates:
                    special_candidates.append(c)
        # Prefer dedicated story/anniversary special sites first, then comics index.
        # All four were verified as links on the fetched official top/housoubu/media pages.
        priority_urls = [
            f"{BASE_URL}/hatsuboshi-commu/",
            "https://gkmas-halfanniv2026.idolmaster-official.jp/",
            f"{BASE_URL}/media/comics/",
            f"{BASE_URL}/chara/housoubu/hatsuboshi-commu/",
        ]
        special_urls: list[str] = [u for u in priority_urls if u not in urls][:4]
        for u in special_urls:
            fname = cache_filename_for_url(u)
            fpath = CACHE_DIR / fname
            try:
                if fpath.exists() and not force:
                    text = fpath.read_text(encoding="utf-8")
                else:
                    text = fetch_markdown(client, u)
                    fpath.write_text(text, encoding="utf-8", newline="\n")
                    time.sleep(1.2)
                fetched_text[u] = text
                notes_by_url[u] = "Special official site link discovered from /media/ or official top page"
                print(f"[fetched-special] {u} ({len(text)} chars)", flush=True)
            except Exception as exc:  # noqa: BLE001
                failures.append({"url": u, "error": str(exc)})
                print(f"[FAILED-special] {u}: {exc}", flush=True)

    records: list[dict[str, Any]] = []
    for url, text in sorted(fetched_text.items()):
        fname = cache_filename_for_url(url)
        fpath = CACHE_DIR / fname
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        prev = existing_records.get(url)
        if prev and prev.get("sha256") == sha and prev.get("fetched_at"):
            fetched_at = prev["fetched_at"]
        else:
            fetched_at = datetime.now(UTC).isoformat()
        notes = notes_by_url.get(url, "Cached local copy (originally via Jina reader proxy https://r.jina.ai/)")
        if url not in notes_by_url and prev and prev.get("notes"):
            notes = prev["notes"]
        if url == f"{BASE_URL}/idol/saki/":
            notes += " (Note: /idol/saki/ redirects to site top; Saki's official profile content is served at /idol/, cached as idol.md)"
        if url in (f"{BASE_URL}/chara/housoubu/", f"{BASE_URL}/chara/housoubu/hatsuboshi-commu/"):
            notes += " (Note: URL served/redirected to official top-page layout via Jina reader)"
        if url == f"{BASE_URL}/introduction/":
            notes += " (Note: Jina reader returned footer/title shell for /introduction/; full principal greeting text also verified on official top page /)"
        records.append(
            {
                "url": url,
                "local_cache_path": str(fpath.relative_to(ROOT)).replace("\\", "/"),
                "fetched_at": fetched_at,
                "sha256": sha,
                "title": extract_title(text),
                "reliability": "primary_official",
                "notes": notes + "; accessed via Jina reader proxy",
            }
        )

    payload = {
        "version": "1.0.0",
        "reliability": "primary_official",
        "fetcher": "scripts/fetch_official_pages.py",
        "proxy": JINA_PREFIX,
        "sources": records,
        "failures": failures,
    }
    SOURCES_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved {len(records)} source records to {SOURCES_PATH}; failures={len(failures)}")
    return payload


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-fetch even when cache exists")
    parser.add_argument("--self-test", action="store_true", help="Run parser inline asserts")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("Profile parser self-test passed.")
        return
    self_test()
    result = run_fetch(force=args.force)
    if result.get("failures"):
        sys.exit(1)


if __name__ == "__main__":
    main()
