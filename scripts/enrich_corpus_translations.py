#!/usr/bin/env python3
"""Fill Chinese translations for every story line in a character corpus.

Priority order:
1. Upstream community translations (gakuen-adapted-translation-data CSV `trans` column).
2. DeepSeek translation in the same concise subtitle style for remaining lines.

The script is resumable via a JSONL cache and only rewrites corpus files after every
story line has a non-empty `zh_ref`. Run with `--translate` to call the API; without it
the script only imports upstream translations and reports coverage.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parent.parent
RUBY_TAG_RE = re.compile(r"<r\\?=[^>]*>(.*?)</r>")
GENERIC_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
WHITESPACE_RE = re.compile(r"[ \t\u3000]+")

DEFAULT_SYSTEM_PROMPT = """你是《学园偶像大师》（学園アイドルマスター）官方剧情的中文本地化译者。
请把给出的日文台词逐句翻译成自然、口语化的简体中文，要求：
1. 忠实原文信息，不增删、不解释、不总结，不补充原文没有的设定。
2. 保留角色口吻、亲疏称呼、敬语/粗俗/方言感和情绪；台词短就译得短。
3. 保留 `{user}`、`{select}` 等占位符原样；保留换行，不添加引号或说话人名字。
4. 专名使用官方简体中文名（例如：藤田ことね=藤田琴音、花海咲季=花海咲季、月村手毬=月村手毬、有村麻央=有村麻央、十王星南=十王星南、篠澤広=筱泽广、倉本千奈=仓本千奈、姫崎莉波=姬崎莉波、紫雲清夏=紫云清夏、葛城リーリヤ=葛城莉莉娅）；歌曲名、组合名保持常用译名或原名。
5. 只输出 JSON，格式为 {"translations":[{"i":0,"zh":"译文"},...]}，i 对应输入行序号。"""


def _configure_utf8_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _clean_text(raw: str) -> str:
    text = raw.replace("\\n", "\n").replace("\r\n", "\n")
    text = RUBY_TAG_RE.sub(r"\1", text)
    text = GENERIC_TAG_RE.sub("", text)
    parts = [WHITESPACE_RE.sub(" ", p).strip() for p in text.split("\n")]
    return "\n".join(p for p in parts if p).strip()


def _read_corpus_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if stripped:
            rows.append(json.loads(stripped))
    return rows


def _write_corpus_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )


def _read_upstream_csv(path: Path) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            return out
        for row in reader:
            jp = _clean_text(row.get("text") or "")
            if not jp:
                continue
            speaker = (row.get("name") or "").strip()
            zh = _clean_text(row.get("trans") or "")
            out.append((speaker, jp, zh))
    return out


def _align_upstream(
    story_lines: list[dict[str, Any]],
    rows: list[tuple[str, str, str]],
) -> dict[int, str]:
    """Align upstream rows to corpus lines; exact index first, then sequence fallback."""
    if len(rows) == len(story_lines):
        exact = all(
            rows[i][1] == str(line.get("jp_text", ""))
            for i, line in enumerate(story_lines)
        )
        if exact:
            return {
                int(line["line_index"]): rows[i][2]
                for i, line in enumerate(story_lines)
                if rows[i][2]
            }
    # Sequence alignment by cleaned JP text (robust against dropped/extra metadata rows).
    out: dict[int, str] = {}
    cursor = 0
    for line in story_lines:
        jp = str(line.get("jp_text", ""))
        found = None
        for j in range(cursor, len(rows)):
            if rows[j][1] == jp:
                found = j
                break
        if found is None:
            continue
        cursor = found + 1
        if rows[found][2]:
            out[int(line["line_index"])] = rows[found][2]
    return out


def _load_cache(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    cache: dict[tuple[str, int], dict[str, Any]] = {}
    if not path.exists():
        return cache
    for row in _read_corpus_jsonl(path):
        key = (str(row.get("story_id", "")), int(row.get("line_index", -1)))
        if key[0] and key[1] >= 0 and str(row.get("zh_ref") or "").strip():
            cache[key] = row
    return cache


def _append_cache(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_glossary() -> str:
    path = ROOT / "shared_canon" / "world_canon.json"
    if not path.exists():
        return ""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    pairs: list[str] = []
    for ent in doc.get("entities", []):
        ja = str(ent.get("name_ja") or "").strip()
        zh = str(ent.get("name_zh") or "").strip()
        aliases = "、".join(str(a) for a in ent.get("aliases", []) if str(a).strip())
        if ja and zh:
            label = f"{ja}={zh}"
            if aliases:
                label += f"（{aliases}）"
            pairs.append(label)
    return "；".join(pairs[:80])


def _story_context(episodes: dict[str, dict[str, Any]], story: dict[str, Any]) -> str:
    sid = str(story.get("story_id", ""))
    ep = episodes.get(sid) or {}
    title = str(ep.get("title") or sid)
    summary = str(ep.get("summary") or "").strip()
    if len(summary) > 360:
        summary = summary[:360] + "…"
    return f"剧情标题：{title}\n剧情摘要：{summary}\n上一段已译台词会作为上下文给出，请保持人物称呼与语气连续。"


async def _translate_batch(
    client: AsyncOpenAI,
    *,
    model: str,
    system: str,
    context: str,
    lines: list[tuple[int, str, str]],
    semaphore: asyncio.Semaphore,
    retries: int,
) -> dict[int, str]:
    payload = {
        "context": context,
        "lines": [
            {"i": i, "speaker": speaker, "jp": jp}
            for i, speaker, jp in lines
        ],
    }
    user_prompt = json.dumps(payload, ensure_ascii=False)
    async with semaphore:
        last_exc: Exception | None = None
        for attempt in range(retries):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.25,
                    max_tokens=min(4000, 200 + len(lines) * 140),
                    response_format={"type": "json_object"},
                )
                content = (resp.choices[0].message.content or "").strip()
                data = json.loads(content)
                items = data.get("translations")
                if not isinstance(items, list):
                    raise ValueError("missing translations array")
                out: dict[int, str] = {}
                for item in items:
                    idx = int(item["i"])
                    zh = _clean_text(str(item.get("zh") or ""))
                    if zh:
                        out[idx] = zh
                if len(out) != len({i for i, _, _ in lines}):
                    missing = [i for i, _, _ in lines if i not in out]
                    for i, speaker, jp in lines:
                        if i not in out:
                            # Retry missing lines once in a smaller request.
                            one = await client.chat.completions.create(
                                model=model,
                                messages=[
                                    {"role": "system", "content": system},
                                    {
                                        "role": "user",
                                        "content": json.dumps(
                                            {
                                                "context": context,
                                                "lines": [{"i": 0, "speaker": speaker, "jp": jp}],
                                            },
                                            ensure_ascii=False,
                                        ),
                                    },
                                ],
                                temperature=0.25,
                                max_tokens=600,
                                response_format={"type": "json_object"},
                            )
                            one_data = json.loads(
                                (one.choices[0].message.content or "").strip()
                            )
                            one_items = one_data.get("translations") or []
                            zh_one = _clean_text(str(one_items[0].get("zh") or "")) if one_items else ""
                            if zh_one:
                                out[i] = zh_one
                    if missing:
                        still = [i for i in missing if i not in out]
                        if still:
                            raise ValueError(f"missing translations: {still}")
                return out
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                await asyncio.sleep(min(8.0, 1.0 * (2**attempt)))
        raise RuntimeError(f"translation failed after {retries} retries: {last_exc}")


def _apply_translations(
    *,
    corpus_dir: Path,
    characters_dir: Path,
    character_id: str,
    translations: dict[tuple[str, int], str],
) -> dict[str, int]:
    dialogue = corpus_dir / "dialogue"
    stories_path = dialogue / "stories_full.jsonl"
    lines_path = dialogue / "story_lines_all.jsonl"
    scenes_path = dialogue / "multi_turn_scenes.jsonl"

    stories = _read_corpus_jsonl(stories_path)
    missing_stories: list[str] = []
    for story in stories:
        sid = str(story["story_id"])
        for line in story.get("lines", []):
            key = (sid, int(line["line_index"]))
            zh = translations.get(key)
            if not zh:
                missing_stories.append(f"{sid}:{line['line_index']}")
                continue
            line["zh_ref"] = zh
    if missing_stories:
        raise RuntimeError(
            f"translation coverage incomplete: {len(missing_stories)} missing, "
            f"first={missing_stories[:5]}"
        )
    _write_corpus_jsonl(stories_path, stories)

    all_lines = _read_corpus_jsonl(lines_path)
    for row in all_lines:
        sid = str(row["story_id"])
        idx = int(row["line_index"])
        zh = translations.get((sid, idx))
        if not zh:
            raise RuntimeError(f"story_lines_all missing translation: {sid}:{idx}")
        row["zh_ref"] = zh
    _write_corpus_jsonl(lines_path, all_lines)

    scenes = _read_corpus_jsonl(scenes_path)
    for scene in scenes:
        sid = str(scene["story_id"])
        start = int(scene.get("start_line") or 0)
        for offset, turn in enumerate(scene.get("turns") or []):
            zh = translations.get((sid, start + offset))
            if not zh:
                raise RuntimeError(
                    f"scene turn missing translation: {scene.get('id')} offset={offset}"
                )
            turn["zh_ref"] = zh
    _write_corpus_jsonl(scenes_path, scenes)

    # Also refresh the read-only character scene pack from translated corpus scenes.
    build_script = ROOT / "scripts" / "build_canon_scenes.py"
    if episodes_path := characters_dir / character_id / "canon_episodes.json":
        if episodes_path.exists():
            import subprocess

            proc = subprocess.run(
                [
                    sys.executable,
                    str(build_script),
                    "--character",
                    character_id,
                    "--corpus",
                    str(corpus_dir),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"build_canon_scenes failed: {proc.stderr}")
            print(proc.stdout.strip())
            if proc.stderr.strip():
                print(proc.stderr.strip(), file=sys.stderr)

    return {
        "stories": len(stories),
        "story_lines": sum(len(s.get("lines", [])) for s in stories),
        "story_lines_all": len(all_lines),
        "scene_turns": sum(len(s.get("turns", [])) for s in scenes),
        "scenes": len(scenes),
    }


def main() -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--character", default="fujita_kotone")
    parser.add_argument(
        "--translation-repo",
        default="data/raw_sources/gakuen-adapted-translation-data",
    )
    parser.add_argument("--cache", default="data/translations/fujita_kotone_zh.jsonl")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=28)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--translate", action="store_true")
    parser.add_argument("--rewrite", action="store_true")
    parser.add_argument("--max-stories", type=int, default=0)
    parser.add_argument("--only-story", default="")
    args = parser.parse_args()

    _load_dotenv(ROOT / ".env")
    corpus_dir = ROOT / "corpus" / args.character
    characters_dir = ROOT / "characters"
    config_path = ROOT / "configs" / "pipeline.config.yaml"
    model = args.model
    if config_path.exists():
        # Keep model arg authoritative; no YAML dependency needed.
        _ = config_path

    stories = _read_corpus_jsonl(corpus_dir / "dialogue" / "stories_full.jsonl")
    episodes_path = characters_dir / args.character / "canon_episodes.json"
    episodes: dict[str, dict[str, Any]] = {}
    if episodes_path.exists():
        ep_doc = json.loads(episodes_path.read_text(encoding="utf-8"))
        episodes = {str(e.get("story_id")): e for e in ep_doc.get("episodes", [])}

    translation_root = ROOT / args.translation_repo / "data" / "adv"
    cache_path = ROOT / args.cache
    cache = _load_cache(cache_path)
    translations: dict[tuple[str, int], str] = {}
    upstream_lines = 0
    missing_by_story: dict[str, list[dict[str, Any]]] = {}

    for story in stories:
        sid = str(story["story_id"])
        if args.only_story and sid != args.only_story:
            continue
        ref = str(story.get("source_ref") or "")
        path = translation_root / ref
        upstream: dict[int, str] = {}
        if path.exists():
            rows = _read_upstream_csv(path)
            upstream = _align_upstream(story.get("lines", []), rows)
            for idx, zh in upstream.items():
                translations[(sid, idx)] = zh
                upstream_lines += 1
        missing: list[dict[str, Any]] = []
        for line in story.get("lines", []):
            idx = int(line["line_index"])
            cached = cache.get((sid, idx))
            if idx in upstream:
                continue
            if cached and str(cached.get("zh_ref") or "").strip():
                translations[(sid, idx)] = str(cached["zh_ref"])
                continue
            missing.append(line)
        if missing:
            missing_by_story[sid] = missing

    total_lines = sum(len(s.get("lines", [])) for s in stories)
    print(
        f"[translations] stories={len(stories)} lines={total_lines} "
        f"upstream={upstream_lines} missing={sum(len(v) for v in missing_by_story.values())} "
        f"cached={len(translations) - upstream_lines}",
        file=sys.stderr,
    )

    if args.translate and missing_by_story:
        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            print("Missing DEEPSEEK_API_KEY in environment or .env", file=sys.stderr)
            return 2
        base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
        client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        system = DEFAULT_SYSTEM_PROMPT
        glossary = _load_glossary()
        if glossary:
            system += "\n\n参考专名表：" + glossary
        story_by_id = {str(s["story_id"]): s for s in stories}

        async def _run() -> None:
            targets = list(missing_by_story.items())
            if args.max_stories > 0:
                targets = targets[: args.max_stories]
            # Translate stories concurrently but batches within a story sequentially.
            tasks = []
            for sid, lines in targets:
                story = story_by_id[sid]
                # Use an episode-aware context string.
                ep = episodes.get(sid) or {}
                title = str(ep.get("title") or sid)
                summary = str(ep.get("summary") or "").strip()
                if len(summary) > 360:
                    summary = summary[:360] + "…"
                story_ctx = f"剧情标题：{title}\n剧情摘要：{summary}\n上一段已译台词会作为上下文给出，请保持人物称呼与语气连续。"
                # existing translations in this story are used as prior context
                existing = {
                    idx: zh
                    for (s_id, idx), zh in translations.items()
                    if s_id == sid
                }

                async def _one(
                    story_local: dict[str, Any] = story,
                    sid_local: str = sid,
                    lines_local: list[dict[str, Any]] = lines,
                    ctx_local: str = story_ctx,
                    existing_local: dict[int, str] = existing,
                ) -> None:
                    semaphore = asyncio.Semaphore(args.concurrency)
                    batch_size = args.batch_size
                    for start in range(0, len(lines_local), batch_size):
                        batch = lines_local[start : start + batch_size]
                        first_idx = int(batch[0]["line_index"])
                        prior = [
                            (idx, existing_local[idx])
                            for idx in range(max(0, first_idx - 2), first_idx)
                            if idx in existing_local
                        ]
                        prev_context = "\n".join(f"前文 {idx}: {zh}" for idx, zh in prior)
                        payload_lines = [
                            (
                                int(line["line_index"]),
                                str(line.get("speaker") or ""),
                                str(line.get("jp_text") or "")[:600],
                            )
                            for line in batch
                        ]
                        result = await _translate_batch(
                            client,
                            model=model,
                            system=system,
                            context=ctx_local + ("\n" + prev_context if prev_context else ""),
                            lines=payload_lines,
                            semaphore=semaphore,
                            retries=args.retries,
                        )
                        for line in batch:
                            idx = int(line["line_index"])
                            zh = result.get(idx)
                            if not zh:
                                continue
                            existing_local[idx] = zh
                            translations[(sid_local, idx)] = zh
                            _append_cache(
                                cache_path,
                                {
                                    "story_id": sid_local,
                                    "line_index": idx,
                                    "speaker": str(line.get("speaker") or ""),
                                    "jp_text": str(line.get("jp_text") or ""),
                                    "zh_ref": zh,
                                    "source": "deepseek",
                                },
                            )
                        print(
                            f"[translations] {sid_local} {min(start + batch_size, len(lines_local))}"
                            f"/{len(lines_local)}",
                            file=sys.stderr,
                        )

                tasks.append(_one())

            # Limit overall story concurrency to avoid API rate spikes.
            story_gate = asyncio.Semaphore(max(2, args.concurrency // 2))

            async def _guarded(task: Any) -> None:
                async with story_gate:
                    await task

            await asyncio.gather(*(_guarded(t) for t in tasks))

        if args.only_story or args.max_stories > 0:
            # For debug runs do not rewrite until all lines are covered.
            asyncio.run(_run())
        else:
            asyncio.run(_run())
        # Recount coverage after translation.
        missing_after = 0
        for story in stories:
            sid = str(story["story_id"])
            for line in story.get("lines", []):
                if not translations.get((sid, int(line["line_index"]))):
                    missing_after += 1
        print(f"[translations] remaining_missing={missing_after}", file=sys.stderr)
        if missing_after:
            print(
                "[translations] not rewriting corpus because some stories were skipped or failed.",
                file=sys.stderr,
            )
            return 1

    if len(translations) != total_lines:
        print(
            f"[translations] incomplete coverage: {len(translations)}/{total_lines}; "
            "rerun with --translate or --only-story",
            file=sys.stderr,
        )
        return 1

    if args.rewrite or args.translate:
        stats = _apply_translations(
            corpus_dir=corpus_dir,
            characters_dir=characters_dir,
            character_id=args.character,
            translations=translations,
        )
        print(
            f"[translations] rewrote corpus: stories={stats['stories']} "
            f"story_lines={stats['story_lines']} all_lines={stats['story_lines_all']} "
            f"scenes={stats['scenes']} scene_turns={stats['scene_turns']} "
            f"coverage=100%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
