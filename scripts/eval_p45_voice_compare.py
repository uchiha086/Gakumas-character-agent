#!/usr/bin/env python3
"""Live Phase 4.5 Before-vs-After voice comparison (20 DM prompts + 5 group-chat checks).

Reads the 20 baseline user prompts & replies from data/eval_runs/human_blind_review_20261221_212633.md,
runs them against the upgraded live engine (Style-A card + de-stiffened prompt + temp 1.2
+ Dynamic Style Few-Shot RAG + multi-bubble splitter), runs 5 group-chat scenarios, and writes
a side-by-side markdown report to data/eval_runs/p45_voice_before_after.md.
"""

from __future__ import annotations

import asyncio
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.adapters.asset_loader import FileSystemAssetProvider, load_dotenv_file  # noqa: E402
from backend.adapters.canon_store import InMemoryCanonStore  # noqa: E402
from backend.adapters.deepseek_client import DeepSeekLLMClient  # noqa: E402
from backend.adapters.embedding_provider import FastEmbedProvider  # noqa: E402
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer  # noqa: E402
from backend.adapters.sqlite_store import SQLiteSessionStore  # noqa: E402
from backend.adapters.style_store import InMemoryStyleStore  # noqa: E402
from backend.engine.orchestrator import TurnOrchestrator  # noqa: E402
from backend.engine.shared.models import GroupContext, GroupMessageItem  # noqa: E402


def _configure_utf8_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def _parse_baseline_samples(md_path: Path) -> list[dict[str, str]]:
    text = md_path.read_text(encoding="utf-8")
    sections = re.split(r"(?=^## 样本 #\d+)", text, flags=re.MULTILINE)
    samples: list[dict[str, str]] = []
    for sec in sections:
        m_id = re.match(r"^## (样本 #\d+)", sec.strip())
        if not m_id:
            continue
        m_user = re.search(r"^- \*\*用户\*\*：(.+)$", sec, flags=re.MULTILINE)
        m_bot = re.search(r"^- \*\*回复\*\*：(.+)$", sec, flags=re.MULTILINE)
        if m_user and m_bot:
            samples.append(
                {
                    "label": m_id.group(1),
                    "user": m_user.group(1).strip(),
                    "before": m_bot.group(1).strip(),
                }
            )
    return samples


async def main_async() -> int:
    load_dotenv_file(ROOT)
    baseline_path = ROOT / "data" / "eval_runs" / "human_blind_review_20261221_212633.md"
    samples = _parse_baseline_samples(baseline_path)
    if not samples:
        print(f"[ERROR] No baseline samples parsed from {baseline_path}", file=sys.stderr)
        return 1

    import os

    assets = FileSystemAssetProvider(ROOT)
    cfg = assets.get_config()
    api_key = os.environ.get(cfg.pipeline.llm_provider.api_key_env, "").strip()
    if not api_key:
        print("[ERROR] DEEPSEEK_API_KEY not found", file=sys.stderr)
        return 1

    tokenizer = PerCharacterJiebaTokenizer()
    for card in assets.list_characters():
        terms: list[str] = []
        for entry in assets.get_lorebook(card.id).entries:
            terms.append(entry.title)
            terms.extend(entry.triggers)
        for ep in assets.get_canon_episodes(card.id).episodes:
            terms.extend([ep.title, *ep.entities, *ep.keywords, *ep.participants])
        for ex in assets.get_style_exemplars(card.id).exemplars:
            terms.extend(ex.trigger_keywords)
        tokenizer.load_character_terms(card.id, terms)

    embed = FastEmbedProvider(cfg.pipeline.embeddings, base_dir=ROOT)
    await embed.warmup()
    canon_store = InMemoryCanonStore(
        assets=assets,
        embedding_provider=embed,
        tokenizer=tokenizer,
        cache_dir=ROOT / cfg.pipeline.embeddings.local_cache_dir,
    )
    style_store = InMemoryStyleStore(
        assets=assets,
        embedding_provider=embed,
        tokenizer=tokenizer,
        cache_dir=ROOT / cfg.pipeline.embeddings.local_cache_dir,
    )
    await canon_store.ensure_indexed("fujita_kotone")
    await style_store.ensure_indexed("fujita_kotone")

    llm = DeepSeekLLMClient(
        api_key=api_key,
        base_url=os.environ.get("DEEPSEEK_BASE_URL") or cfg.pipeline.llm_provider.base_url,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        store = SQLiteSessionStore(Path(tmpdir) / "p45_compare.db", wal_mode=True, tokenizer=tokenizer)
        await store.initialize()
        orch = TurnOrchestrator(
            assets=assets,
            store=store,
            llm_client=llm,
            memory_store=store,
            embedding_provider=embed,
            canon_store=canon_store,
            style_store=style_store,
        )

        # Warm one shared session so Prefix Cache stabilizes naturally across turns?
        # Use fresh session per sample so each baseline first-turn matches 1:1.
        rows: list[dict[str, Any]] = []
        before_buguo = 0
        after_buguo = 0
        mainland_slang_re = re.compile(
            r"咋了|咋办|好歹|词儿|菜鸟|咱|啥|抓包|翻旧账|老实交代|打工人|摆烂|摸鱼|内卷|掉链子|微信|外卖红包"
        )
        before_slang = 0
        after_slang = 0
        total_prompt_tok = 0
        total_hit_tok = 0
        total_bubbles = 0
        multi_bubble_turns = 0
        total_bubble_chars = 0
        ttfts: list[int] = []
        style_hit_turns = 0

        for idx, smp in enumerate(samples, start=1):
            sid = f"cmp_{idx:02d}"
            await store.create_session(assets.get_initial_state("fujita_kotone", sid))
            trace: dict[str, Any] = {}
            bubbles: list[dict[str, Any]] = []
            async for evt in orch.run_turn_stream(session_id=sid, user_input=smp["user"]):
                if evt.event == "bubbles":
                    bubbles = list(evt.data.get("bubbles", []))
                elif evt.event == "trace_complete":
                    trace = evt.data

            after_text = str(trace.get("final_output", "")).strip()
            if "不过嘛" in smp["before"]:
                before_buguo += 1
            if "不过嘛" in after_text:
                after_buguo += 1
            if mainland_slang_re.search(smp["before"]):
                before_slang += 1
            if mainland_slang_re.search(after_text):
                after_slang += 1
            cm = trace.get("cache_metrics", {})
            total_prompt_tok += int(cm.get("prompt_tokens", 0))
            total_hit_tok += int(cm.get("prompt_cache_hit_tokens", 0))
            ttft = int(trace.get("latency_ms", {}).get("visible_ttft_ms", 0))
            if ttft > 0:
                ttfts.append(ttft)
            sh = trace.get("rag_retrieval", {}).get("style_exemplar_hits", [])
            if sh:
                style_hit_turns += 1
            if len(bubbles) > 1:
                multi_bubble_turns += 1
            total_bubbles += max(1, len(bubbles))
            for b in bubbles:
                total_bubble_chars += len(str(b.get("text", "")))

            rows.append(
                {
                    "label": smp["label"],
                    "user": smp["user"],
                    "before": smp["before"],
                    "after": after_text,
                    "bubbles": [str(b.get("text", "")) for b in bubbles],
                    "style_hits": [str(h.get("exemplar_id", "")) for h in sh],
                    "ttft_ms": ttft,
                }
            )
            print(f"[INFO] DM {idx:02d}/{len(samples)} done | bubbles={len(bubbles)} | style_hits={len(sh)}")

        # 5 Multi-user group chat checks
        group_cases: list[tuple[str, str, GroupContext, bool]] = [
            (
                "群聊无关闲聊（应跳过）",
                "昨晚那把排位队友太坑了",
                GroupContext(
                    mode="group",
                    group_name="初星闲聊群",
                    speaker_name="路人甲",
                    reply_to_speaker="路人乙",
                    recent_messages=[
                        GroupMessageItem(speaker_name="路人乙", content="我也是，掉分掉哭了")
                    ],
                ),
                False,
            ),
            (
                "群聊 @琴音（应回复）",
                "明天排练室几点集合呀？",
                GroupContext(
                    mode="group",
                    group_name="初星闲聊群",
                    speaker_name="粉丝小凛",
                    mentioned_bot=True,
                ),
                True,
            ),
            (
                "群聊直呼「琴音」+ 聊手毬（应回复）",
                "琴音你是不是又给手毬带便当了？",
                GroupContext(
                    mode="group",
                    group_name="初星闲聊群",
                    speaker_name="清夏",
                ),
                True,
            ),
            (
                "群聊直接回复琴音（应回复）",
                "噗，你也太护短了吧",
                GroupContext(
                    mode="group",
                    group_name="初星闲聊群",
                    speaker_name="制作人",
                    reply_to_speaker="藤田琴音",
                    recent_messages=[
                        GroupMessageItem(
                            speaker_name="藤田琴音", content="才没有偷偷多塞一块玉子烧！", is_bot=True
                        )
                    ],
                ),
                True,
            ),
            (
                "群聊冷却中低相关插话（应跳过）",
                "这杯奶茶挺甜的",
                GroupContext(
                    mode="group",
                    group_name="初星闲聊群",
                    speaker_name="路人甲",
                    recent_messages=[
                        GroupMessageItem(speaker_name="藤田琴音", content="哈？", is_bot=True),
                        GroupMessageItem(speaker_name="藤田琴音", content="真是的", is_bot=True),
                        GroupMessageItem(speaker_name="藤田琴音", content="随便啦～", is_bot=True),
                    ],
                ),
                False,
            ),
        ]

        group_results: list[dict[str, Any]] = []
        gsid = "cmp_group"
        await store.create_session(assets.get_initial_state("fujita_kotone", gsid))
        for label, text, gctx, expect_reply in group_cases:
            skipped = False
            reason = ""
            score = 0.0
            reply_text = ""
            async for evt in orch.run_turn_stream(
                session_id=gsid, user_input=text, group_context=gctx
            ):
                if evt.event == "reply_skipped":
                    skipped = True
                    reason = str(evt.data.get("reason", ""))
                    score = float(evt.data.get("score", 0.0))
                elif evt.event == "trace_complete":
                    gw = evt.data.get("group_willingness") or {}
                    reason = str(gw.get("reason", ""))
                    score = float(gw.get("score", 0.0))
                    reply_text = str(evt.data.get("final_output", "")).replace("\n", " / ")
            ok = (not skipped) == expect_reply
            group_results.append(
                {
                    "label": label,
                    "speaker": gctx.speaker_name,
                    "text": text,
                    "expect": expect_reply,
                    "actual": not skipped,
                    "score": score,
                    "reason": reason,
                    "reply": reply_text,
                    "ok": ok,
                }
            )
            print(f"[INFO] Group '{label}' -> replied={not skipped} (expect={expect_reply}) ok={ok}")

        await orch.shutdown()
        await store.close()

    cache_rate = (total_hit_tok / total_prompt_tok * 100.0) if total_prompt_tok else 0.0
    avg_bubble_chars = total_bubble_chars / total_bubbles if total_bubbles else 0.0
    avg_ttft = sum(ttfts) / len(ttfts) if ttfts else 0.0
    group_ok = sum(1 for g in group_results if g["ok"])

    lines: list[str] = [
        "# P4.5 去 AI 味与活人感专项：优化前 vs 优化后并排盲看",
        "",
        "## 汇总指标",
        "| 指标 | 优化前（P4 基线） | 优化后（P4.5 Style A + 动态语录 RAG + 拆条） |",
        "|---|---:|---:|",
        f"| 「不过嘛」出现次数（20 题） | {before_buguo} / {len(samples)} ({before_buguo/len(samples)*100:.1f}%) | {after_buguo} / {len(samples)} ({after_buguo/len(samples)*100:.1f}%) |",
        f"| 大陆方言/网梗命中次数（20 题） | {before_slang} / {len(samples)} ({before_slang/len(samples)*100:.1f}%) | {after_slang} / {len(samples)} ({after_slang/len(samples)*100:.1f}%) |",
        f"| 拆条多气泡轮次占比 | 0 / {len(samples)} (0.0%) | {multi_bubble_turns} / {len(samples)} ({multi_bubble_turns/len(samples)*100:.1f}%) |",
        f"| 平均单气泡字数 | - | {avg_bubble_chars:.1f} 字 |",
        f"| 动态语录 RAG 命中轮次 | 0 / {len(samples)} | {style_hit_turns} / {len(samples)} |",
        f"| Prefix Cache 命中率 | - | {cache_rate:.2f}% |",
        f"| 平均可见 TTFT | - | {avg_ttft:.0f} ms |",
        f"| 群聊意愿门控准确率 | N/A | {group_ok} / {len(group_results)} |",
        "",
        "## 群聊意愿门控实测（5 场景）",
        "| 场景 | 发言人 | 输入 | 预期 | 实际 | score / reason | 回复 |",
        "|---|---|---|---|---|---|---|",
    ]
    for g in group_results:
        lines.append(
            f"| {g['label']} | {g['speaker']} | {g['text']} | {'回' if g['expect'] else '潜'} | "
            f"{'回' if g['actual'] else '潜'} ({'✅' if g['ok'] else '❌'}) | "
            f"{g['score']:.2f} / `{g['reason']}` | {g['reply'] or '（已跳过）'} |"
        )
    lines.extend(["", "## 20 题优化前 vs 优化后对照"])
    for r in rows:
        b_fmt = "  **//**  ".join(r["bubbles"]) if len(r["bubbles"]) > 1 else r["after"].replace("\n", " / ")
        lines.extend(
            [
                f"### {r['label']}",
                f"- **用户**：{r['user']}",
                f"- **优化前**：{r['before']}",
                f"- **优化后（{len(r['bubbles'])} 条气泡）**：{b_fmt}",
                f"- _动态语录命中：{', '.join(r['style_hits']) or '无'} | TTFT：{r['ttft_ms']}ms_",
                "",
            ]
        )

    out_path = ROOT / "data" / "eval_runs" / "p45_voice_before_after.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote comparison report to {out_path.relative_to(ROOT)}")
    return 0


def main() -> int:
    _configure_utf8_stdio()
    return asyncio.run(main_async())


if __name__ == "__main__":
    raise SystemExit(main())
