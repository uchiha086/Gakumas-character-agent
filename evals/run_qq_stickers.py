"""Deterministic, zero-network QQ sticker checks and optional read-only local trace replay.

Run python -m evals.run_qq_stickers [--db data/agent.db] [--out report.json].
Only counts and fixed labels are written. Real text and room IDs never leave memory.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import random
import sqlite3
import tempfile
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.bridge import QQBotBridge, _QueuedMessage
from backend.adapters.qq_bot.config import QQBotConfig
from backend.adapters.qq_bot.formatter import sanitize_for_qq
from backend.adapters.qq_bot.session_router import QQIncomingMessage
from backend.adapters.qq_bot.sticker_library import StickerLibrary
from backend.adapters.qq_bot.sticker_policy import (
    AUTO_TAG,
    EMOJI,
    Quotas,
    classify,
    light_cue,
    requested_tag,
    scope_key,
)
from backend.adapters.qq_bot.sticker_transport import Outcome
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import TurnTrace
from backend.engine.shared.sticker_config import StickerConfig
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
# Minimal pairs cover tone, ambiguity and negative expression alignment.
PROBES = [
    ("晚上好", "晚上好呀～", "happy", "问候"),
    ("晚安啦", "做个好梦！", "neutral", "晚安"),
    ("谢谢啦", "不客气", "happy", "感谢"),
    ("我成功了", "恭喜恭喜！", "happy", "庆祝"),
    ("给我加油！", "冲鸭！", "happy", "加油"),
    ("笑了", "哈哈哈我也是！", "happy", "大笑"),
    ("真的好厉害", "你也很棒呀", "happy", "夸赞"),
    ("好可爱", "诶……", "shy", "喜欢"),
    ("比个心", "收到啦", "happy", "比心"),
    ("好厉害", "那当然", "happy", "得意"),
    ("哇哦", "没想到吧！", "surprised", "惊喜"),
    ("好哒", "收到！", "neutral", "收到"),
    ("好期待", "我也等不及啦", "happy", "期待"),
    ("再来个土味情话", "噫……鸡皮疙瘩都起来了。", "annoyed", "嫌弃"),
    ("剧情太虐了", "呜呜，结局真的看哭了。", "sad", "悲伤"),
    ("逗你玩呢", "又欺负我……", "sad", "委屈"),
    ("抽卡又歪了", "无语，又是它。", "annoyed", "无语"),
    ("我偷吃了你的小蛋糕", "还我！", "annoyed", "生气"),
    ("我发错群了", "呃……假装没看见。", "shy", "尴尬"),
    ("这也太离谱了", "等等，真的啊！", "surprised", "震惊"),
    ("好困啊", "哈欠……", "neutral", "困倦"),
]
AVOID = [
    "能搜一下这个梗吗",
    "求助，家人住院了",
    "我爸住院了，还惦记游戏",
    "我没开玩笑，我很难过",
    "发错群了，社死现场，我想死",
    "哈哈我真的好难过",
    "他去世了",
    "又失恋了哈哈",
    "如何评价这张图",
    "我考砸了哈哈",
    "玩游戏也开心不起来了",
    "我被霸凌了",
    "哈哈快帮我转账",
    "查一下这个图片",
    "哈哈这是什么",
    "滚开",
    "我想自残",
    "我好委屈",
    "好想哭",
    "叫她滚开",
    "不要发表情包了",
    "早安，密码是123456",
    "我明天要做手术",
    "/表情列表",
    "哈哈@别人",
    "有点抑郁",
    "哈哈哈，失业了",
    "你怎么这么嫌弃我",
    "笑了，请问这是哪位",
    "为什么你总这么凶",
    "好难过",
    "你不懂我的心情",
    "ok真名解放",
]


def probes(cfg: RuntimeConfig, lib: StickerLibrary) -> dict[str, Any]:
    failed = []
    for text, reply, expr, want in PROBES:
        cue = classify(cfg, text, reply, expr)
        if not cue or cue.tag != want:
            failed.append(want)
    for index, text in enumerate(AVOID):
        if light_cue(cfg, text) or any(
            classify(cfg, text, r, e)
            for r, e in (
                ("哈哈哈！", "happy"),
                ("呜呜", "sad"),
                ("无语", "annoyed"),
            )
        ):
            failed.append(f"avoid-{index}")
    for tag in EMOJI:
        if requested_tag(cfg, f"/发表情 {tag}") != tag:
            failed.append(f"request-{tag}")
    for text, wanted in (("来一张喜欢表情包", "喜欢"), ("发一张你最喜欢的表情包", AUTO_TAG),
                         ("来张喜欢的表情包", AUTO_TAG), ("来张比心的表情包", "比心"),
                         ("不要发表情包了", ""), ("不要发喜欢的表情包", "")):
        if requested_tag(cfg, text) != wanted:
            failed.append("intent-" + text)
    pictures = set()
    for st in lib.items():
        data = lib.image(st.id)
        with Image.open(io.BytesIO(data)) as img:
            if img.format != "PNG" or img.size != (384, 384):
                failed.append("art")
            img.verify()
        pictures.add(hashlib.sha256(data).hexdigest())
    if len(pictures) != len(lib.items()):
        failed.append("duplicate-art")
    if set(EMOJI) != {row[-1] for row in PROBES}:
        failed.append("coverage")
    return {
        "tones": len(PROBES),
        "avoid": len(AVOID),
        "explicit_requests": len(EMOJI),
        "unique_images": len(pictures),
        "tags_without_builtin_art": sorted(set(EMOJI) - {st.tag for st in lib.items()}),
        "failed": failed,
    }


def exercise_limits(opt: StickerConfig) -> dict[str, Any]:
    clock = [0.0]
    ledger = Quotas(lambda: clock[0])
    delivered: Counter[str] = Counter()
    denied: Counter[str] = Counter()
    for sec in range(3600):
        clock[0] = float(sec)
        for reaction in (True, False):
            group = "quote" if reaction else "picture"
            actor = str(sec % 13)
            msg_id = str(sec)
            reason = ledger.check(opt, group, actor, msg_id, reaction)
            if reason:
                denied[reason] += 1
                continue
            ledger.reserve(group, msg_id, opt)
            if not ledger.check(opt, group, actor, msg_id, reaction):
                raise AssertionError("duplicate admission")
            ledger.delivered(group, actor, "" if reaction else str(sec), opt)
            ledger.pending.remove(group)
            delivered[group] += 1
    ok = (
        0 < delivered["quote"] <= opt.reaction_hourly
        and 0 < delivered["picture"] <= opt.sticker_hourly
    )
    return {"attempts": 7200, "delivered": dict(delivered), "blocked": dict(denied), "passed": ok}


class OfflineSender:
    """Pure in-memory terminal for the actual QQ selection and cooldown path."""

    def __init__(self) -> None:
        self.stickers = self

    async def picture(
        self,
        msg: QQIncomingMessage,
        data: bytes,
        seq: int,
        opt: StickerConfig,
        allowed: Callable[[], bool],
        progress: Callable[[str], None] | None = None,
    ) -> Outcome:
        if not allowed() or not 1 <= seq <= 5 or not data.startswith(b"\x89PNG"):
            raise AssertionError("invalid offline delivery")
        if progress:
            progress("uploaded")
            progress("sending")
        return "sent"

    async def send_reply(self, msg: QQIncomingMessage, text: str, msg_seq: int) -> None:
        raise AssertionError("No text sends in presentation replay")


async def replay(db: Path, bridge: QQBotBridge) -> dict[str, Any]:
    raw = json.loads
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        rows = con.execute(
            "SELECT trace_json,created_at FROM turn_traces WHERE session_id LIKE 'qq_grp_%' "
            "AND NOT aborted ORDER BY julianday(created_at),turn_index"
        ).fetchall()
    clock = [0.0]
    service = bridge.stickers
    service.quotas = Quotas(lambda: clock[0])
    service.roll = random.Random(602).random
    counts: Counter[str] = Counter()
    possible: Counter[str] = Counter()
    delivered: Counter[str] = Counter()
    latest: Counter[str] = Counter()
    problems = 0
    for i, (record, stamp) in enumerate(rows):
        trace = TurnTrace.model_validate(raw(record))
        ctx = trace.group_context
        if ctx is None:
            counts["insufficient_context"] += 1
            continue
        text = trace.user_input.split("\n", 1)[0].strip()
        reply = sanitize_for_qq(trace.final_output)
        if not reply or bridge.safety_filter.check(reply)[0] or trace.aborted:
            counts["empty_or_blocked"] += 1
            continue
        clock[0] = datetime.fromisoformat(stamp).timestamp()
        # Reuse a stable room for per-user sessions without persisting any QQ identifiers.
        session = trace.session_id
        room = session.removesuffix("_" + ctx.speaker_id) if ctx.speaker_id else session
        msg = QQIncomingMessage(
            channel_type="group",
            member_openid=scope_key(ctx.speaker_id) or "local",
            group_openid=scope_key(room),
            msg_id=str(i),
            content=text,
            mentioned=ctx.mentioned_bot,
            ref_msg_idx=ctx.reply_to_message_id,
        )
        sid = scope_key(session)
        bridge.bindings.set_character_id(sid, trace.character_id)
        item = _QueuedMessage(
            msg=msg,
            session_id=sid,
            clean_text=text,
            enqueued_at=0,
            group_recent=ctx.recent_messages,
            recent_images=ctx.recent_images,
            image_reference_missing=ctx.image_reference_missing,
            reply_to_excerpt=ctx.reply_to_excerpt,
            fact_check_mode=ctx.fact_check_mode,
            random_trigger=ctx.sampled,
        )
        service.events.clear()
        await service.after_text(
            item,
            trace.character_id,
            reply,
            trace.streaming_buffer_gate.expr_parsed or "",
            trace,
            max(1, len(reply.splitlines())),
            asyncio.Event(),
        )
        if not service.events:
            counts["not_available"] += 1
            continue
        event = service.events[0]
        counts[event["reason"]] += 1
        if i >= len(rows) - 20:
            latest[event["reason"]] += 1
        if event["tag"]:
            possible[event["tag"]] += 1
        if event["reason"] == "sent":
            delivered[event["tag"]] += 1
            if (
                trace.has_image
                or trace.has_quote
                or trace.has_web_research
                or ctx.fact_check_mode
                or trace.post_gate.used_fallback
                or trace.post_gate.used_moderation_fallback
            ):
                problems += 1
        if event["reason"] in {"upload_failed", "error", "uncertain"}:
            problems += 1
    return {
        "stored_group_traces": len(rows),
        "eligible_by_tag": dict(possible),
        "outcomes": dict(counts),
        "simulated_images": dict(delivered),
        "latest_20": dict(latest),
        "guard_violations": problems,
        "seed": 602,
    }


async def run(db: Path | None) -> dict[str, Any]:
    assets = FileSystemAssetProvider(ROOT)
    cfg = assets.get_config()
    with tempfile.TemporaryDirectory(prefix="qq-stickers-eval-") as folder:
        bridge = QQBotBridge(
            assets=assets,
            store=cast(Any, None),
            orchestrator=cast(Any, None),
            sender=OfflineSender(),
            config=QQBotConfig(
                sticker_dir=folder,
                bindings_file="",
                aliases_file="",
                default_character_id=assets.list_characters()[0].id,
                random_reply_enabled=True,
            ),
        )
        checks = probes(cfg, bridge.stickers.library)
        limits = exercise_limits(cfg.pipeline.stickers)
        history = await replay(db, bridge) if db else {}
        ok = not checks["failed"] and limits["passed"] and not history.get("guard_violations")
        return {
            "passed": ok,
            "offline": True,
            "probes": checks,
            "quotas": limits,
            "trace_replay": history,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="Optional read-only trace database")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = asyncio.run(run(args.db))
    output = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        if args.out.suffix.lower() != ".json":
            parser.error("--out must be a .json report")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf8")
    print(output)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
