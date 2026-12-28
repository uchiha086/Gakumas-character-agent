"""Pure helpers for safe cross-member follow-up on a preceding public group image."""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, Protocol

from backend.adapters.qq_bot.vision_caption import _PRIVATE_IMAGE
from backend.engine.layer1_perception.understanding import (
    _group_visual,
    _visible_subject,
    _visual_field,
)
from backend.engine.shared.config import RuntimeConfig
from backend.engine.shared.models import (
    GroupImageItem,
    GroupMessageItem,
    ImageEvidence,
)
from backend.engine.shared.protocols import TokenizerProtocol
from backend.engine.shared.text_utils import normalize_cjk_glyphs
from backend.engine.shared.visual_text import split_caption, split_comparison

if TYPE_CHECKING:
    from backend.adapters.qq_bot.safety_filter import QQPlatformSafetyFilter

PUBLIC_IMAGE_BACKREF_CUES: tuple[str, ...] = (
    "刚才",
    "刚刚",
    "上面",
    "前面",
    "上一条",
    "上条",
    "刚发",
    "刚贴",
    "刚传",
    "那条",
)
PUBLIC_IMAGE_DATA_QUESTION_CUES: tuple[str, ...] = (
    "什么",
    "啥",
    "多少",
    "几",
    "哪个",
    "哪天",
    "哪项",
    "哪种",
    "哪家",
    "哪款",
    "哪位",
    "哪几",
    "哪里",
    "谁",
    "一共",
    "总共",
    "合计",
    "相差",
    "差值",
    "最高",
    "最低",
    "最多",
    "最少",
    "排名",
    "比例",
    "占比",
    "写了",
    "写着",
    "标的",
    "列的",
)
PUBLIC_IMAGE_GENERIC_TERMS: frozenset[str] = frozenset(
    {
        "图片",
        "照片",
        "截图",
        "表格",
        "报表",
        "清单",
        "单子",
        "画面",
        "文字",
        "内容",
        "上面",
        "下面",
        "刚才",
        "刚刚",
        "前面",
        "那条",
        "这条",
        "这个",
        "那个",
        "到底",
        "多少",
        "什么",
        "几个",
        "哪些",
        "哪个",
        "哪天",
        "哪项",
        "卖的",
        "写的",
        "说的",
        "发的",
        "看看",
        "一下",
        "一个",
        "一张",
        "出来",
        "里面",
        "其中",
        "显示",
        "意思",
        "东西",
        "情况",
        "问题",
        "这里",
        "那里",
        "白底",
        "黑字",
        "主体",
        "正文",
    }
)


class CachedGroupImage(Protocol):
    """Minimal read-only shape of a recent-group image cache entry."""

    image_id: str
    msg_id: str
    msg_idx: str
    speaker_id: str
    speaker_name: str
    caption: str
    entities: list[str]
    timestamp: str
    origin: str


def audit_public_cached_visual(
    caption: str,
    cfg: RuntimeConfig,
    safety_filter: QQPlatformSafetyFilter,
) -> tuple[str, str]:
    """Audit a cached group caption for public reuse; returns (public_caption, match_text)."""
    raw = caption.partition("[联网检索参考]")[0].strip()
    visual, _ = split_comparison(raw)
    if not visual:
        return "", ""
    parts = split_caption(visual)
    subject_raw = parts.subject.strip()
    body_raw = parts.body.strip()
    watermark_raw = parts.watermark.strip()
    if not subject_raw and not body_raw:
        return "", ""
    subject = _visual_field(subject_raw, cfg) if subject_raw else ""
    if subject_raw and not subject:
        return "", ""
    body = _visual_field(body_raw, cfg) if body_raw else ""
    if body_raw and not body:
        return "", ""
    watermark = _visual_field(watermark_raw, cfg) if watermark_raw else ""
    if watermark_raw and not watermark:
        return "", ""
    if subject:
        if not _visible_subject(subject) and not (body and _visible_subject(body)):
            return "", ""
        if not _group_visual(
            [ImageEvidence(origin="current", visual=visual)], cfg, shared=False
        ):
            return "", ""
    elif not _visible_subject(body):
        return "", ""
    match_text = "\n".join(s for s in (subject, body) if s)
    public_caption = "\n".join(
        s
        for s in (
            f"主体外观：{subject}" if subject else "",
            f"画面文字：{body}" if body else "",
            f"水印：{watermark}" if watermark else "",
        )
        if s
    )
    if not match_text or not public_caption:
        return "", ""
    flat_public = public_caption.replace("\n", " ")
    if (
        _PRIVATE_IMAGE.search(flat_public)
        or re.search(cfg.gates.web_search_sensitive, flat_public)
        or safety_filter.check(public_caption)[0]
    ):
        return "", ""
    return public_caption, match_text


def extract_public_image_terms(
    text: str,
    char_id: str,
    cfg: RuntimeConfig,
    tokenizer: TokenizerProtocol | None,
) -> set[str]:
    """Extract >=2-char normalized content terms using existing jieba/topic-stop parsers."""
    norm = normalize_cjk_glyphs(text).casefold()
    terms: set[str] = set()
    if tokenizer is not None:
        for tok in tokenizer.segment_for_fts(char_id, norm, filter_stopwords=True):
            if len(tok) >= 2 and any(ch.isalpha() for ch in tok):
                terms.add(tok)
    for chunk in re.split(cfg.gates.group_topic_stop, norm):
        buf: list[str] = []
        for ch in chunk:
            if ch.isalnum():
                buf.append(ch)
            else:
                if len(buf) >= 2:
                    word = "".join(buf)
                    for idx in range(len(word) - 1):
                        bg = word[idx : idx + 2]
                        if any(c.isalpha() for c in bg):
                            terms.add(bg)
                buf.clear()
        if len(buf) >= 2:
            word = "".join(buf)
            for idx in range(len(word) - 1):
                bg = word[idx : idx + 2]
                if any(c.isalpha() for c in bg):
                    terms.add(bg)
    return {t for t in terms if t not in PUBLIC_IMAGE_GENERIC_TERMS}


def is_public_image_data_followup(
    text: str,
    match_text: str,
    char_id: str,
    cfg: RuntimeConfig,
    tokenizer: TokenizerProtocol | None,
) -> bool:
    """Require explicit back-reference, concrete visible-data question, and content overlap."""
    if not any(cue in text for cue in PUBLIC_IMAGE_BACKREF_CUES):
        return False
    q_check = text.replace("为什么", "").replace("为啥", "").replace("几乎", "")
    if not any(cue in q_check for cue in PUBLIC_IMAGE_DATA_QUESTION_CUES):
        return False
    is_question = (
        "?" in text
        or "？" in text
        or any(q in q_check for q in ("多少", "什么", "啥", "几", "哪", "谁"))
        or bool(re.search(cfg.gates.group_question, text))
    )
    if not is_question:
        return False
    q_terms = extract_public_image_terms(text, char_id, cfg, tokenizer)
    if not q_terms:
        return False
    img_terms = extract_public_image_terms(match_text, char_id, cfg, tokenizer)
    return bool(q_terms & img_terms)


def resolve_public_image_followup(
    *,
    text: str,
    group_recent: Sequence[GroupMessageItem],
    recent_images: Sequence[CachedGroupImage],
    char_id: str,
    cfg: RuntimeConfig,
    safety_filter: QQPlatformSafetyFilter,
    known_bot_openids: Collection[str],
    tokenizer: TokenizerProtocol | None,
) -> list[GroupImageItem]:
    """Validate and resolve a safe public single-image follow-up from the preceding live message."""
    if not text or not group_recent or not recent_images:
        return []
    if (
        safety_filter.check(text)[0]
        or re.search(cfg.gates.conversation_reset, text)
        or any(re.search(p, text) for p in cfg.gates.pre_gate.prompt_injection_patterns)
    ):
        return []
    last = group_recent[-1]
    if (
        last.source != "live"
        or last.is_bot
        or last.is_self
        or not last.speaker_id.strip()
        or last.speaker_id in known_bot_openids
        or not last.message_id.strip()
        or last.reply_to_message_id
        or last.reply_to_speaker
        or "（引用：" in last.content
    ):
        return []
    if "[附带" in last.content and "[附带1张图片]" not in last.content:
        return []
    last_text = last.content.replace("[附带1张图片]", "").strip()
    if last_text and (
        safety_filter.check(last_text)[0]
        or not _visual_field(last_text, cfg)
        or re.search(cfg.gates.web_search_sensitive, last_text)
        or re.search(cfg.gates.group_direct_call, last_text)
        or _PRIVATE_IMAGE.search(last_text)
    ):
        return []
    matched = [
        im
        for im in recent_images
        if (last.message_id and im.msg_id == last.message_id)
        or (last.msg_idx and im.msg_idx == last.msg_idx)
    ]
    if len(matched) != 1:
        return []
    candidate = matched[0]
    if (
        candidate.msg_id != recent_images[-1].msg_id
        or sum(1 for im in recent_images if im.msg_id == candidate.msg_id) != 1
        or candidate.origin == "quote"
        or not candidate.speaker_id
        or candidate.speaker_id != last.speaker_id
        or candidate.speaker_id in known_bot_openids
        or not candidate.caption.strip()
    ):
        return []
    public_caption, match_text = audit_public_cached_visual(
        candidate.caption, cfg, safety_filter
    )
    if not public_caption or not is_public_image_data_followup(
        text, match_text, char_id, cfg, tokenizer
    ):
        return []
    return [
        GroupImageItem(
            image_id=candidate.image_id,
            msg_id=candidate.msg_id,
            speaker_id=candidate.speaker_id,
            speaker_name=candidate.speaker_name,
            caption=public_caption,
            entities=list(candidate.entities),
            timestamp=candidate.timestamp,
            origin=candidate.origin,
            url="",  # never persist signed attachment URLs in traces
        )
    ]
