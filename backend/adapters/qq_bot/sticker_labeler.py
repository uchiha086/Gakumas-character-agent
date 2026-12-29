"""Automatic character/subject labeling (CLIP + curated) and explicit label-based sticker matching."""

from __future__ import annotations

import re
import threading
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Any

from backend.adapters.qq_bot.sticker_policy import canonical_tag
from backend.engine.shared.config import RuntimeConfig, VisualMatchConfig

if TYPE_CHECKING:
    from backend.adapters.qq_bot.sticker_library import Sticker, StickerLibrary

_INDEX_LOCK = threading.Lock()
_INDEX_CACHE: dict[tuple[str, float, float, float, float], Any] = {}

_CANDIDATE_NAME_RE = re.compile(r"^外观候选（非确认）：([^，,]+)")
_VOCATIVE_PREFIX_RE = re.compile(
    r"^(?:(?:宝宝|宝贝|老婆|亲爱的|小可爱|老妹|前辈|老师|同学)[，,、\s]*)?"
)
_LABEL_REQUEST_RE = re.compile(
    r"^(?:/发表情\s+|(?:请|麻烦)?你?(?:也|再|能不能|可以)?(?:给我|帮我)?(?:随便|随机)?(?:来|发|给|整|挑|选|配|准备)(?:一?[个张份下])?\s*)"
    r"(?P<body1>[\u4e00-\u9fffA-Za-z0-9ぁ-んァ-ヶー]{1,12}?)(?:脸|的)?(?:表情包?|贴纸|梗图)?(?:给我)?(?:看看|试试)?[啦呀吧嘛吗啊呗!！。?？~～ ]*$"
)
_LABEL_SPLIT_RE = re.compile(r"^(.{1,8}?)的(.{1,4})$")

# Common JP/CN aliases mapped to canonical Gakumas idol names for explicit lookup.
_ALIASES: dict[str, str] = {
    "ことね": "藤田琴音",
    "琴音": "藤田琴音",
    "まお": "有村麻央",
    "麻央": "有村麻央",
    "さき": "花海咲季",
    "咲季": "花海咲季",
    "てまり": "月村手毬",
    "手球": "月村手毬",
    "手毬": "月村手毬",
    "リーリヤ": "葛城莉莉娅",
    "莉莉亚": "葛城莉莉娅",
    "莉莉娅": "葛城莉莉娅",
    "ちな": "仓本千奈",
    "千奈": "仓本千奈",
    "すみか": "紫云清夏",
    "清夏": "紫云清夏",
    "ひろ": "筱泽广",
    "筱泽广": "筱泽广",
    "りなみ": "姬崎莉波",
    "莉波": "姬崎莉波",
    "せな": "十王星南",
    "星南": "十王星南",
    "うめ": "花海佑芽",
    "佑芽": "花海佑芽",
    "みすず": "秦谷美铃",
    "美铃": "秦谷美铃",
    "つばめ": "雨夜燕",
    "燕": "雨夜燕",
}


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").strip().casefold()


def _get_visual_index(root: Path, config: VisualMatchConfig) -> Any | None:
    key = (
        str(root.resolve()),
        float(config.min_similarity),
        float(config.min_margin),
        float(config.assisted_min_similarity),
        float(config.assisted_min_margin),
    )
    with _INDEX_LOCK:
        if key in _INDEX_CACHE:
            return _INDEX_CACHE[key]
        folder = root / "data" / "models"
        if not (folder / "clip_visual_q8.onnx").is_file() or not (
            folder / "gakumas_reference.npz"
        ).is_file():
            return None
        try:
            from backend.adapters.qq_bot.visual_index import VisualIndex, load_model

            idx = VisualIndex(root, config)
            idx.model = load_model(folder / "clip_visual_q8.onnx")
            _INDEX_CACHE[key] = idx
            return idx
        except (OSError, ValueError, ImportError, RuntimeError):
            return None


def guess_label(
    root: Path | None,
    config: VisualMatchConfig | None,
    raw: bytes,
    *,
    animated: bool = False,
    curated_label: str = "",
) -> str:
    """Return a curated label or confident CLIP character name; never raises on missing models."""
    cleaned = (curated_label or "").strip()[:48]
    if cleaned:
        return cleaned
    if root is None or config is None or not raw:
        return ""
    idx = _get_visual_index(root, config)
    if idx is None or idx.model is None:
        return ""
    try:
        from backend.adapters.qq_bot.visual_index import encode

        with idx.lock:
            vec = encode(idx.model, raw, middle_frame=animated)
        cand = str(idx.candidate(vec) or "")
        if match := _CANDIDATE_NAME_RE.match(cand):
            return match.group(1).strip()[:48]
    except (OSError, ValueError, ImportError, RuntimeError):
        return ""
    return ""


def matches_label(label: str, query: str) -> bool:
    """NFKC + casefold substring match with JP/CN idol alias expansion."""
    lbl = _norm(label)
    q_raw = _norm(query)
    if not lbl or not q_raw:
        return False
    if q_raw in lbl:
        return True
    for alias, canon in _ALIASES.items():
        if _norm(alias) == q_raw and _norm(canon) in lbl:
            return True
    return False


def _has_sticker_word(text: str) -> bool:
    return text.lstrip().startswith("/发表情 ") or any(
        k in text for k in ("表情", "贴纸", "梗图")
    )


def resolve_label_request(
    cfg: RuntimeConfig, text: str, candidates: list[Sticker]
) -> str:
    """Resolve explicit label requests (e.g. '发个麻央的表情包' / '来张麻央的大笑表情包')."""
    clean = (text or "").strip()
    if not clean or not _has_sticker_word(clean):
        return ""
    if re.search(cfg.gates.sticker_exclude, clean) or re.search(
        cfg.gates.sticker_decline, clean
    ):
        return ""
    stripped = _VOCATIVE_PREFIX_RE.sub("", clean)
    m = _LABEL_REQUEST_RE.fullmatch(stripped)
    if not m:
        return ""
    body = (m.group("body1") or "").strip()
    if not body:
        return ""
    query, emotion = body, ""
    if split := _LABEL_SPLIT_RE.match(body):
        maybe_q, maybe_e = split.group(1).strip(), split.group(2).strip()
        if canon := canonical_tag(maybe_e):
            query, emotion = maybe_q, canon
    if not any(matches_label(s.label, query) for s in candidates if s.label):
        return ""
    return f"label:{query}|{emotion}" if emotion else f"label:{query}"


def filter_by_label_token(eligible: list[Sticker], token: str) -> list[Sticker]:
    """Filter eligible stickers by 'label:<query>' or 'label:<query>|<emotion>'."""
    if not token.startswith("label:"):
        return []
    rest = token[len("label:") :]
    query, _, emotion = rest.partition("|")
    matched = [s for s in eligible if matches_label(s.label, query)]
    if emotion:
        with_emotion = [s for s in matched if s.tag == emotion]
        return with_emotion or matched
    return matched


def auto_label_library(
    library: StickerLibrary,
    root: Path | None,
    config: VisualMatchConfig | None,
    curated_labels: dict[str, str] | None = None,
) -> dict[str, int]:
    """Fill missing Sticker.label entries using curated metadata first, then local CLIP."""
    known = curated_labels or {}

    def _labeler(item: Sticker, data: bytes) -> str:
        curated = known.get(item.public_key, "") if item.source == "web" else ""
        return guess_label(
            root,
            config,
            data,
            animated=(item.format == "gif"),
            curated_label=curated,
        )

    updated = library.auto_label_missing(_labeler)
    total_labeled = sum(bool(it.label) for it in library.items())
    return {"updated": updated, "total_labeled": total_labeled}
