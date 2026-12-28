"""Conservative appearance hints for fictional subjects in a labelled gallery."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from backend.engine.shared.visual_text import split_caption

_FICTION = re.compile(
    r"插画|动漫|动画|二次元|漫画|游戏|卡通|[Qq]版|手绘|渲染|3[Dd]少女|玩偶|公仔|娃娃|手办|立牌|布偶|人偶"
)
_UNSAFE = re.compile(r"真人|自拍|写真|cosplay|人脸|合影|不同角色|不同人物|两名|多人|两位|两个女孩", re.I)
_HAIR = re.compile(
    r"(金棕|棕金|亚麻|红棕|银白|蓝绿|[粉红蓝绿黄金银白黑灰橙棕紫青茶])"
    r"(?:黄色?|色|发色)?(?:的)?(?:波波头|齐耳)?(?:齐肩|短|长|卷|直|双马尾|双麻花辫|头)?[发髮](?!饰|夹|带|圈|箍|绳|卡)|"
    r"(金|粉|银|红棕|棕|灰|紫|青|橙|亚麻)(?:色)?(?:双(?:马尾|麻花辫)|高马尾|侧发髻)"
)
_EYES = re.compile(r"(蓝绿|[蓝绿棕紫红黑金灰])色?(?:的)?(?:眼睛|瞳孔|眼瞳|眼|瞳)")
_STYLES = {
    "双麻花辫": r"双(?:侧|低)?(?:麻花|编发)?辫|两(?:条|根|股|侧).{0,5}(?:麻花辫|编发|辫子|低辫)",
    "双马尾": r"双马尾|两(?:条|束)马尾",
    "侧发髻": r"侧发髻|侧边丸子头",
    "高马尾": r"高马尾",
    "短发": r"短发|短髮|短直发|波波头|齐耳发|齐耳短发",
    "长发": r"长发|长髮|长直发|披肩发",
}
_DISTINCTIVE = {"双麻花辫", "双马尾", "侧发髻", "高马尾"}


@lru_cache(maxsize=4)
def _profiles(root: Path) -> tuple[tuple[str, str, str], ...]:
    try:
        rows = json.loads((root / "shared_canon/visual_profiles.json").read_text(encoding="utf8"))
        return tuple((row["name"], row["hair"], row["feature"]) for row in rows)
    except (OSError, ValueError, TypeError, KeyError):
        return ()


def fictional_subject(visual: str) -> bool:
    subject = split_caption(visual).pictured
    return bool(_FICTION.search(subject) and not _UNSAFE.search(subject))


def _colors(text: str) -> set[str]:
    return {a or b for a, b in _HAIR.findall(text.replace("粉紫", "粉"))}


def appearance_candidate(root: Path, visual: str) -> str:
    """Use the subject only. Generic haircuts also need a matching independent feature."""
    parts = split_caption(visual)
    subject = parts.subject
    if not fictional_subject(visual) or re.search(r"不确定|无法辨认|看不清|并非|不是|没有.{0,4}辫", subject):
        return ""
    colors = _colors(subject)
    if len(colors) != 1:
        return ""
    eyes = set(_EYES.findall(subject.replace("蓝紫", "蓝")))
    styles = {style for style, pattern in _STYLES.items() if re.search(pattern, subject)}
    names = []
    for name, hair, feature in _profiles(root):
        if not colors.intersection(_colors(hair)):
            continue
        style_match = next((style for style in styles if style in hair), "")
        expected = set(_EYES.findall(feature))
        stylized = bool(re.search(r"[Qq]版|卡通|表情包|贴纸", subject))
        if eyes and expected and eyes.isdisjoint(expected) and not stylized:
            continue
        if styles and not style_match:
            continue
        if style_match in _DISTINCTIVE or (style_match and eyes.intersection(expected)) or (
            not expected and feature and feature in subject and "无" + feature not in subject
        ):
            names.append(name)
    return names[0] if len(names) == 1 else ""


def enrich_comparison(root: Path, visual: str, comparison: str) -> str:
    """A weak hint is never a confirmed label or a substitute for contradictory evidence."""
    if not fictional_subject(visual):
        return ""
    candidate = appearance_candidate(root, visual)
    if comparison.startswith("外观候选（非确认）"):
        if candidate and candidate not in comparison:
            return "参考图匹配不足，外观与图库排序冲突。"
        return comparison
    if candidate and "冲突" not in comparison:
        return f"外观候选（非确认）：{candidate}，仅外观特征相似，不能据此确认身份。"
    return comparison
