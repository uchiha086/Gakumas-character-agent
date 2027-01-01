"""Structural parsing of untrusted QQ captions, including older unlabelled transcripts."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.engine.shared.config import RuntimeConfig
    from backend.engine.shared.models import ImageEvidence

# These are caption field delimiters, independent of the character and the language of the work.
_HEADING = re.compile(
    r"(?:【|\[)?(画面主体|主体外观|画面描述|主体|可辨文字|可见文字|图中文字|画面文字|文字转录|正文|"
    r"发布者(?:账号)?|(?:原)?作者(?:账号)?|画师|绘师|イラスト|发帖人|账号|昵称|署名|底栏|点赞|转发者|(?:底部|版权|作品)?水印|版权标识)(?:】|\])?[：:]"
)
_HANDLE = re.compile(r"(?<![A-Za-z0-9])[@＠][\w.-]+")
_SOURCES = re.compile(r"[（(]来源[：:]\s*(.*?)[）)]?\s*$", re.S)
_FIGURE = r"(?:动漫|卡通|动画|二次元|毛绒|[Qq]版)?(?:人物|角色|玩偶|公仔|娃娃|手办|人偶|布偶|立牌|人像|人脸|真人|肖像)"
_ABSENT_FIGURES = re.compile(
    rf"(?:没有|无|未见|未出现|不含|看不到)(?:任何|明显的?|其他|可见的?)?{_FIGURE}(?:(?:或是?|、|和|及|与){_FIGURE})*"
)
_PERSON = re.compile(rf"{_FIGURE}|少女|少年|女孩|男孩|女生|男生|女子|男子|小孩|偶像|自拍|合影|双马尾|头发|短发|长发")


@dataclass(frozen=True)
class CaptionParts:
    subject: str
    publisher: str
    watermark: str
    body: str
    author: str = ""

    @property
    def pictured(self) -> str:
        """Keep positive subject cues. A chart labelled '无人物或玩偶' isn't a toy."""
        return _ABSENT_FIGURES.sub("", self.subject)

    @property
    def has_figure(self) -> bool:
        return bool(_PERSON.search(self.pictured))

    @property
    def public(self) -> str:
        return "\n".join(s for s in (
            self.subject,
            "画面文字：" + self.body if self.body else "",
            "水印：" + self.watermark if self.watermark else "",
        ) if s)


def split_comparison(text: str) -> tuple[str, str]:
    """Return the visual caption and its separate gallery hint after lookup markers are removed."""
    visual = text.strip()
    if not visual.startswith(("外观候选（非确认）", "参考图匹配不足")):
        return visual, ""
    fields = visual.split(maxsplit=1)
    # A truncated hint alone cannot stand in for the pictured subject.
    return (fields[1], fields[0]) if len(fields) == 2 else ("", "")


def split_caption(text: str) -> CaptionParts:
    """Account metadata may not become a pictured person's name or a retrieval keyword."""
    fields: dict[str, list[str]] = {k: [] for k in ("subject", "publisher", "author", "watermark", "body")}
    part = "subject"
    for line in text.partition("[联网检索参考]")[0].splitlines():
        chunks = _HEADING.split(line)
        for idx in range(0, len(chunks), 2):
            if idx:
                heading = chunks[idx - 1]
                if heading in {"主体", "画面主体", "主体外观", "画面描述"}:
                    part = "subject"
                elif "水印" in heading or heading == "版权标识":
                    part = "watermark"
                elif "文字" in heading or heading == "正文":
                    part = "body"
                elif "作者" in heading or heading in {"画师", "绘师", "イラスト", "署名"}:
                    part = "author"
                else:
                    part = "publisher"
            value = chunks[idx].strip(" -·\t，,；;")
            if not value:
                continue
            field = part
            if _HANDLE.search(value):
                # Preserve a preceding independent description on a single line.
                head, sep, tail = value.rpartition("。")
                if head and sep and not _HANDLE.search(head):
                    fields[field].append(head + sep)
                    value = tail
                field = "author" if part == "author" else "publisher"
            elif value.startswith(("©", "©️", "ⓒ")):
                field = "watermark"
            if value:
                fields[field].append(value)
        if part in {"publisher", "author", "watermark"}:
            part = "body"
    return CaptionParts(**{k: "\n".join(v) for k, v in fields.items()})


def split_sources(text: str) -> tuple[str, list[str]]:
    match = _SOURCES.search(text)
    if not match:
        return text, []
    return text[:match.start()].strip(), [s.strip() for s in match[1].split("、") if s.strip()]


def clean_data(s: str, cfg: RuntimeConfig, limit: int = 100) -> str:
    s = re.sub(cfg.gates.v6_marker, "", s)
    return re.sub(cfg.gates.v6_sensitive, "…", s).replace("\n", " ").strip()[:limit]


def _visual_field(value: str, cfg: RuntimeConfig) -> str:
    text = " ".join(value.split())
    if any(
        re.search(pattern, text)
        for pattern in (
            cfg.gates.group_visual_unsafe,
            cfg.gates.group_motive_exclude,
            cfg.gates.v6_sensitive,
            cfg.gates.memory_unsafe,
            *cfg.gates.pre_gate.prompt_injection_patterns,
        )
    ):
        return ""
    return clean_data(text, cfg, cfg.pipeline.understanding.group_visual_field_chars)


def _visible_subject(subject: str) -> bool:
    detail = "".join(c for c in subject if c.isalnum()).removeprefix("一张")
    if not detail or detail in {"图", "图片", "截图", "照片", "表情包", "画面", "未知", "无"}:
        return False
    return not any(
        word in subject
        for word in ("看不清", "没看清", "无法看清", "未能识别", "无法识别", "识别失败", "无法读取")
    )


def _group_visual(images: list[ImageEvidence], cfg: RuntimeConfig, shared: bool) -> str:
    """Keep related actions and captions together. Never pass search results or account metadata."""
    rows = []
    for i, im in enumerate(images, 1):
        if (shared and im.origin != "current") or im.research_status.startswith("unreadable"):
            continue
        parts = im.parts
        subject = _visual_field(parts.subject, cfg)
        if not subject or (shared and not _visible_subject(subject)):
            continue
        body = _visual_field(parts.body, cfg)
        label = "引用图" if im.origin == "quote" else "图"
        prefix = f"{label}{i}：" if len(images) > 1 else ""
        rows.append(prefix + subject + (" 画面文字：" + body if body else ""))
    return "\n".join(rows)
