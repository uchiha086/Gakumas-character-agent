"""Small original QQ sticker pack, rendered locally. No character assets or remote fonts."""

from __future__ import annotations

import io
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# The outgoing tag, never the caption or a filename, is used by the selector.
CAPTIONS = {
    "问候": ("嗨呀", "你好呀", "来啦", "嗨嗨", "哈喽"),
    "晚安": ("好梦", "晚安啦", "睡啦", "明天见", "晚安"),
    "感谢": ("谢谢啦", "感恩", "谢啦", "谢谢你", "辛苦啦"),
    "庆祝": ("好耶", "撒花啦", "太好了", "耶！", "庆祝一下"),
    "加油": ("冲鸭", "加油呀", "看好你", "冲冲冲", "你可以的"),
    "大笑": ("哈哈哈", "笑飞了", "哈哈", "嘿嘿", "好好笑"),
    "夸赞": ("厉害", "好棒呀", "绝了", "真有你的", "太强啦"),
    "喜欢": ("好喜欢", "可爱", "心动", "好耶", "好可爱"),
    "得意": ("小意思", "那当然", "哼哼", "交给我", "有眼光"),
    "惊喜": ("哇哦", "天哪", "好惊喜", "居然！", "哇！"),
    "收到": ("收到", "好哒", "明白啦", "好呀", "了解"),
    "期待": ("好期待", "等你呀", "期待", "搓手手", "等不及啦"),
    "嫌弃": ("嫌弃", "噫～", "咦惹", "好油哦", "拿远点"),
    "悲伤": ("泪目", "呜呜呜", "心碎了", "哭了", "好难过"),
    "委屈": ("委屈", "可怜巴巴", "瘪嘴", "哼唧", "呜……"),
    "无语": ("无语", "……", "沉默了", "我服了", "呆住"),
    "生气": ("哼！", "气鼓鼓", "可恶", "气呼呼", "生气啦"),
    "尴尬": ("啊这", "呃……", "好尴尬", "糟糕", "装没看见"),
    "震惊": ("啊？！", "惊了", "不是吧", "等等！", "傻眼"),
    "困倦": ("困了", "哈欠", "好困哦", "睁不开", "困成一团"),
}
# Silhouettes, food-inspired palettes and accessory colors for five little mascots.
CAST = (
    ("cat", "杏仁猫", "#FFCF85", "#F38850", "#EF5C68"),
    ("bunny", "糯米兔", "#FFF9EF", "#FFABBF", "#E65B8F"),
    ("bear", "焦糖熊", "#D99767", "#FFE4BC", "#26AA9B"),
    ("panda", "芝麻团", "#FFFCED", "#554454", "#9070DA"),
    ("chick", "蛋黄啾", "#FFDF64", "#FF964D", "#ED693F"),
)
INK = "#412D3C"
MILK = "#FFFCF6"
GOLD = "#FFDD55"
SCALE = 3


def _font_file() -> str:
    for path in (
        "C:/Windows/Fonts/msyhbd.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ):
        if Path(path).is_file():
            return path
    return ""


@lru_cache(maxsize=len(CAPTIONS) * len(CAST))
def render(tag: str, variant: int) -> bytes:
    from PIL import Image as pil_image

    kind, _, fur, trim, accent = CAST[variant]
    caption = CAPTIONS[tag][variant]
    size = 384 * SCALE
    canvas = pil_image.new("RGBA", (size, size))
    draw = ImageDraw.Draw(canvas)

    def values(*coords: float) -> list[int]:
        return [round(v * SCALE) for v in coords]

    def dot(
        x: float, y: float, rx: float, ry: float, fill: str, edge: str = "", width: int = 6
    ) -> None:
        draw.ellipse(values(x - rx, y - ry, x + rx, y + ry), fill, edge or None, width * SCALE)

    def line(xy: list[int], fill: str = INK, width: int = 6) -> None:
        draw.line(values(*xy), fill, width * SCALE, joint="curve")
        for a, b in ((xy[0], xy[1]), (xy[-2], xy[-1])):
            dot(a, b, width / 2, width / 2, fill)

    def poly(xy: list[int], color: str, width: int = 5) -> None:
        draw.polygon(values(*xy), color)
        if width:
            line(xy + xy[:2], INK, width)

    def star(x: int, y: int, radius: int, color: str = GOLD, points: int = 4) -> None:
        xy = []
        for i in range(points * 2):
            a = math.pi * i / points
            r = radius if i % 2 == 0 else radius * 0.43
            xy += [round(x + math.sin(a) * r), round(y - math.cos(a) * r)]
        poly(xy, color, 3 if radius >= 11 else 0)

    def heart(x: int, y: int, r: int) -> None:
        xy = []
        for i in range(48):
            a = math.pi * i / 24
            dy = 13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a)
            xy += [round(x + r * math.sin(a) ** 3), round(y - r * dy / 16)]
        poly(xy, "#FC5B79", 4)
        dot(x - r * 0.45, y - r * 0.38, r * 0.16, r * 0.13, MILK)

    # Rounded sticker silhouette and collar.
    dot(192, 260, 92, 54, accent, INK)
    dot(192, 271, 59, 34, MILK)
    for side in (-1, 1):
        x = 192 + side * 81
        if kind == "cat":
            poly(
                [x - side * 53, 103, x + side * 4, 43, x + side * 14, 45, x + side * 31, 145],
                fur,
                7,
            )
            poly([x - side * 28, 99, x + side * 4, 63, x + side * 18, 121], "#FB927E", 0)
        elif kind == "bunny":
            dot(x - side * 26, 79, 29, 63, fur, INK)
            dot(x - side * 26, 73, 14, 38, trim)
        elif kind == "chick":
            dot(192 + side * 13, 78, 15, 25, trim, INK)
        else:
            dot(x, 101, 38, 39, trim if kind == "panda" else fur, INK)
            dot(x, 101, 23, 23, INK if kind == "panda" else trim)
    dot(192, 171, 129, 101, fur, INK, 7)
    if kind == "cat":
        for x in (168, 192, 216):
            dot(x, 91, 7, 15 if x == 192 else 11, trim)
    if kind == "bear":
        dot(192, 211, 53, 40, "#FFEBCF")
    if tag == "得意":
        line([88, 153, 296, 153], INK, 10)
    for side in (-1, 1):
        x = 192 + side * 54
        dot(192 + side * 85, 203, 22, 13, "#FF958D")
        for n in (-1, 1):
            cx = 192 + side * 85 + n * 6
            line([cx - 2, 206, cx + 2, 199], "#FFE8D5", 3)
        if kind == "cat":
            for y in (191, 206):
                line([192 + side * 111, y, 192 + side * 140, y + (y - 197) // 2], INK, 4)
        if kind == "panda" and tag != "得意":
            dot(x, 166, 33, 31, trim)
        ink = MILK if kind == "panda" else INK
        if tag == "嫌弃":
            dot(x - 5, 169, 10, 11, ink)
            line([x - 24, 151 + side * 8, x + 23, 151 - side * 8], ink, 9)
            line([x - 22, 133 - side * 3, x + 22, 129 + side * 4], INK, 5)
        elif tag == "生气":
            dot(x, 167, 13, 18, ink)
            line([x - side * 24, 155, x + side * 22, 134], INK, 11)
            line([x - side * 24, 154, x + side * 22, 133], ink, 6)
        elif tag == "无语":
            line([x - 25, 157, x + 23, 157], ink, 7)
            dot(x + 7, 169, 10, 12, ink)
        elif tag == "尴尬":
            dot(x - 6, 161, 9, 10, ink)
            line([x - side * 14, 132, x + side * 12, 141], INK, 5)
        elif tag == "震惊":
            dot(x, 156, 29, 34, MILK, INK, 5)
            dot(x, 155, 8, 11, INK)
        elif tag == "困倦":
            draw.arc(values(x - 28, 133, x + 28, 173), 20, 160, ink, 8 * SCALE)
            line([x - 12, 184, x + 12, 184], INK, 4)
        elif tag == "悲伤":
            line([x - side * 20, 117, x + side * 12, 135], INK, 5)
            for dx in (-6, 7):
                line([x + dx, 168, x + dx, 224], "#6DC6F5", 14)
            line([x + 3, 175, x + 3, 220], "#E2FAFF", 5)
            draw.arc(values(x - 25, 134, x + 25, 173), 10, 170, ink, 8 * SCALE)
        elif tag == "委屈":
            line([x - side * 17, 123, x + side * 15, 135], INK, 6)
            dot(x, 170, 25, 29, INK, ink, 3)
            dot(x - 7, 158, 10, 9, MILK)
            dot(x + 10, 167, 5, 5, MILK)
            dot(x, 189, 20, 8, "#88CDF0")
            dot(x + side * 18, 197, 8, 9, "#70BFF5", MILK, 2)
        elif tag == "得意":
            draw.rounded_rectangle(values(x - 45, 148, x + 45, 196), 15 * SCALE, INK)
            line([x - 25, 173, x - 10, 158], "#918692", 6)
        elif tag in {"晚安", "感谢"}:
            draw.arc(values(x - 22, 140, x + 22, 174), 15, 165, ink, 7 * SCALE)
        elif tag in {"庆祝", "大笑"} or (tag in {"问候", "收到", "加油"} and side == 1):
            line([x + side * 15, 149, x - side * 13, 165, x + side * 16, 177], ink, 8)
        elif tag == "喜欢":
            heart(x, 160, 24)
        elif tag in {"夸赞", "期待"}:
            star(x, 161, 26, GOLD, 5)
        else:
            dot(x, 160, 18, 23, INK if kind != "panda" else "#352330", ink, 3)
            dot(x - 5, 151, 7, 7, MILK)
            dot(x + 7, 169, 4, 4, "#FFD488")
    if tag == "悲伤":
        dot(192, 216, 27, 18, "#A7415B", INK)
        dot(192, 222, 16, 6, "#FFA2A0")
    elif tag in {"委屈", "生气"}:
        line([171, 216, 181, 209, 191, 214, 201, 209, 213, 216], INK, 5)
    elif tag == "嫌弃":
        draw.arc(values(164, 197, 222, 235), 188, 349, INK, 6 * SCALE)
    elif tag == "无语":
        line([173, 208, 211, 208], INK, 6)
    elif tag == "尴尬":
        draw.arc(values(166, 172, 218, 210), 25, 155, INK, 6 * SCALE)
    elif tag == "困倦":
        dot(192, 212, 13, 18, "#BC627F", INK)
        dot(211, 229, 9, 15, "#ABEDFF", INK, 3)
    elif tag == "震惊":
        dot(192, 216, 24, 23, "#652F52", INK)
        dot(192, 226, 12, 6, "#FF97AE")
    elif tag == "惊喜":
        dot(192, 208, 16, 21, "#FF8687", INK)
    elif tag in {"大笑", "问候", "庆祝", "加油"}:
        dot(192, 211, 32, 30, "#8C3C4F", INK)
        dot(192, 225, 18, 9, "#FF98A3")
    elif kind == "chick":
        dot(192, 205, 22, 14, trim, INK, 5)
    else:
        for x in (181, 203):
            draw.arc(values(x - 12, 189, x + 12, 212), 0, 180, INK, 5 * SCALE)

    if tag == "庆祝":
        poly([146, 84, 179, 18, 213, 80], accent)
        line([169, 57, 190, 57], GOLD, 8)
        dot(179, 18, 10, 10, GOLD, INK, 3)
        for x, y in ((25, 162), (64, 41), (301, 46), (336, 112), (52, 225), (338, 216)):
            line([x, y, x + 9, y - 11], accent if y % 2 else "#20BAA6", 8)
    if tag == "生气":
        for sx in (-1, 1):
            for sy in (-1, 1):
                line(
                    [
                        317 + sx * 7,
                        80 + sy * 30,
                        317 + sx * 13,
                        80 + sy * 13,
                        317 + sx * 30,
                        80 + sy * 7,
                    ],
                    "#DE3C48",
                    8,
                )
        for y in (92, 112, 133):
            line([48, y, 26, y - 14], "#DE3C48", 6)
    elif tag == "悲伤":
        for x, y, r in [(313, 70, 28), (337, 72, 19), (292, 72, 17)]:
            dot(x, y, r, r, "#8292BF")
        for x in (300, 324, 343):
            line([x, 110, x - 9, 130], "#509CD7", 7)
        for x in (30, 50):
            line([x + 10, 125, x, 144], "#509CD7", 7)
    elif tag == "委屈":
        for x, y in ((43, 147), (340, 129)):
            dot(x, y, 12, 15, "#79C8FF", INK, 3)
            dot(x - 3, y - 4, 4, 4, MILK)
    elif tag == "嫌弃":
        for x in (233, 250, 267):
            line([x, 91, x, 117], "#735E97", 6)
        for x, y in ((40, 175), (33, 158), (34, 140)):
            line([x, y, x + 16, y], "#735E97", 5)
    elif tag == "无语":
        for x in (163, 192, 221):
            dot(x, 45, 8, 8, INK, MILK, 2)
    elif tag == "尴尬":
        for x, y, r in ((290, 104, 19), (330, 128, 11)):
            poly([x, y - 2 * r, x - r, y, x + r, y], "#7FDBFA", 0)
            dot(x, y, r, r, "#7FDBFA")
            dot(x - 4, y, 4, 6, MILK)
    elif tag == "震惊":
        for side in (-1, 1):
            for n in range(3):
                x = 192 + side * (119 + n * 17)
                y = 127 - 24 * (2 - n)
                line([x, y, x + side * 21, y - 27], INK, 8)
    elif tag in {"晚安", "困倦"}:
        dot(316, 67, 39, 39, "#737ACB", INK, 5)
        dot(316, 67, 25, 25, GOLD)
        dot(328, 58, 23, 23, "#737ACB")
        for x, y in ((46, 61), (70, 28)):
            line([x - 11, y, x + 11, y, x - 11, y + 20, x + 11, y + 20], INK, 5)
    elif tag == "大笑":
        for x in (49, 335):
            dot(x, 151, 15, 20, "#7BDDFF", INK, 4)
            dot(x - 4, 146, 5, 7, MILK)
    elif tag == "惊喜":
        for x, y in ((49, 105), (326, 61)):
            line([x, y - 30, x, y], INK, 17)
            line([x, y - 30, x, y], GOLD, 8)
            dot(x, y + 18, 9, 9, GOLD, INK, 4)
    elif tag in {"喜欢", "感谢"}:
        heart(50, 111, 25)
        heart(316, 57, 30)
    else:
        star(51, 111, 23)
        star(322, 73, 26, accent if tag == "夸赞" else GOLD)
        star(348, 121, 12, MILK)
    # Raised paw, clasped paws or cheering fists, depending on the speech act.
    for side in (-1, 1):
        raised = tag in {"庆祝", "加油"} or (side == 1 and tag in {"问候", "收到", "夸赞"})
        clasp = tag in {"期待", "喜欢", "感谢", "晚安", "委屈", "困倦"}
        x = 192 + side * (119 if raised else (29 if clasp else 77))
        y = 217 if raised else (254 if clasp else 271)
        if raised:
            line([192 + side * 67, 279, x, y], INK, 54)
            line([192 + side * 67, 279, x, y], fur, 42)
        dot(x, y, 32, 32, fur, INK)
        if raised and kind != "chick":
            dot(x, y + 6, 13, 9, "#FA968D")
            for dx in (-14, 0, 14):
                dot(x + dx, y - 10 + (4 if dx else 0), 5, 5, "#FA968D")
    if tag == "感谢":
        heart(192, 257, 29)
    if tag == "期待":
        star(191, 260, 22)
    if tag in {"晚安", "困倦"}:
        draw.rounded_rectangle(values(52, 271, 332, 319), 22 * SCALE, "#AAACF1", INK, 6 * SCALE)

    name = _font_file()
    if name:
        font = ImageFont.truetype(name, (60 if len(caption) <= 3 else 52) * SCALE)
        for width, color, fill in ((12, MILK, MILK), (6, INK, MILK)):
            draw.text(
                (192 * SCALE, 330 * SCALE),
                caption,
                fill,
                font,
                anchor="mm",
                stroke_width=width * SCALE,
                stroke_fill=color,
            )
    buf = io.BytesIO()
    canvas.resize((384, 384), Image.Resampling.LANCZOS).save(buf, "PNG")
    return buf.getvalue()
