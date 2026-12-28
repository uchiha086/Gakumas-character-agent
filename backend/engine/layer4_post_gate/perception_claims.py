"""Check what the speaker affirmatively claims to have seen or looked up this turn."""
from __future__ import annotations

import re

from backend.engine.shared.models import EvidenceLedger

# Consume only first-person or subjectless openings. Searching anywhere for a verb
# also matched third-person reports, negatives, suggestions and unrelated compounds.
_OPENING = re.compile(
    r"^(?:嗯|哦|好啦|对呀|不过|但是|可|但|其实|然后)?"
    r"(?:我这边|这边|我|刚才|刚刚|刚|现在|这次|已经|早就|才|也|还|又|再|重新|仔细|帮你|去)*"
)
_QUOTED = re.compile(r'[“「『"][^”」』"\n]*[”」』"]')
_PICTURE = re.compile(
    r"图片|照片|相片|画面(?!感)|头像|表情包|自拍|(?:^|张|发|的|这|那|原|截|看|下|眼|放大)图(?!书)|图[里上中]"
)
_DESCRIPTION = re.compile(
    r"^(?:你问|我记得)?(?:刚才|之前)?(?:你发的)?(?:这张|那张|上张|上一张)?"
    r"(?:图片?|照片|截图|画面)(?:里|上|中|有|是|看起来)"
)
_SIGHT = re.compile(r"^(?:能|可以)?(?:看(?:到|见|了|过|清楚?|得见|得到)|打开|放大|重看|细看|瞄了|翻到|识别出|认出)")
_BARE = re.compile(r"了?(?:一眼|一下|一遍|一次|下)?[了呀啊啦哦呢哟嘛~～]*$")
_WEB = re.compile(
    r"^(?P<online>上网|联网|在网上|网上|从网上|在?官网)?"
    r"(?P<verb>搜索|查询|检索|查|搜|找|翻|看|刷)(?P<action>到|出|了|过)(?P<object>.*)"
)
_PUBLIC = re.compile(r"资料|新闻|网页|来源|链接|价格|报价|官网|官方|网站|公告|天气|发售|开售|网上|报道")


def image_topic(question: str) -> bool:
    # Reading the alternative text does not entail access to the underlying picture.
    subject = re.sub(r"(?:图片?|照片|截图)的?(?:说明|描述|文字版|链接|文件名)", "文字", question)
    return bool(_PICTURE.search(subject))


def _image_claim(clause: str, ledger: EvidenceLedger) -> bool:
    if ledger.can_see_image:
        return False
    if _DESCRIPTION.match(clause) and not any(im.origin == "recent" and im.visual for im in ledger.images):
        return True
    # A topical object can precede the verb ("你发的图我又看了一遍").
    obj = re.match(r"(?:你发的)?(?:这张|那张|刚才那张)?(?:图片?|照片|截图|原图)", clause)
    predicate = _OPENING.sub("", clause[obj.end():]) if obj else clause
    sight = _SIGHT.match(predicate)
    if not sight:
        return False
    tail = predicate[sight.end():].removeprefix("了")
    if obj or image_topic(tail):
        return True
    return bool(ledger.image_topic and (_BARE.fullmatch(tail) or tail.startswith(("这张", "那张"))))


def _web_claim(clause: str, ledger: EvidenceLedger) -> bool:
    match = _WEB.match(clause)
    if not match:
        return False
    result = match["action"] in {"到", "出"}
    # A lookup with no explicit object is a claim of search. Reading back a
    # message or checking one's timetable does not need a web result.
    obj = match["object"]
    if not match["online"]:
        if match["verb"] == "看" or re.search(r"聊天记录|群里|群消息|本地|课表|账本|通讯录|笔记", obj):
            return False
        if not _PUBLIC.search(obj) and (match["verb"] in {"找", "翻", "刷"} or not (result or _BARE.fullmatch(obj))):
            return False
    if ledger.has_web_research:
        return not ledger.web_searched and ledger.web_state == "delivered"
    return result or not ledger.web_searched


def detect_unsupported_claims(text: str, ledger: EvidenceLedger) -> list[str]:
    """Check clauses separately so a denial never hides a second positive claim."""
    image_bad = web_bad = False
    for raw in re.split(r"[。！!，,；;\n]+|(?<=[？?])|(?:但(?:是)?|不过|可是)(?=我)", _QUOTED.sub("…", text)):
        clause = _OPENING.sub("", raw.strip()).rstrip("？?")
        # A question mark alone can still presuppose a specific picture or person.
        if not clause or clause.endswith(("吗", "么")):
            continue
        if raw.endswith(("?", "？")) and any(q in clause for q in ("什么", "哪", "谁", "怎么", "几")):
            continue
        image_bad |= _image_claim(clause, ledger)
        web_bad |= _web_claim(clause, ledger)
        if image_bad and web_bad:
            break
    return (["image"] if image_bad else []) + (["web"] if web_bad else [])
