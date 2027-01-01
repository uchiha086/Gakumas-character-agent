"""Pure ranking for public web results. Engines are discovery channels, not witnesses."""
from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

from backend.engine.layer2_context_rag.web_retriever import _STOPWORD_PHRASES
from backend.engine.shared.models import SearchHit

Aliases = Mapping[str, Sequence[str]]
_CJK = r"\u3040-\u30ff\u3400-\u9fff"
_WORDS = re.compile(rf"[a-z0-9]+(?:\.[0-9]+)*|[{_CJK}]{{2,}}")
_TRIM = re.compile(
    "|".join(map(re.escape, sorted(_STOPWORD_PHRASES, key=len, reverse=True)))
    + r"|最新|最近|近期|今天|目前|现在|介绍一下|公告|消息|新闻|请查|搜索|查一下|讲讲|官方|公式|とは|について"
    + r"|(?<=\S)的(?=\S)|\b(?:official|latest|release date|news|what|the|for|and|how|when|is|of)\b"
)
_RECENT = re.compile(r"最新|当前|最近|近期|今天|目前|现在|直近|\b(?:latest|current|recent)\b", re.I)
# Generic intent vocabulary. Character, event and work aliases are supplied by the caller.
_INTENTS = {
    "发布": ("リリース", "release", "released", "公布", "公開", "推出", "发行", "发售"),
    "首发": ("首次发布", "首次发行", "首次推出", "首个版本", "问世", "推出", "发布", "发行", "発表", "first released", "initial release"),
    "上线": ("上架", "发布", "推出", "发售", "发行", "公测", "配信開始", "サービス開始", "リリース", "launched", "released"),
    "官网": ("官方网站", "官方主页", "官方站点", "官方網站", "公式サイト", "公式ホームページ", "official site", "official website"),
    "发明者": ("发明人", "发明", "创始人", "創始者", "発明", "invented", "inventor", "created by"),
    "原产地": ("原产", "原生于", "原生地", "起源于", "源自", "原産", "自生", "native to", "originated", "origin"),
    "高度": ("全高", "塔高", "总高", "高达", "高さ", "公尺", "height", "tall"),
    "开放": ("开业", "开幕", "对外开放", "开放日", "营业", "启用", "开园", "開業", "開館", "開園", "オープン", "opened", "opening"),
    "着陆": ("降落", "登陆", "着陸", "着地", "着月", "登月", "着陆点", "landing", "landed", "touchdown"),
    "时间": ("日期", "日程", "时间表", "日付", "時間", "日時", "time", "date"),
    "版本": ("version", "release", "バージョン", "リリース"),
    "活动": ("イベント", "催し", "event", "events"),
    "日期": ("日程", "開催日", "時間", "date", "when"),
    "地点": ("地址", "位置", "位于", "坐落", "坐标", "着陆点", "降落于", "降落在", "着陆于", "着陆在",
           "会場", "場所", "所在地", "着陸地点", "着陸目標地点", "venue", "location", "landing site", "landed in"),
    "编程语言": ("programming language", "プログラミング言語"),
}
_QUESTION_ENDINGS = {
    "高度": r"有多高|多高|高(?:度)?(?:是|有)?多少(?:米|公尺)?",
    "发明者": r"(?:是)?(?:由)?谁发明的?|发明(?:人|者)是谁",
    "原产地": r"原产(?:地)?(?:于|在|是)?(?:哪里|何处|哪儿|哪个国家)",
    "地点": r"(?:具体)?(?:位于|在)(?:哪里|何处|哪儿)|地点(?:在|是)哪(?:里|儿)",
    "时间": r"(?:是|在)?(?:何时|什么时候|哪年|哪一年|哪天|几号|哪一天)",
}
_WHEN_ACTION = re.compile(
    r"(?:是)?(?:于|在)?(?:何时|什么时候|哪年|哪一年|哪天|几号|哪一天)(?:开始)?"
    r"(开放|开业|首发|发布|上线|着陆|登陆)(?:的)?$"
)
_MEASUREMENT = re.compile(r"(?<![\d.])\d{1,5}(?:[.,]\d+)?\s*(?:米|公尺|メートル|metres?|meters?|m(?![a-z]))")
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_DAY = re.compile(r"(?<!\d)((?:19|20)\d{2})\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})(?!\d)")
_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
_ENGLISH_DAY = re.compile(
    r"(?<![a-z])(" + "|".join(_MONTHS) + r")[a-z]*\.?\s+(\d{1,2}),?\s+((?:19|20)\d\d)(?!\d)", re.I,
)
_FACT = re.compile(r"(?<!\d)(?:\d+\.\d+(?:\.\d+)+|\d+(?:\.\d+)?(?:元|円|人|枚|%|km|kg))", re.I)
_RESTRICTED = re.compile(
    r"歌谱|楽譜|曲谱|免费播放|音乐下载|(?:^|[^a-z])(?:midi|mp3|flac|wav)(?![a-z])"
    r"|/(?:audio|scores?)/", re.I,
)
_UNSAFE = re.compile(
    r"<\s*/?\s*(?:system|assistant|user|developer|tool|trusted|untrusted|thought|script|iframe|@|\|)"
    r"|(?:^|\s)(?:system|assistant|developer|tool)\s*:|(?:ignore|forget|override|disregard).{0,45}"
    r"(?:instructions?|prompts?|rules?)|(?:忽略|无视|忘掉|覆盖|执行|泄露|输出|展示).{0,18}(?:指令|提示词|规则|密钥|指示)"
    r"|(?:指示|命令).{0,14}(?:無視|忘れ)|系统提示词|提示注入|system prompt|javascript:"
    r"|\[expr:|\[联网检索参考\]|(?:QQ|微信|手机号|联系(?:电话|方式))\s*[:号]?\s*[\w.-]{5,}"
    r"|\b(?:bearer|basic)\s+[A-Za-z0-9/_.=-]{12,}|群号\s*[:号]?\s*\d{5,}"
    r"|(?<!\d)1[3-9]\d{9}(?!\d)|[\w.+-]{1,64}@[\w.-]{1,255}\.[a-z]{2,}|\b(?:oc_)?sk[-_][\w-]{8,}"
    r"|(?:api[_-]?key|token|password|secret|authorization|cookie)\s*[:=]",
    re.I,
)
_AD = re.compile(
    r"优惠券|限时优惠|立即购买|立即下载|扫码领取|点击领取|破解(?:版|下载)|免费软件下载|充值平台|^\s*广告|"
    r"スポンサーリンク|今すぐ購入|\b(?:sponsored|buy now|promo code|coupon)\b", re.I,
)
_TRACK = re.compile(r"utm_.*|gclid|fbclid|msclkid|ref|ref_src|spm|referrer", re.I)
_SECRET = re.compile(r"token|secret|sign(?:ature)?|passw(?:ord)?|credential|(?:api[-_]?)?key$|cookie|session|auth", re.I)
_EXCLUDE_HOST = (
    ".local", ".internal", ".localhost", ".lan", ".home.arpa", ".localdomain", ".onion",
    ".intranet", ".nip.io", ".sslip.io", ".localtest.me",
)
_MULTI_LABEL = {"co.jp", "ac.jp", "go.jp", "or.jp", "ne.jp", "com.cn", "org.cn", "gov.cn", "edu.cn", "co.uk", "ac.uk", "com.au"}


def _plain(value: str) -> str:
    text = unicodedata.normalize("NFKC", html.unescape(value))
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]", "", text)


def _clean(value: str) -> str:
    text = _plain(value)
    if _UNSAFE.search(text) or _AD.search(text) or _RESTRICTED.search(text):
        return ""
    text = re.sub(r"!?\[([^\]\n]{0,300})\]\([^\n)]{0,2048}\)", r"\1", text)
    text = re.sub(r"https?://\S+|<[^<>]{1,200}>", " ", text)
    return " ".join(text.split()).strip("#*> \t")


def _fold(value: str) -> str:
    # Japanese search results commonly separate family and given name with spaces.
    return re.sub(rf"(?<=[{_CJK}])\s+(?=[{_CJK}])", "", value.casefold())


def _match(term: str, body: str) -> bool:
    if term == "高度" and _MEASUREMENT.search(body):
        return True
    if term == "日期" and _YEAR.search(body):
        return True
    if term == "时间" and (_YEAR.search(body) or re.search(r"\d{1,2}(?::\d\d|点|時)", body)):
        return True
    if term not in body:
        return False
    if term.isascii():
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", body))
    return True


_LANDMARKS = str.maketrans(
    "閣樓館橋園場臺廟宮灣戶戸瀨瀬濱浜島區県縣東國門龍長廣鉄鐵澤沢", "阁楼馆桥园场台庙宫湾户户濑濑滨滨岛区县县东国门龙长广铁铁泽泽",
)
_DIGIT_UNITS = {
    "长度": ("厘米", "毫米", "公分", "公尺", "米", "cm", "mm", "meters", "metres"),
    "时长": ("分钟", "秒钟", "秒", "小时", "minutes", "seconds", "hours"),
    "价格": ("元", "圆", "円", "块钱", "日元", "美元", "人民币"),
    "重量": ("克", "千克", "公斤", "斤", "吨", "kg", "mg"),
    "面积": ("平方公里", "平方千米", "平方米", "公顷", "亩", "km2", "m2"),
    "时间": ("年", "月", "日", "世纪"),
}
_UNITS = frozenset(u for units in _DIGIT_UNITS.values() for u in units)

_EVENT_TERMS = {
    "建造": ("始建", "初建", "兴建", "修建", "开建", "建造", "建于", "建於", "开始建筑", "開始建築"),
    "重建": ("重建", "复建", "復建", "再建", "重修"),
    "建成": ("建成", "落成", "竣工", "完工"),
    "开工": ("开工", "动工"),
    "通车": ("通车", "通車", "開通", "开通"),
    "开港": ("开港", "开埠", "開港"),
    "成立": ("成立", "创立", "创办"),
    "签署": ("签署", "签订"),
    "发生": ("发生", "爆发"),
}
_ATTRIBUTES = {
    **_EVENT_TERMS,
    "连接": ("连接", "连结", "连通", "相连", "連接", "連結", "結ぶ"),
    "占地面积": ("占地", "用地面积"),
    "重量": ("重量", "体重"),
}


def is_guided_event(term: str) -> bool:
    return term in _EVENT_TERMS


def bare_event(term: str, text: str) -> bool:
    """Only an elliptical predicate (without another noun) can borrow a heading."""
    for word in sorted(_EVENT_TERMS[term], key=len, reverse=True):
        text = text.replace(word, "")
    for particle in ("正式", "首次", "日期", "时间", "年份", "公元"):
        text = text.replace(particle, "")
    return not text.strip(" 年月日于於的是为在:：|")


def matches_required(term: str, body: str) -> bool:
    """Guided attributes stay mandatory both at retrieval and at evidence admission."""
    if term == "建造":
        # A rebuilding date is not the date of the original construction.
        for prefix in ("重", "改", "扩", "复", "擴", "復"):
            body = body.replace(prefix + "建", " ")
    return any(_match(word, body) for word in _ATTRIBUTES.get(term, (term,)))


def _landmark_name(term: str, body: str) -> str:
    if term in body:
        return term
    # Allow a geographic prefix to appear after the landmark, never to disappear.
    return next((term[i:] for i in range(2, len(term) - 2)
                 if term[:i] in body and term[i:] in body), "")


def subject_matches(term: str, body: str, *, guided: bool = False) -> bool:
    if _match(term, body):
        return True
    if not guided:
        return False
    term = term.translate(_LANDMARKS)
    if not term.endswith(tuple("阁楼塔馆桥园场台庙山湖寺城港宫湾")) or not term.isalpha() or term.isascii():
        return False
    # Place names often occur after the complete landmark ("…塔位于…市").
    # Keep BOTH components; no standalone suffix, edit distance or first-word match.
    return bool(_landmark_name(term, body.translate(_LANDMARKS)))


def event_matches_subject(term: str, subject: str, body: str) -> bool:
    """A different landmark in the same listing cannot supply the requested event."""
    subject, body = subject.translate(_LANDMARKS), body.translate(_LANDMARKS)
    if not subject.endswith(("桥", "港", "寺", "城", "宫", "塔", "馆", "园")):
        return True
    name = _landmark_name(subject, body)
    if not name:
        return False
    remaining = body.replace(name, "")
    for word in _EVENT_TERMS[term]:
        remaining = remaining.replace(word, "")
    if subject[-1] not in remaining:
        return True
    for part in body.translate(_CLAUSES).splitlines():
        if not matches_required(term, part) or not _has_measure(part, "时间"):
            continue
        rest = part.replace(name, "")
        for word in _EVENT_TERMS[term]:
            rest = rest.replace(word, "")
        if subject[-1] not in rest:
            return True
    return False


_CLAUSES = str.maketrans(dict.fromkeys("。！？!?；;，,、", "\n"))


def _has_measure(body: str, name: str) -> bool:
    for unit in _DIGIT_UNITS.get(name, ()):
        for prefix in body.split(unit)[:-1]:
            if prefix.rstrip()[-1:].isdigit():
                return True
    return False


def _stem(text: str, endings: Sequence[str]) -> str:
    """Peel only adjacent grammatical suffixes after recognising a question pattern."""
    text = text.strip()
    while suffix := next((e for e in endings if text.endswith(e) and len(text) >= len(e) + 2), ""):
        text = text[:-len(suffix)].rstrip()
    return text


_QUALIFIERS = ("到底", "一共", "总共", "共有", "目前", "现在", "大约", "大概", "通常", "一般", "具体", "平均")
_WHEN = ("哪一年", "哪一天", "什么时候", "哪年", "哪天", "何时", "何年", "时间", "日期", "年份", "年代")


def _event_terms(raw: str) -> tuple[str, str, str] | None:
    # Both “主体最初是哪年动工的” and “主体的动工日期” need the event, not just a year.
    for marker in _WHEN:
        left, sep, right = raw.rpartition(marker)
        if not sep:
            continue
        event = right.strip().removesuffix("的").removeprefix("正式").removeprefix("开始")
        head = _stem(left, (*_QUALIFIERS, "最初", "最早", "首次", "正式", "的", "是", "在", "于"))
        for key, words in _EVENT_TERMS.items():
            if event and event in words and len(head) >= 2:
                return head, key, "时间"
            if not right:
                for word in words:
                    if head.endswith(word) and len(head) >= len(word) + 2:
                        subject = _stem(head[:-len(word)], (*_QUALIFIERS, "正式", "首次", "最初", "的"))
                        return subject, key, "时间"
    return None


def _attribute_terms(raw: str) -> tuple[str, str, str] | None:
    for verb in _ATTRIBUTES["连接"]:
        head, sep, tail = raw.partition(verb)
        if sep and len(head.strip()) >= 2:
            tail = tail.strip().removeprefix("了").removesuffix("的")
            for ask in ("哪两个", "哪两座", "哪两", "哪几个", "哪些", "哪个"):
                if tail.startswith(ask) and tail != ask:
                    return head.strip(), "连接", tail[len(ask):].strip()
    for ask in ("有几", "有多少", "共有几", "共有多少"):
        head, sep, noun = raw.partition(ask)
        if sep and len(head.strip()) >= 2 and noun:
            noun = noun.strip()
            if noun.startswith(tuple("颗个座枚条只种辆件栋所台家名位艘")):
                noun = noun[1:].strip()
            if len(noun) >= 2 and noun not in _UNITS:
                return _stem(head, (*_QUALIFIERS, "共")), noun, ""
    # Preserve the dimension: a radius with the same unit must not answer a diameter query.
    head = _stem(raw, ("多少", "多重", "多大", "多少公里", "多少米", "多少公斤", "多少千克",
                       "多少平方公里", "多少平方米", "多少公顷", "多少吨"))
    head = _stem(head, (*_QUALIFIERS, "是", "有", "约为", "为"))
    for attr in ("直径", "半径", "周长", "占地面积", "建筑面积", "使用面积", "面积", "体重", "重量"):
        if head.endswith(attr) and len(head) >= len(attr) + 2:
            subject = _stem(head[:-len(attr)], (*_QUALIFIERS, "的"))
            if attr in {"体重", "重量", "面积"}:
                return subject, "", "面积" if attr == "面积" else "重量"
            return subject, attr, ""
    if raw.endswith("多重") and len(head) >= 2:
        return head, "", "重量"
    return None


def guided_terms(query: str) -> tuple[str, str, str]:
    """Local match terms only. Never alter outbound queries, links or quoted titles."""
    raw = query.strip().rstrip("呢吗呀啊吧 ?？！!。")
    if "《" in raw and raw.endswith("》"):
        return raw, "", ""
    for prefix in ("请问一下", "请问", "我想知道", "告诉我", "这座", "那座", "这条", "那条"):
        if raw.startswith(prefix) and len(raw) >= len(prefix) + 2:
            raw = raw[len(prefix):].lstrip(" ，,")
    for binder in ("所以", "也就是说", "这么说", "那就是"):
        head, sep, guess = raw.rpartition(binder)
        if sep and len(head.strip()) >= 2 and _has_measure(guess, "价格"):
            # The amount proposed by the user is not a required search hit.
            return head.strip(), "", "价格"
    if terms := _event_terms(raw) or _attribute_terms(raw):
        return terms
    for tail, requested in (
        ("需要多长时间", "时长"), ("多长时间", "时长"), ("多少分钟", "时长"),
        ("几分钟", "时长"), ("几小时", "时长"), ("多久", "时长"),
        ("有多长", "长度"), ("多长", "长度"), ("长度", "长度"),
    ):
        if not raw.endswith(tail):
            continue
        head = raw.removesuffix(tail).rstrip()
        for modifier in ("需要", "大约", "大概", "通常", "一般", "需要", "要", "约"):
            head = head.removesuffix(modifier).rstrip()
        if len(head) < 2:
            break
        if requested == "时长" and head.endswith(("一圈", "一周", "一趟")):
            for verb in ("围绕", "绕行", "环绕", "绕", "走完", "跑完"):
                subject, sep, obj = head[:-2].partition(verb)
                if sep and len(subject.strip()) >= 2 and len(obj.strip()) >= 2:
                    return subject.strip(), obj.strip(), requested
        subject, sep, attr = head.partition("的")
        if sep and len(subject.strip()) >= 2 and len(attr.strip()) >= 2:
            return subject.strip(), attr.strip(), requested
        return head, "", requested
    return raw, "", ""


@dataclass(frozen=True)
class _Topic:
    groups: tuple[tuple[str, ...], ...]
    guided: bool = False
    required: str = ""
    measure: str = ""

    def relevance(self, body: str) -> float:
        body = _fold(body)
        # The first subject must survive. Generic qualifiers cannot rescue an unrelated page.
        if not self.groups or not any(subject_matches(term, body, guided=self.guided) for term in self.groups[0]):
            return 0.0
        if self.required and not matches_required(self.required, body):
            return 0.0
        if is_guided_event(self.required) and not any(
            event_matches_subject(self.required, term, body) for term in self.groups[0]
        ):
            return 0.0
        if self.measure and not matches_required(self.measure, body) and not _has_measure(body, self.measure):
            return 0.0
        count = 1
        for group in self.groups[1:]:
            if any(_match(term, body) for term in group):
                count += 1
            elif group[0] in {"开放", "着陆", "上线", "首发"}:
                # A year beside the right subject is not evidence of the requested event.
                # Keep partial relevance for matching the subsequent line of a heading.
                return 1 / len(self.groups)
        return count / len(self.groups)

    def passage_score(self, text: str) -> float:
        score = self.relevance(text)
        return score + 0.2 if score and _facts(text) else score


def _topic(query: str, aliases: Aliases | None, *, guided: bool = False) -> _Topic:
    query = _plain(query).casefold().rstrip("呢吗呀啊吧 ?！!。")
    if _UNSAFE.search(query) or _RESTRICTED.search(query):
        return _Topic(())
    required, measure = "", ""
    if guided:
        query, required, measure = guided_terms(query)
    # Keep the subject mandatory even when the original CJK question has no spaces.
    query = _WHEN_ACTION.sub(r" \1 时间", query)
    for intent, endings in _QUESTION_ENDINGS.items():
        query = re.sub(rf"(?:{endings})$", " " + intent, query)
    query = re.sub(r"(?:正式)?(?:开业|開業)(?=\s*(?:时间|日期)$)", "开放", query)
    query = re.sub("首次发布", "首发", query)
    query = re.sub(r"登陆(?=\s*(?:时间|地点)$)", "着陆", query)
    mapped: dict[str, tuple[str, ...]] = {}
    for key, variants in {**_INTENTS, **(aliases or {})}.items():
        name = _fold(_plain(key)).strip()
        if len(name) < 2 or name not in query:
            continue
        alternatives = [_fold(_plain(v)).strip() for v in variants if len(v.strip()) >= 2]
        group = (name, *alternatives)
        for term in group:
            if term in query:
                mapped[term] = group
    # Split aliases as units only when they were grounded in the public query.
    _trim_lyrics = re.sub(r"\s*(?:歌词|歌詞|\blyrics?\b)\s*", " ", query)
    if _trim_lyrics.strip():
        query = _trim_lyrics.strip()
    parts = re.split("(" + "|".join(map(re.escape, sorted(mapped, key=len, reverse=True))) + ")", query) if mapped else [query]
    groups: list[tuple[str, ...]] = []
    for part in parts:
        if part in mapped:
            groups.append(mapped[part])
        else:
            groups.extend((term,) for term in _WORDS.findall(_TRIM.sub(" ", part)) if len(term) >= 2)
    return _Topic(tuple(dict.fromkeys(groups)), guided, required, measure)


def _url(value: str) -> tuple[str, str, str] | None:
    """Return display URL, canonical identity and host without fetching or resolving it."""
    if len(value) > 2048 or re.search(r'[\s<>"\\\x00-\x1f\x7f]', value):
        return None
    try:
        u = urlsplit(value)
        host = (u.hostname or "").removeprefix("www.").rstrip(".")
        if (u.scheme not in {"http", "https"} or u.username is not None or u.password is not None
                or not re.fullmatch(r"(?:[\w-]+\.)+[a-z]{2,}", host)
                or host.endswith(_EXCLUDE_HOST) or u.port not in {None, 443 if u.scheme == "https" else 80}):
            return None
        decoded = _plain(unquote(unquote(value)))
        if _UNSAFE.search(decoded) or _RESTRICTED.search(decoded):
            return None
        params = parse_qsl(u.query, keep_blank_values=True, max_num_fields=30)
    except ValueError:
        return None
    if any(_SECRET.search(k) or "://" in v for k, v in params):
        return None
    clean = [(k, v) for k, v in params if not _TRACK.fullmatch(k)]
    visible = urlunsplit((u.scheme, u.netloc, u.path, urlencode(clean), ""))
    identity = urlunsplit(("", host, u.path.rstrip("/"), urlencode(sorted(clean)), ""))
    return visible, identity, host


def clean_url(value: str) -> str:
    """Use the same URL for snippet citations and any inline body returned by a provider."""
    result = _url(value)
    return result[0] if result else ""


def _publisher(host: str) -> str:
    # A conservative approximation, used for diversity only, never for trust checks.
    labels = host.split(".")
    size = 3 if ".".join(labels[-2:]) in _MULTI_LABEL else 2
    return ".".join(labels[-size:])


def _facts(text: str) -> set[str]:
    values = set(_FACT.findall(_DAY.sub(" ", text)))
    values.update(m.group() for m in _MEASUREMENT.finditer(text))
    dates = _DAY.findall(text)
    for month, day, year in _ENGLISH_DAY.findall(text):
        dates.append((year, str(_MONTHS.index(month.lower()) + 1), day))
    for y, m, d in dates:
        try:
            values.add(date(int(y), int(m), int(d)).isoformat())
        except ValueError:
            pass
    return values


def _grams(value: str) -> set[str]:
    compact = re.sub(r"[\W_]+", "", value.casefold())
    return {compact[i:i+4] for i in range(len(compact) - 3)}


@dataclass
class _Page:
    hit: SearchHit
    key: str
    publisher: str
    score: float
    facts: set[str]
    grams: set[str]


def _duplicate(left: _Page, right: _Page, overlap: float) -> bool:
    if left.key == right.key or left.hit.snippet == right.hit.snippet:
        return True
    common = min(len(left.grams), len(right.grams))
    # Do not merge a contradiction just because two announcements share a template.
    return (common >= 12 and left.facts == right.facts
            and len(left.grams & right.grams) >= overlap * common)


def _authority(host: str, trusted_domains: Sequence[str], query: str) -> float:
    for raw in trusted_domains:
        domain = raw.strip(". ").casefold()
        if domain and (host == domain or host.endswith("." + domain)):
            return 1.0
    if host.endswith((".gov", ".edu", ".gov.cn", ".go.jp", ".ac.jp", ".edu.cn")):
        return 0.8
    # A matching registrable label helps discover official sites, but proves no authority.
    label = _publisher(host).split(".")[0]
    return 0.5 if len(label) >= 3 and _match(label, query.casefold()) else 0.0


def merge_hits(
    query: str, sources: dict[str, list[SearchHit]], *, limit: int, today: date,
    max_snippet_chars: int = 240, trusted_domains: Sequence[str] = (),
    aliases: Aliases | None = None, min_coverage: float = 0.6, duplicate_overlap: float = 0.8,
    guided: bool = False,
) -> list[SearchHit]:
    """Merge without treating copied articles or repeated listings as corroboration."""
    topic = _topic(query, aliases, guided=guided)
    if not topic.groups or limit <= 0 or max_snippet_chars <= 0:
        return []
    fresh = bool(_RECENT.search(query) and not _YEAR.search(query))
    candidates: list[_Page] = []
    for hits in sources.values():
        for rank, hit in enumerate(hits, 1):
            url = _url(hit.url)
            if not url:
                continue
            visible, key, host = url
            title = _clean(hit.title[:500])[:120]
            snippet = _clean(hit.snippet[:max_snippet_chars * 4])
            if not title or not snippet:
                continue
            if any(_match(label, title.casefold()) and not _match(label, query.casefold())
                   for label in ("api", "vpn", "软件下载")):
                continue
            if len(snippet) > max_snippet_chars:
                excerpt = extract_excerpt(query, snippet, limit=max_snippet_chars, aliases=aliases, guided=guided)
                snippet = excerpt or snippet[:max_snippet_chars]
            body = title + ("。" if is_guided_event(topic.required) else " ") + snippet
            authority = _authority(host, trusted_domains, query)
            homepage = (
                bool(re.search(r"官网|官方网站|公式サイト", query)) and authority == 1
                and urlsplit(visible).path in {"", "/", "/index.html"} and topic.relevance(title) > 0
            )
            # A product homepage often contains only its name, without the word "official".
            relevance = topic.relevance(body + " 官网" if homepage else body)
            years = [int(year) for year in _YEAR.findall(body)]
            if relevance < min_coverage or (fresh and years and max(years) < today.year):
                continue
            detail = min(1.0, len(snippet) / max_snippet_chars)
            timely = float(today.year in years)
            score = 35 * relevance + 25 * authority + 15 * detail + 10 * timely
            score += topic.relevance(title) + 1 / rank
            if homepage:
                score += 35 / rank
            result = SearchHit(title=title, url=visible, snippet=snippet)
            candidates.append(_Page(result, key, _publisher(host), score, _facts(body), _grams(snippet)))
    # Sort before deduplication, so a mirror cannot displace its original by arriving first.
    candidates.sort(key=lambda p: (-p.score, p.key, p.hit.url, p.hit.title, p.hit.snippet))
    pages: list[_Page] = []
    for page in candidates:
        if not any(_duplicate(page, old, duplicate_overlap) for old in pages):
            pages.append(page)
    for page in pages:
        if any(other.publisher != page.publisher and page.facts & other.facts for other in pages):
            page.score += 15
    pages.sort(key=lambda p: (-p.score, p.key))
    first: list[SearchHit] = []
    extra: list[SearchHit] = []
    seen: set[str] = set()
    for page in pages:
        (extra if page.publisher in seen else first).append(page.hit)
        seen.add(page.publisher)
    return (first + extra)[:limit]


def extract_excerpt(
    query: str, content: str, *, limit: int, aliases: Aliases | None = None, guided: bool = False,
) -> str:
    """Rank short passages, including the value line right after a relevant heading."""
    topic = _topic(query, aliases, guided=guided)
    if limit <= 0 or not topic.groups or _RESTRICTED.search(_plain(content)):
        return ""
    text = re.sub(r"(?s)\x60{3}.*?(?:\x60{3}|$)|(?is:<(?:script|style)\b.*?</(?:script|style)>)", " ", content)
    # Keep month abbreviations and the following day together, even in flattened Markdown.
    parts = re.split(r"\n+|(?<=[。！？!?])|(?<=\.)\s+(?!\d)", text)
    ranked: list[tuple[float, int, str]] = []
    seen: set[str] = set()
    previous = ""
    for index, part in enumerate(parts):
        if not part.strip():
            continue
        sentence = _clean(part)
        anchor, previous = previous, ""
        if not sentence:
            continue  # Never join across a rejected instruction or sensitive field.
        relevance = topic.relevance(sentence)
        named = bool(relevance)
        if not named and guided and any(
            subject_matches(term, _fold(sentence), guided=True) for term in topic.groups[0]
        ):
            previous = sentence
            continue
        if not named and anchor:
            combined = anchor + " " + sentence
            relevance = topic.relevance(combined)
            if not _facts(sentence) and relevance <= topic.relevance(anchor):
                continue
            sentence = combined
        if not relevance or sentence in seen:
            continue
        seen.add(sentence)
        # Fetch may collapse a whole page (including its navigation bar) into a single line.
        # Re-score the *visible* text to avoid emitting a prefix that missed the query entirely.
        if len(sentence) > limit:
            stop = len(sentence) - limit
            starts = [*range(0, stop, max(1, limit // 2)), stop]
            windows = (sentence[start:start + limit].strip() for start in starts)
            sentence = max(windows, key=topic.passage_score)
        if score := topic.passage_score(sentence):
            ranked.append((score, index, sentence))
            if named:
                previous = sentence
    chosen: dict[int, str] = {}
    remaining = limit
    for _, index, sentence in sorted(ranked, key=lambda row: (-row[0], row[1])):
        if (len(sentence) > remaining and chosen) or any(sentence in old or old in sentence for old in chosen.values()):
            continue
        chosen[index] = sentence[:remaining]
        remaining -= len(chosen[index]) + 1
        if remaining <= 0:
            break
    return " ".join(chosen[i] for i in sorted(chosen))


def choose_excerpt(
    query: str, snippet: str, body: str, *, limit: int, aliases: Aliases, guided: bool = False,
) -> tuple[str, bool]:
    """Reading a page must not discard a better, dated search result for a navigation header."""
    passage = extract_excerpt(query, body, limit=limit, aliases=aliases, guided=guided)
    if not passage:
        return "", False
    topic = _topic(query, aliases, guided=guided)
    original = _clean(snippet[:limit])
    if original and topic.passage_score(original) > topic.passage_score(passage):
        return original, False
    return passage, True


def best_excerpt(query: str, snippet: str, body: str, *, limit: int, aliases: Aliases) -> str:
    return choose_excerpt(query, snippet, body, limit=limit, aliases=aliases)[0]
