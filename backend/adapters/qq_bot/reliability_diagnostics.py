"""Bounded public view of web checks. Never copy claims, snippets or source URLs here."""

from __future__ import annotations

import math
import re
from typing import Any, get_args

from backend.engine.shared.config import ReliabilityMode
from backend.engine.shared.models import TurnTrace

FIELD_NAMES = {
    "date": "日期", "time": "时间", "price": "价格", "version": "版本", "url": "链接",
    "location": "地点", "quote": "引文", "number": "数值", "general": "其他事实",
}
ISSUE_NAMES = {
    **{"unsupported_" + k: v + "缺少依据" for k, v in FIELD_NAMES.items() if k != "general"},
    "unverified_official": "官方身份未证实", "false_read": "误称读过正文", "false_search": "误称已搜索",
    "invalid_url": "链接无效", "uncertain_claim": "说法尚未证实",
    "wrong_scope": "适用范围不符", "contradiction": "说法与资料矛盾", "trimmed": "资料被裁剪",
    "review_unavailable": "核验不可用", "untrusted_source": "来源不可信", "conflict": "来源冲突",
    "missing": "缺少依据", "unknown": "无法判断", "stale": "资料过期",
}
_COVERAGE = ("full", "partial", "missing", "conflict", "stale", "unknown", "not_checked", "trimmed")
_ACTIONS = ("not_checked", "pass", "observe", "repair", "withhold")
_SOURCE_KINDS = ("snippet", "inline", "fetch", "brief", "weather", "image", "local", "canon")
_QUALITY = ("off_topic", "empty", "budget", "timeout", "unavailable", "insufficient")
_SCOPE = {
    "手机", "手机端", "手机版", "手游", "移动版", "移动端", "电脑", "电脑端", "电脑版", "PC", "PC版", "PC端",
    "iOS", "Android", "安卓", "苹果", "日服", "国服", "国际服", "台服", "港服", "日本", "中国", "全球",
    "月卡", "年卡", "月费", "年费", "单月", "全年", "标准版", "普通版", "豪华版", "限定版",
    "开售", "发布", "公告", "公测", "上线", "发售", "预售", "活动", "开始", "结束", "截止",
    "更新", "着陆", "开放", "iOS版", "安卓版", "Steam版", "主机版", "网页版", "Switch版",
    "正式版", "稳定版", "测试版", "体验服", "测试服", "预览版", "开发版", "抢先体验", "公测版", "内测版",
    "季卡", "周卡", "次卡", "永久卡", "半年卡", "基础版", "高级版", "旗舰版",
    "普通票", "学生票", "成人票", "儿童票", "早鸟票", "单日票", "双日票", "原价", "折后价", "现价",
    "电视剧", "电影", "动画", "动漫", "漫画", "小说", "游戏", "剧场版", "音乐专辑", "舞台剧",
    "韩服", "美服", "欧服", "港澳台服", "全球服", "亚服", "日本区", "中国区", "日区", "国区", "美区",
    "港区", "台区", "欧区", "日本版", "国行版", "海外版", "国际版", "日本地区", "大陆地区", "北美服",
    "东南亚服", "港台服", "中国大陆",
}


def _items(value: Any) -> list[Any]:
    return value[:24] if isinstance(value, list) else []


def _id(value: Any) -> bool:
    return type(value) is int and 0 < value <= 999


def _domain(value: Any) -> str:
    if (isinstance(value, str) and len(value) <= 253
            and re.fullmatch(r"(?:[a-zA-Z0-9-]{1,63}\.)+[a-zA-Z]{2,63}", value)
            and not re.search(r"\d{7}|[a-zA-Z0-9]{30}", value)):
        return value.lower()
    return ""


def feed_reliability(trace: TurnTrace | None) -> dict[str, Any]:
    research = trace.rag_retrieval.retrieval_status.get("research") if trace else None
    if not isinstance(research, dict):
        return {}
    fields = public_reliability(research.get("reliability"), summary=True)
    if research.get("quality") in _QUALITY:
        fields["quality"] = research["quality"]
    return fields


def public_reliability(value: Any, *, summary: bool = False) -> dict[str, Any]:
    """A missing historical record or invalid status must never become a successful check."""
    if not isinstance(value, dict) or not value:
        return {}
    result: dict[str, Any] = {}
    if summary and value.get("quality") in _QUALITY:
        result["quality"] = value["quality"]
    for key, allowed in (("mode", get_args(ReliabilityMode)), ("coverage", _COVERAGE), ("action", _ACTIONS)):
        v = value.get(key)
        if isinstance(v, str) and v in allowed:
            result[key] = v
    if not result:
        return {}
    if result.get("mode") in (None, "off") or result.get("coverage") in (None, "not_checked"):
        result["action"] = "not_checked"
    results = [code for code in _items(value.get("issue_codes")) if isinstance(code, str) and code in ISSUE_NAMES]
    result["issue_codes"] = list(dict.fromkeys(results))
    ms = value.get("review_ms")
    if isinstance(ms, (int, float)) and not isinstance(ms, bool) and 0 <= ms < 3600000 and math.isfinite(ms):
        result["review_ms"] = round(ms, 3)
    if summary:
        return result
    result["sources"] = [
        {"id": source["id"], "domain": _domain(source.get("domain")),
         "kind": source["kind"] if source.get("kind") in _SOURCE_KINDS else "unknown",
         "delivered": source.get("delivered") is True}
        for source in _items(value.get("sources")) if isinstance(source, dict) and _id(source.get("id"))
    ]
    result["fields"] = []
    for row in _items(value.get("fields")):
        if not isinstance(row, dict) or not isinstance(row.get("name"), str) or row["name"] not in FIELD_NAMES:
            continue
        state = row.get("status")
        field = {
            "name": row["name"],
            "status": state if state in ("supported", "missing", "stale", "conflict", "trimmed") else "unknown",
            "source_ids": [n for n in _items(row.get("source_ids")) if _id(n)],
        }
        scope = row.get("scope")
        if isinstance(scope, str) and len(scope) <= 40 and all(s in _SCOPE for s in scope.split("/")):
            field["scope"] = scope
        result["fields"].append(field)
    return result
