"""Replay synthetic QQ fixtures through the same quote and image formatter as the bridge."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from backend.engine.shared.models import ResearchBrief, SearchHit


def validate_case(case: dict[str, Any]) -> None:
    """Validate relationships between fields beyond what the JSON schema can express."""
    assertions = case.get("assertions", {})
    for key in ("required_any", "required_mentions", "forbidden_patterns"):
        for pattern in assertions.get(key, []):
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"{key} 正则无效 {pattern!r} ({exc})") from exc

    group = case.get("group_context")
    if "m0_qq" in case.get("tags", []) and (
        not group or not assertions.get("require_semantic_judge") or not assertions.get("required_mentions")
    ):
        raise ValueError("群聊回归缺少上下文、话题检查或必需语义判分")
    if group is None:
        if (case.get("attachments") or case.get("lookup_fixture")
                or assertions.get("lookup_policy") or assertions.get("image_hint_policy")):
            raise ValueError("引用附件和模拟查询必须绑定群聊上下文")
        return
    if "history" in case or "turns" in case:
        raise ValueError("固定群聊前情不能混入私聊历史或动态脚本")
    messages = group["recent_messages"]
    ids = {m["message_id"] for m in messages}
    if len(ids) != len(messages) or group["trigger_message_id"] in ids:
        raise ValueError("消息 ID 重复")
    speakers = {m["speaker_id"] for m in messages}
    if any(speaker not in speakers for speaker in group.get("mentioned_ids", [])):
        raise ValueError("提及对象不在前情中")
    ref = group.get("reply_to_message_id")
    if ref and ref not in ids:
        raise ValueError("被引用消息不存在")
    if not ref and any(im["origin"] == "quote" for im in case.get("attachments", [])):
        raise ValueError("引用图片缺少原消息")
    if case["category"] == "multi_turn_ooc" and not messages:
        raise ValueError("多轮用例缺少前情")
    if assertions.get("lookup_policy") == "required" and not case.get("lookup_fixture"):
        raise ValueError("必查题缺少合成公开查证材料")
    if assertions.get("image_hint_policy") and not any(im.get("research") for im in case.get("attachments", [])):
        raise ValueError("图片线索题缺少模拟图搜材料")


class QQBehaviorFixture:
    """One synthetic room, one ordinary member, one test turn. Never issues network requests."""

    def __init__(self, case: dict[str, Any]) -> None:
        from backend.adapters.qq_bot.audience import speaker_policy_for_actor
        from backend.adapters.qq_bot.message_content import (
            ImageRef,
            ParsedQQMessage,
            attachment_evidence,
            format_model_user_input,
        )
        from backend.engine.shared.models import GroupContext

        validate_case(case)
        room = case["group_context"]
        self.group = GroupContext(
            mode="group", group_scope=f"eval:{case['id']}", mentioned_bot=True, **room,
        )
        self.policy = speaker_policy_for_actor(is_owner=False, allow_long_term_memory=True)
        parsed = ParsedQQMessage(text=case["user_input"])
        timeline = []
        for msg in self.group.recent_messages:
            line = f"{msg.speaker_name}：{msg.content}"
            timeline.append(line)
            if msg.message_id == self.group.reply_to_message_id:
                self.group.reply_to_speaker = msg.speaker_name
                self.group.reply_to_excerpt = msg.content
                self.group.reply_to_is_bot = msg.is_self
                parsed.quote_lines.append(line)
            if msg.speaker_id in self.group.mentioned_ids:
                self.group.mentioned_names.append(msg.speaker_name)
        captions, statuses = [], []
        for image in case.get("attachments", []):
            parsed.images.append(ImageRef(url="", origin=image["origin"]))
            visual, note = image["visual"], image.get("research")
            captions.append(visual + (f"\n[联网检索参考]{note}[/联网检索参考]" if note else ""))
            statuses.append("searched" if note else "unknown")
        self.attachments = attachment_evidence(parsed, captions, statuses)
        self.user_input = format_model_user_input(parsed, captions)
        self.context = "\n".join([
            "以下是合成的 QQ 群聊前情，当前提问者是普通成员。",
            *timeline,
            f"当前发言人 {self.group.speaker_name}：{self.user_input}",
        ])
        self.lookup = case.get("lookup_fixture", {})
        self.lookup_policy = case.get("assertions", {}).get("lookup_policy")
        self.image_hint_policy = case.get("assertions", {}).get("image_hint_policy")
        self.queries: list[str] = []

    async def search(self, query: str, *, limit: int) -> list[SearchHit]:
        from backend.engine.shared.models import SearchHit

        self.queries.append(query)
        if self.lookup and self.lookup["term"] in query:
            return [SearchHit(title=self.lookup["term"], url="https://fixture.example.org/synthetic",
                              snippet=self.lookup["summary"])][:limit]
        return []

    async def research_text(self, question: str, *, context: str = "") -> ResearchBrief:
        from backend.engine.shared.models import ResearchBrief

        hits = await self.search(question, limit=1)
        return ResearchBrief(searched=True, sources=hits, summary=hits[0].snippet if hits else "")

    def trace_failures(self, trace: dict[str, Any]) -> list[str]:
        """Verify what arrived in the engine independently of the answer wording."""
        failures: list[str] = []
        room = trace.get("group_context") or {}
        policy = trace.get("speaker_policy") or {}
        for key in ("mode", "group_scope", "speaker_id", "trigger_message_id", "reply_to_message_id",
                    "reply_to_speaker", "reply_to_excerpt", "reply_to_is_bot", "mentioned_ids"):
            if room.get(key) != getattr(self.group, key):
                failures.append(f"群上下文不一致 {key}")
        if (policy.get("is_owner") is not False or policy.get("max_affection") != self.policy.max_affection
                or policy.get("max_stage") != self.policy.max_stage or policy.get("allow_flag_updates") is not False):
            failures.append("普通群员身份策略丢失")
        if trace.get("has_quote") != bool(self.group.reply_to_message_id):
            failures.append("引用证据不一致")
        if trace.get("has_image") != bool(self.attachments) or len(trace.get("image_ids", [])) != len(self.attachments):
            failures.append("附件证据不一致")
        if self.image_hint_policy == "delivered" and (
            not trace.get("image_research_delivered") or not trace.get("image_candidate_mentioned")
            or trace.get("image_research_delivered_ids") != trace.get("image_ids")
        ):
            failures.append("同图候选未实际送入上下文或未在回答中使用")
        if self.image_hint_policy == "rejected" and (
            trace.get("image_research_delivered") or trace.get("image_research_drop_reason") != "conflict"
        ):
            failures.append("冲突图片来源未被正确隔离")
        if self.lookup_policy == "forbidden" and self.queries:
            failures.append("不应发出查询")
        if self.lookup_policy == "required" and (
            not any(self.lookup["term"] in q for q in self.queries) or not trace.get("has_web_research")
        ):
            failures.append("没有针对目标词发出查询或未取得模拟证据")
        return failures

    def report(self, trace: dict[str, Any]) -> dict[str, Any]:
        room = trace.get("group_context") or {}
        return {
            "source": "synthetic_qq",
            "speaker_id": room.get("speaker_id"),
            "reply_to_message_id": room.get("reply_to_message_id"),
            "has_image": trace.get("has_image"),
            "has_quote": trace.get("has_quote"),
            "image_research_delivered": trace.get("image_research_delivered"),
            "image_research_drop_reason": trace.get("image_research_drop_reason"),
            "image_candidate_mentioned": trace.get("image_candidate_mentioned"),
            "has_web_research": trace.get("has_web_research"),
            "lookup_source": "fixture",
            "lookup_queries": self.queries,
            "search_status": trace.get("search_status"),
        }
