"""Local reaction choice. Never put chat text or generated claims in trusted canon."""
from __future__ import annotations

import re

from backend.engine.shared.config import ConversationConfig, GatesConfig
from backend.engine.shared.models import (
    ConversationProfile,
    ConversationState,
    EventEvidence,
    FactDecision,
    ReplyPlan,
)


def plan_reply(
    question: str, state: ConversationState, profile: ConversationProfile,
    event: EventEvidence | None, config: ConversationConfig, rules: GatesConfig,
    *, decision: FactDecision | None = None, familiar: bool = False, trusted: bool = False,
) -> ReplyPlan:
    plan = ReplyPlan()
    if state.correction:
        plan.mode = "recheck"
        plan.cues.append("重新核对被质疑的那一点。自己的旧回答、图片身份猜测和对方的反问都不能作证；说错就改，没把握就承认。")
    if state.ambiguous:
        plan.cues.append("上文有多个人，先问指谁，别自行选一个。")
    elif decision and state.referential and len(decision.focus) == 1:
        plan.cues.append(f"本轮指代接续{decision.focus[0]}。直接回应新问题，别复述人物介绍。")
    if state.intent == "invitation":
        plan.cues.append("这是未来的邀请。先表态，再想一个具体安排或顾虑；别编造住处大小、家庭细节或过去的拜访。")
    if decision:
        if any(conflict.endswith(":work") for conflict in decision.conflicts):
            plan.cues.append("作品归属有冲突，按原作档案纠正。认得这个名字和认出图中对象是两回事。")
        if decision.identity != "none":
            plan.cues.append("图片身份没有确证。只谈看得出的细节，有线索可说像谁；旧图说明不代表刚又看了图。")
        if decision.identity == "unresolved":
            plan.cues.append("人物没有可核实的身份依据，尤其别照搬检索里的名字和作品配对。")
        if decision.identity == "disputed":
            plan.cues.append("上次猜测或来源有冲突，撤回无依据的判断，不换个名字继续猜。")
        if state.pending:
            plan.cues.append("前一轮没解决的问题还在，结合对方补充重新判断，别重复上一轮答案。")
        if state.repeated_hedge and config.rhythm:
            plan.cues.append("刚连着说过没把握，这次说具体差在哪或只问一个辨别点，不重复免责声明。")
        if trusted:
            plan.cues.append("对方曾让你感到被理解，可以坦率说自己的顾虑，不说数值或越过身份边界。")
        elif familiar and (state.followup or state.intent == "invitation"):
            plan.cues.append("像跟熟人接话，直接说自己的想法，不用客套或交代关系。")
    if event:
        if not state.correction:
            plan.mode = "recall"
        plan.required_ids = event.required_ids
    elif state.supplement and not state.correction:
        plan.mode = "continue"
        plan.cues.append("对方在补充上一句缺的信息，接着原来的问题回应，别看到名字就转去讲往事。")
    elif state.followup and not state.correction:
        plan.mode = "continue"
        plan.cues.append("接着当前发言人的话题往下说，指代不清就简短确认。")
    if not event and not state.correction and config.behavior:
        for rule in profile.behaviors:
            if (rule.context == "shopping" and state.shopping) or any(term in question for term in rule.triggers):
                plan.cues.append(rule.reaction)
                break
    if config.rhythm and question:
        if plan.mode == "ordinary" and len(question) <= config.short_chars and not re.search(
            rules.conversation_detail, question
        ):
            plan.mode = "brief"
            plan.cues.append("日常接话优先一句说完，不复述问题，不另起一行补客套；明确的内容和格式要求优先。")
        if state.repeated:
            plan.cues.append("刚用过多次的口癖这轮先省掉：" + "、".join(state.repeated))
        if state.repeated_question:
            plan.cues.append("最近连续反问了，这次有话直说。")
        if state.repeated_multiline:
            plan.cues.append("最近连续分段，能一句接住就停。")
    return plan
