"""Local reaction choice. Never put chat text or generated claims in trusted canon."""
from __future__ import annotations

from backend.engine.layer1_perception.group_focus import GroupFocus
from backend.engine.layer1_perception.private_voice import PrivateFrame
from backend.engine.layer2_context_rag.public_facets import PublicFacets
from backend.engine.shared.config import ConversationConfig, GatesConfig
from backend.engine.shared.models import (
    ConversationProfile,
    ConversationState,
    EventEvidence,
    FactDecision,
    GroupContext,
    ReplyPlan,
)


def plan_reply(
    question: str, state: ConversationState, profile: ConversationProfile,
    event: EventEvidence | None, config: ConversationConfig, rules: GatesConfig,
    *, decision: FactDecision | None = None, familiar: bool = False, trusted: bool = False,
    private_intent: str = "", private_serious: bool = False, private_cross_day: bool = False,
    private_chat: bool = False, reading: PrivateFrame | None = None, group_chat: bool = False,
    ledger_visual: str = "",
) -> ReplyPlan:
    plan = ReplyPlan()
    if state.correction:
        plan.mode = "recheck"
        plan.cues.append("对方纠正或澄清了，痛快改口接新话，别再坚持上一轮的误会。")
    if state.ambiguous:
        plan.cues.append("上文有多个人，不确定就简短问一下指谁。")
    if decision and decision.local_candidate:
        subject = "你自己（可以用第一人称说有点像我）" if decision.is_self_candidate else decision.local_candidate
        plan.cues.append(f"图中主体可能像{subject}，按看得出的特征自然回应。")
    elif decision and decision.identity_question and decision.identity in {"unresolved", "disputed"}:
        plan.cues.append("认不准图中人物就直说，别硬编名字。")
    if event:
        if not state.correction:
            plan.mode = "recall"
        plan.required_ids = event.required_ids
    elif state.supplement and not state.correction:
        plan.mode = "continue"
    elif state.followup and not state.correction:
        plan.mode = "continue"
    return plan


def group_cues(focus: GroupFocus, now_text: str, action: str = "") -> list[str]:
    cues = []
    if focus.summary or focus.time_topic:
        cues.append("当前本地时间" + now_text + "。按群友原话整理，区分发言时间、事件报告、转述和建议。"
                    "按发言当天解释相对日期，未注明的日期、时区或上下午不猜。群聊不是官方核实。"
                    "找不到就说可见范围有限，不断言没人提过。")
    if focus.ambiguous_time:
        cues.append("这是时间补充。先接住新信息，没明确上午或下午时不算过去多久。")
    if focus.correction or focus.time_topic:
        cues.append("自己的旧回答不能作证。以原消息和最新补充为准，有遗漏就认，不把补充者当成之前的提问者。")
    if focus.numeric:
        cues.append("先区分每日总量、单轮时长、分数门槛和加时条件；保留单位与严格不等号，未知区间不自行推断。")
    if focus.scope.match:
        cues.append("只评价点名者本人在本群说过的可见原话。挑一句具体回应，引用里的话不算本人说的。"
                    "没有符合的发言或同名无法区分就请对方引用原话，不推断性格。")
    elif focus.target and action != "member_review":
        cues.append("接着这次点名的人聊，围绕群里实际发生的事。")
    elif focus.subject and not focus.target and not action:
        cues.append("分清当前的你、被评价者和转述者；别人夸第三方不是夸你。问身份直接答，评价先说个人感受。"
                    "不熟就确认名字，不编职业或把近似姓名当同一人。")
    if focus.emotion:
        cues.append("优先回应这句情绪。引用只用来理解缘由，不重答旧问题，不责怪对方换话题。")
    return cues


def apply_facets(plan: ReplyPlan, facets: PublicFacets) -> None:
    if not facets.active:
        return
    plan.interpretation = ""
    if facets.literal:
        plan.cues.append(f"保留提问原词「{facets.literal}」。同音词含义不同。若有歧义，按原字面说你的理解或简短确认，不代猜动机。")
    if facets.subject:
        plan.cues.append("活动名称沿用对方输入。怀疑写错先确认，别直接换成另一个名字。")
    if facets.choice:
        plan.cues.append("先像平常聊天那样说自己愿不愿、怎么取舍。把对方给的金额与赠品当成假设。")
    if facets.benefits:
        plan.cues.append("具体权益和价格只按实际提供的资料说，不代替主办方承诺。缺活动名时问清哪一场。")


def apply_reaction(
    plan: ReplyPlan, action: str, bucket: str, group: GroupContext | None, rules: GatesConfig,
) -> None:
    if action in {"self_echo", "peer_echo", "hypothesis_reply", "reported_reaction",
                  "finish_echo", "term_followup", "quote_review", "screenshot_review", "self_wording"}:
        # A paraphrase of a quoted joke can incorrectly turn it into a fresh question.
        plan.interpretation = ""
    plan.cues.extend(followup_cues(action))


def followup_cues(action: str) -> list[str]:
    if action.startswith("failed_") and action != "failed_review":
        reason = {"format": "格式不支持", "format_explain": "格式不支持", "pixels": "像素过多", "size": "文件太大",
                  "decode": "画面解码失败", "timeout": "处理超时"}.get(action[7:], "读取失败")
        return [f"图片已收到，{reason}。简短说明原因并建议换截图。"]
    requests = {
        "failed_review": "收到了图但未能读取，请对方重发或描述一下。",
    }
    if action in requests:
        return [requests[action]]
    if action == "encourage":
        return ["现在的请求是给对方打气。直接送祝福；你没核实到的信息不等于参加者没弄清楚，不要质疑他们的准备。"]
    if action.startswith(("image_", "previous_")):
        status = {
            "image_searched": "做过图片检索，不据此确认身份",
            "image_inconclusive": "搜过图片，未确认出处",
            "image_cached": "沿用图片缓存，未重新搜",
            "image_skipped_photo": "只看了照片，未另外搜",
            "image_skipped": "未另外检索图片",
            "image_unavailable": "图片检索未完成",
            "image_unreadable": "未读清图片，无检索结果",
            "previous_web": "已联网，有参考资料",
            "previous_inconclusive": "已联网，未核实",
            "previous_cached": "沿用缓存，未重新联网",
            "previous_not_searched": "未联网",
        }.get(action, "无法确认是否实际联网")
        return [f"用户在问上一轮有没有实际搜索。上轮情况为{status}。只解释处理状态，不重复描述图像或要求重发。"]
    if action == "retry_event":
        return ["用户补充了刚才查询的活动名。回答能核实的部分，区分题名的意思和查证过的详情。"]
    return []
