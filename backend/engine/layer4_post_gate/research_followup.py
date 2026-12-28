"""Ground answers about a previous search without granting current-turn capabilities."""
from __future__ import annotations

import re
from typing import Any

from backend.engine.shared.config import GatesConfig
from backend.engine.shared.models import EvidenceLedger


def image_trace(ledger: EvidenceLedger, available: bool, count: int, delivered: list[str],
                answer: str = "") -> dict[str, Any]:
    reason = ""
    if available and ledger.decision.conflicts:
        reason = "conflict"
    elif len(delivered) < count:
        reason = "budget"
    labels = ledger.delivered_image_candidates
    if ledger.decision.identity == "tentative":
        labels = list(dict.fromkeys([*labels, *ledger.decision.sources.get("visual_comparison", [])]))
    return {
        "image_research_available": available,
        "image_research_delivered": bool(delivered),
        "image_research_delivered_ids": delivered,
        "image_research_drop_reason": reason,
        "image_candidate_count": len(labels),
        "image_candidate_mentioned": any(name in answer for name in labels),
    }


def _acknowledges_failure(text: str, action: str) -> bool:
    reasons = {
        "failed_format": ("格式",), "failed_format_explain": ("格式",),
        "failed_size": ("太大", "大小"), "failed_pixels": ("太大", "像素", "分辨率"),
        "failed_timeout": ("超时",), "failed_decode": ("读不", "没能读", "解码"),
        "failed_review": ("没读", "读不", "打不开", "看不"),
    }
    return (any(reason in text for reason in reasons.get(action, ()))
            and any(retry in text for retry in ("重发", "再发", "重新发", "换", "缩小", "截个图")))


def followup_issue(text: str, action: str, ledger: EvidenceLedger, rules: GatesConfig) -> str:
    if ledger.web_searched and re.search(rules.followup_denial, text):
        return "followup:denial"
    if action in {"reported_reaction", "finish_echo"} and re.search(rules.reaction_speculation, text):
        return "followup:speculation"
    if action == "self_echo" and re.search(rules.echo_redefinition, text):
        return "followup:echo_redefinition"
    if action == "peer_echo" and re.search(rules.reaction_peer_confusion, text):
        return "followup:wrong_speaker"
    if action == "photo_banter" and re.search(rules.reaction_impersonation, text):
        return "followup:photo_role"
    if action in {"hypothesis_reply", "reported_reaction", "self_echo"}:
        for sentence in re.split(rules.reaction_fragment, text):
            if re.search(rules.reaction_retelling, sentence):
                continue
            for match in re.finditer(rules.reaction_escalate, sentence):
                if not re.search(rules.reaction_distancing, sentence[:match.start()]):
                    return "followup:escalation"
    if action.startswith("failed_") and not _acknowledges_failure(text, action):
        return "followup:status"
    if action == "member_review" and re.search(rules.member_rule_leak, text):
        return "followup:rule_leak"
    if (action == "term_lookup" and ledger.web_state != "delivered"
            and not re.search(rules.web_uncertainty, text) and not re.search(rules.public_uncertain, text)):
        return "followup:term_unknown"
    if action == "unverified_review" and re.search(rules.review_experience, text):
        return "followup:experience"
    if action in {"congratulate", "wish", "comfort", "repair"}:
        if re.search(rules.social_dismiss, text):
            return "followup:dismiss"
        if action == "congratulate" and not re.search(rules.social_positive, text):
            return "followup:missing_congratulations"
        if action == "wish" and not re.search(rules.social_blessing, text):
            return "followup:missing_wish"
    if action == "encourage" and re.search(rules.followup_projection, text):
        return "followup:projection"
    if action.startswith(("image_", "previous_")):
        if action in {"previous_not_searched", "image_skipped", "image_skipped_photo"} and re.search(
                rules.followup_denial, text):
            return ""
        return "followup:status"
    return ""


def corrected_reply(action: str, ledger: EvidenceLedger, text: str, rules: GatesConfig) -> str:
    if action == "photo_banter":
        return "拿这张照片来逗我呀？"
    if action == "finish_echo":
        return "……有点可爱啦！非要我把后半句说出来呀。"
    if action == "peer_echo":
        return "你们俩这是商量好了要一起接这句呀？"
    if action == "self_echo" and re.search(rules.echo_redefinition, text):
        return "怎么把我刚才那句原封不动还给我啦！"
    if action == "self_echo":
        return "等一下，怎么单把我这句摘出来啦！"
    if action == "hypothesis_reply":
        return "真有啊？我刚才还只是随口打个比方呢。"
    if action == "reported_reaction":
        return "换成我，见面前大概也得把第一句话练上好几遍吧。"
    if action == "member_review":
        # Retain a natural leading question, not the explanation of the internal rule.
        first, mark, _ = text.partition("？")
        if mark and first.strip() and not re.search(rules.member_rule_leak, first):
            return first.strip() + mark
        return "诶，怎么啦？发生什么了，让我也听听嘛。"
    if action == "term_lookup" and ledger.web_state != "delivered":
        return "这个说法我还没核实清楚。你是在哪句话里看到的呀？"
    if action == "failed_format_explain":
        return "刚才那张确实传过来了，是我这边不支持它的格式。换成 PNG 或 JPG 就可以试试啦。"
    if action == "failed_format":
        return "图收到了，就是这个格式我打不开。能截个图重新发一下吗？"
    if action in {"failed_size", "failed_pixels"}:
        return "图是收到了，可是太大了。能缩小一点重新发吗？"
    if action == "failed_timeout":
        return "图片处理超时了，能重新发一下吗？"
    if action == "failed_decode":
        return "收到图片了，但没能读出画面。能换张截图重新发吗？"
    if action == "failed_review":
        return "图收到了，但这次没读出来。能重新发一下，或者说说图里的人做了什么吗？"
    if action == "unverified_review" and re.search(rules.review_experience, text):
        return "我还不太了解呢。你最想聊的是哪部作品呀？"
    if action == "congratulate":
        return "恭喜你呀！这下可以好好庆祝一下啦！"
    if action == "wish":
        return "祝你一切顺利！回来记得告诉我好消息呀！"
    if action == "comfort":
        return "辛苦啦。先歇一会儿吧，想说什么我都听着。"
    if action == "repair":
        return "好啦，刚才那句我收回。是我说得太重了。"
    if action == "encourage":
        parts = re.findall(r"[^。！!？?\n]+[。！!？?]?", text)
        safe = [s.strip() for s in parts if re.search(rules.followup_support, s)
                and not re.search(rules.followup_projection, s)]
        return " ".join(safe) or "给你们加油！难得去一趟，好好享受呀！"
    if action == "image_inconclusive":
        return "上张图确实搜过，不过没找到能确认出处的结果。"
    if action == "image_searched":
        return "上张图有做过图片检索，不过检索线索不能直接当成身份确认呀。"
    if action == "image_cached":
        return "上张图用的是之前保存的线索，没有重新搜。"
    if action == "image_skipped_photo":
        return "上张照片我只看了画面，没有另外搜。要找出处的话，有节目名或者画面里的字吗？"
    if action == "image_skipped":
        return "上张图没有另外做图片检索，你是想找它的出处吗？"
    if action == "image_unavailable":
        return "上张图的检索没能完成，不能说查到了。"
    if action == "image_unreadable":
        return "上张图没能读清楚，也没有拿到检索结果。"
    if action.startswith("image_"):
        return "上张图有没有实际联网，我这边确认不了。刚才说得不够清楚啦。"
    if action == "previous_unknown":
        return "上一轮有没有实际联网，我这边确认不了，先不乱说啦。"
    if action == "previous_not_searched":
        return "上一轮没有实际联网查，你想核实哪一点呀？"
    if action == "previous_cached":
        return "上一轮用的是已有资料，没有重新联网搜。"
    if action == "previous_web" or ledger.has_web_research:
        return "查过了，也有参考资料。你想让我再核对哪一点呀？"
    return "我查过了，只是还没核实到可靠的消息。你有更具体的名字或关键词吗？"
