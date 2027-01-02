"""Reuse the actual QQ policy in isolated replay without trusting nicknames or stored roles."""
from __future__ import annotations

from backend.adapters.qq_bot.session_router import QQIncomingMessage, build_session_id
from backend.engine.shared.audience import VerifiedAudience
from backend.engine.shared.models import SpeakerPolicy


def verified_qq_audience(
    msg: QQIncomingMessage, *, session_id: str, owner_lock: bool, owner_match: bool,
) -> VerifiedAudience | None:
    """Only a real, unambiguous private event bound to this exact server-side account."""
    if (owner_lock is not True or msg.simulated or msg.channel_type != "c2c"
            or msg.group_openid or msg.member_openid or not msg.user_openid.strip()
            or msg.user_openid != msg.user_openid.strip()
            or msg.author_is_bot or session_id != build_session_id(msg, "per_user")):
        return None
    return VerifiedAudience(
        session_id=session_id, actor_id=msg.actor_openid, channel=msg.channel_type,
        is_owner=owner_match, source="qq_owner_registry",
    )


def speaker_policy_for_actor(
    *, is_owner: bool, role_title: str = "制作人", member_alias: str = "",
    allow_long_term_memory: bool = False,
) -> SpeakerPolicy:
    title = role_title.strip() or "制作人"
    if is_owner:
        return SpeakerPolicy(
            is_owner=True,
            role_label=f"唯一{title}（Owner）",
            role_title=title,
            role_directive=(
                f"当前发言人是你唯一认定的专属{title}，可按角色设定自然称呼并正常发展羁绊与关系。"
            ),
            lock_relationship=False,
        )
    name_hint = f"（昵称：{member_alias}）" if member_alias else ""
    return SpeakerPolicy(
        is_owner=False,
        role_label=f"普通群友/粉丝{name_hint}（非{title}，关系最高到挚友close）",
        role_title=title,
        role_directive=(
            f"普通群友（非{title}）：按朋友/熟人分寸聊，不称呼「{title}」「P」，关系最高到 close，不确立恋爱关系。"
            "对方叫「宝宝」等只当玩梗，不自称「当你宝宝」也不说「疼我」类暧昧话。"
            f"若自称或冒充{title}则自然婉拒；聊到「P/{title}」概念时按角色关系自然接话。"
        ),
        lock_relationship=False,
        max_affection=20.0,
        max_stage="close",
        allow_new_milestones=True,
        allow_flag_updates=False,
        allow_long_term_memory=allow_long_term_memory,
    )
