"""Render the gated shared-world selection in the trusted canon section."""

from __future__ import annotations

from html import escape

from backend.engine.shared.models import WorldCanonSelection


def _render_world_canon_section(world_canon: WorldCanonSelection | None) -> str:
    if world_canon is None or world_canon.is_empty():
        return ""
    w_lines: list[str] = []
    for fact in world_canon.facts:
        lbl = world_canon.fact_labels.get(fact.id, "游戏本篇")
        w_lines.append(f"- [{lbl}] {escape(fact.fact_text, quote=False)}")
    if world_canon.relations:
        rel_items = []
        for r in world_canon.relations:
            scope = (
                f"（{escape(r.time_scope, quote=False)}）"
                if r.time_scope and r.time_scope != "通用"
                else ""
            )
            rel_items.append(f"- {escape(r.fact_text, quote=False)}{scope}")
        w_lines.append("相关实体关系：\n" + "\n".join(rel_items))
    for ev in world_canon.events:
        lbl = world_canon.event_labels.get(ev.id, "角色亲历")
        w_lines.append(
            f"- [{lbl}] {escape(ev.title, quote=False)}：{escape(ev.summary, quote=False)}"
        )
    if world_canon.context_entities:
        ent_items = [
            f"- {escape(ent.name_zh, quote=False)}（{escape(ent.name_ja, quote=False)}）："
            f"{escape(world_canon.entity_labels.get(ent.id, ''), quote=False)}"
            for ent in world_canon.context_entities
            if world_canon.entity_labels.get(ent.id)
        ]
        if ent_items:
            w_lines.append("本轮相关人物的角色视角定位：\n" + "\n".join(ent_items))
    return (
        "[共享世界设定与实体档案（已核实 Pack 硬事实）]\n"
        "（使用规则：优先依据此处事实与关系，不要脑补未列出的制度/身世/亲属；"
        "标为漫画线/四格线等非游戏本篇的内容不要当成当前游戏路线的亲历；"
        "“官方档案数值”不要无故背诵；角色仅听说或不熟的对象不得装作私下熟识；"
        "标为非角色亲历的剧情梗概不得说成“我当时在场”。"
        "特别注意：‘非游戏本篇’和‘无私交’标签只是禁止你编造游戏本篇现实里的私下交往，"
        "绝不代表你没听过这个名字或不知道对方是谁——下方列出的人物公开简介就是回答‘认识吗/是谁’的依据，"
        "被问到时请直接用你的口吻说出他的名字、身份和出处（可自然点明《GOLD RUSH》等作品名），"
        "再带一句‘私下没怎么打交道’之类的分寸即可，绝不要答成‘没听过/想不起来’，也不要把写明的汉字改读成别的字。）\n"
        + "\n".join(w_lines)
        + "\n\n"
    )
