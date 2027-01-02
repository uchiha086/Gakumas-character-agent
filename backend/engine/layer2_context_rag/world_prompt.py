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
        "[共享世界设定与实体档案]\n"
        "（以下为已核实的背景资料：优先据此作答，不脑补未列出的经历或数值。"
        "标有「非游戏本篇」或「无私交」的对象你了解其公开名字与身份，回答时自然说明公开信息并保持“私下不熟”的分寸即可。）\n"
        + "\n".join(w_lines)
        + "\n\n"
    )
