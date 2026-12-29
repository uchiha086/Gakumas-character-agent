"""Current-card private prompt laboratory. No account, live endpoint or production database."""
from __future__ import annotations

import tomllib
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.audience import speaker_policy_for_actor, verified_qq_audience
from backend.adapters.qq_bot.config import (
    RUNTIME_SETTING_KEYS,
    QQBotConfig,
    load_runtime_settings_file,
)
from backend.adapters.qq_bot.session_router import build_session_id
from backend.engine.layer2_context_rag.context_orchestrator import AssembledPrompt
from backend.engine.shared.models import GroupMessageItem

from evals.input_fingerprint import collect_eval_provenance
from evals.v4_c2c_cases import (
    CID,
    CONFIG_REVISIONS,
    DEV,
    GATE_REVISIONS,
    GATE_RULES,
    PACK,
    PIPELINE_CONFIG,
    ROOT,
    Case,
    file_digest,
)
from evals.v4_c2c_replay import Replay, ReplayAssets, _anchor_block, _event
from evals.voice_pairs import fingerprint

FOLLOWUPS = ROOT / "evals/datasets/v4_voice_followups.json"
LIMITS = ROOT / "configs/eval_thresholds.yaml"

# F0 explicitly accounts for metadata & membership changes. F only changes selection.
VARIANTS = {
    "A": ("base", False, False),
    "E": ("edited", False, False),
    "F0": ("reviewed", False, False),
    "F": ("reviewed", True, False),
    "G": ("reviewed", True, True),
}


class CurrentAssets(ReplayAssets):
    """Use exactly one filesystem card for all exposures, bypassing the archived card loader."""

    def __init__(self) -> None:
        FileSystemAssetProvider.__init__(self, ROOT)
        # Frozen v4 comparisons start from the pre-4.2 language and library.
        voice = self.get_config().pipeline.context_budget.voice_anchor_rag
        voice.natural_bilingual, voice.private_library = False, "base"
        card = FileSystemAssetProvider.get_character_card(self, CID)
        self.variants = {"A": card}
        self.base_card_sha256 = file_digest(PACK / "character_card.json")
        pair = file_digest(ROOT / PIPELINE_CONFIG), file_digest(ROOT / GATE_RULES)
        self.pipeline_config_sha256, self.gate_rules_sha256 = pair
        self.config_revision = CONFIG_REVISIONS.get(pair, "unreviewed")
        self.gate_revision = GATE_REVISIONS.get(pair[1], "unreviewed")
        self.options = self.get_config().pipeline.context_budget.voice_anchor_rag
        if card.version != "4.0.0-rc2" or not card.speech_style.owner_private_register:
            raise ValueError("Current baseline requires an rc2 card with owner register")
        if not self.options.enabled or not self.get_voice_anchors(CID).private_pairs:
            raise ValueError("M2 requires the reviewed private library and voice anchors")
        self.initial = self.options.model_dump(mode="json")
        if any(self.initial[k] != v for k, v in settings("A").items()):
            raise ValueError("Repository voice switches differ from the A baseline; rebase deliberately")

    def activate(self, label: str) -> None:
        """Only after the previous synthetic session and all its jobs are drained."""
        for key, value in settings(label).items():
            setattr(self.options, key, value)


def settings(label: str) -> dict[str, Any]:
    library, selective, rhythm = VARIANTS[label]
    return {"private_library": library, "private_selective": selective, "private_rhythm": rhythm}


def provenance(
    assets: CurrentAssets, labels: tuple[str, ...], bge: bool, console: Path | None,
) -> dict[str, Any]:
    cfg = assets.get_config().pipeline
    data = collect_eval_provenance(
        embedding_model=cfg.embeddings.model if bge else None,
        dialogue_model=cfg.models.dialogue_generator,
    )
    files = [
        ROOT / PIPELINE_CONFIG, ROOT / GATE_RULES, DEV, FOLLOWUPS, LIMITS,
        PACK / "character_card.json", PACK / "voice_anchors.json", PACK / "conversation_profile.json",
        PACK / "private_voice_anchors.json", PACK / "canon_episodes.json", PACK / "canon_scenes.json",
        ROOT / "shared_canon/world_canon.json", ROOT / "prompts/dialogue_generator.md",
        ROOT / "corpus" / CID / "manifest.json",
    ]
    hashes = {p.relative_to(ROOT).as_posix(): file_digest(p) for p in files}
    qq = QQBotConfig()
    data.update({
        "entrypoint": "evals.run_v4_voice", "config_revision": assets.config_revision,
        "gate_revision": assets.gate_revision, "files": hashes,
        "project_version": tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))["project"]["version"],
        "character": CID, "card": assets.variants["A"].version,
        "private_library": load_config_version(PACK / "private_voice_anchors.json"),
        "repository_voice": assets.initial, "models": cfg.models.model_dump(),
        "understanding": cfg.understanding.model_dump(), "sampling": cfg.sampling.model_dump(),
        "sticker_controls": cfg.stickers.model_dump(), "vision_default": qq.vision_model,
        "picker_model": cfg.understanding.model, "automatic_picker_model": cfg.models.dialogue_generator,
        "repository_qq": qq.model_dump(include=set(RUNTIME_SETTING_KEYS)),
        "console_saved": load_runtime_settings_file(console) if console else None,
        "console_applied": False, "qq_transport": False, "overrides": {k: settings(k) for k in labels},
        "effective": {},
    })
    for label in labels:
        assets.activate(label)
        data["effective"][label] = fingerprint(assets.get_config().model_dump(mode="json"))
    assets.activate("A")
    return data


def load_config_version(path: Path) -> str:
    import json

    return str(json.loads(path.read_bytes())["version"])


def capture(
    lab: Replay, prompt: AssembledPrompt, trace: dict[str, Any], *, owner: bool, group: bool,
) -> dict[str, Any]:
    tail = prompt.ephemeral_tail
    card = lab.assets.variants["A"]
    note = card.speech_style.owner_private_register.strip()
    request = fingerprint([prompt.messages, lab.client.model, lab.client.sampling])
    if (not prompt.messages or prompt.exceeds_budget or lab.client.calls != 1 or lab.client.fault
            or lab.client.request != request or lab.client.client is not None
            or prompt.messages[-1] != {"role": "user", "content": tail}):
        raise ValueError("Did not observe one valid local generator request")
    expected = "group" if group else ("owner_private" if owner else "private_default")
    if (prompt.voice_register != expected or tail.count(note) != int(expected == "owner_private")
            or any(note in item["content"] for item in prompt.messages[:-1])):
        raise ValueError("Private register delivered to wrong audience or context position")
    anchors = _anchor_block(lab.ctx.anchors, prompt.used_voice_anchor_ids)
    if anchors and tail.count(anchors) != 1:
        raise ValueError("Retained anchors differ from delivered dynamic examples")
    if (trace["retained"] != prompt.used_voice_anchor_ids
            or trace["selected"] != [a.id for a in lab.ctx.anchors]):
        raise ValueError("Disagreement between trace and rendered pairs")
    return {
        "request_hash": request, "system_hash": prompt.system_prompt_hash,
        "msg0_hash": fingerprint(prompt.messages[0]), "history_hash": fingerprint(prompt.messages[1:-1]),
        "tail_hash": fingerprint(tail), "without_examples_hash": fingerprint(tail.replace(anchors, "", 1)),
        "example_hash": fingerprint(anchors), "plan_hash": lab.ctx.plan_hash, "model": lab.client.model,
        "sampling": lab.client.sampling, "voice": trace, "trimmed": prompt.trimmed_items,
        "budget": prompt.prompt_token_breakdown, "tokens": prompt.estimated_tokens,
        "delivered": prompt.used_voice_anchor_ids,
        "directions": [p.direction for p in lab.ctx.anchors],
        "intents": [p.intent for p in lab.ctx.anchors],
        "exposed": bool(anchors), "evidence_hash": fingerprint([
            prompt.lorebook_titles_used, prompt.used_canon_ids, prompt.used_canon_scene_ids,
            prompt.used_canon_line_ids, prompt.used_world_fact_ids, prompt.used_world_relation_ids,
        ]),
    }


async def followup(
    lab: Replay, fixture: Case, script: str, spec: dict[str, Any], label: str,
) -> list[dict[str, Any]]:
    """An independent eight-turn session. Fixture outputs only test history plumbing."""
    first = replace(fixture, history=None, history_mode="continuous")
    event, _ = _event(first)
    sid = build_session_id(event, "per_user")
    initial = lab.assets.get_initial_state(CID, sid)
    initial.last_interaction_at = first.now - timedelta(seconds=22)
    await lab.store.create_session(initial)
    policy = speaker_policy_for_actor(is_owner=first.owner, allow_long_term_memory=True)
    proof = verified_qq_audience(event, session_id=sid, owner_lock=True, owner_match=first.owner)
    recent: list[GroupMessageItem] = []
    rows: list[dict[str, Any]] = []
    try:
        for index, text in enumerate(spec["turns"], 1):
            turn_id = f"{script}.{first.audience}.{index}"
            case = replace(first, text=text, id=turn_id, now=first.now + timedelta(seconds=22 * index))
            _, group = _event(case)
            if group:
                group.recent_messages = list(recent)
            lab.client.intent = "chat"
            lab.client.calls, lab.client.fault, lab.client.request = 0, "", ""
            lab.ctx.arm, lab.ctx.prompt = "A", None
            trace: dict[str, Any] = {}
            async for ev in lab.engine.run_turn_stream(
                session_id=sid, user_input=text, now=case.now,
                group_context=group, speaker_policy=policy, verified_audience=proof,
            ):
                if ev.event == "trace_complete":
                    trace = ev.data
                if ev.event == "error":
                    raise RuntimeError(f"{turn_id}: engine_error")
            await lab.engine.async_queue.drain_session(sid)
            if ((await lab.store.get_state(sid)).turn_count != index or not trace or trace["aborted"]
                    or trace["post_gate"]["used_fallback"] or not trace["final_output"]):
                raise ValueError(f"{turn_id}: missing history or incomplete scripted turn")
            prompt: AssembledPrompt | None = lab.ctx.prompt
            if prompt is None:
                raise ValueError("Missing follow-up prompt")
            row = capture(lab, prompt, trace["rag_retrieval"]["retrieval_status"]["voice"],
                          owner=first.owner, group=first.group)
            check = spec["checks"].get(str(index))
            if label == "G" and check and not group and row["voice"].get("intent") != check:
                raise ValueError(f"{turn_id}: expected {check}")
            rows.append({"id": turn_id, "arm": label, "checkpoint": check, "fixture_hash": case.fixture_hash, **row})
            if group:
                recent.extend([
                    GroupMessageItem(speaker_id=group.speaker_id, speaker_name=group.speaker_name,
                                     content=text, message_id=turn_id),
                    GroupMessageItem(speaker_id="bot", speaker_name=lab.assets.variants["A"].name,
                                     is_bot=True, authored_by_self=True, content=trace["final_output"],
                                     message_id=f"reply-{index}"),
                ])
        return rows
    finally:
        await lab.engine.async_queue.drain_session(sid)
        await lab.store.delete_session(sid)
