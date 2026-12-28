#!/usr/bin/env python3
"""Validate schemas, templates, character packs, YAML configs, and prompt contracts."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from pydantic import ValidationError

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.adapters.asset_loader import load_config_yaml
from backend.engine.shared.config import GatesConfig, PipelineConfig
from backend.engine.shared.errors import ConfigValidationError
from backend.engine.shared.models import CharacterCard, ConversationProfile

from scripts.asset_provenance import validate_provenance
from scripts.world_summary import summary_errors

ROOT = Path(__file__).resolve().parent.parent
SCHEMAS_DIR = ROOT / "schemas"
EVAL_SCHEMAS_DIR = ROOT / "evals" / "schemas"
TEMPLATES_DIR = ROOT / "templates"
CHARACTERS_DIR = ROOT / "characters"
CONFIGS_DIR = ROOT / "configs"
PROMPTS_DIR = ROOT / "prompts"
CORPUS_DIR = ROOT / "corpus"
HOLDOUT_DIR = ROOT / "evals" / "datasets" / "holdout"
HOLDOUT_VERBATIM_MIN_CHARS = 12
HOLDOUT_4GRAM_CONTAINMENT_THRESHOLD = 0.65

FORBIDDEN_FLUSH_DELIMITERS = {"，", ",", "~"}

PROMPT_REQUIRED_MARKERS: dict[str, tuple[str, ...]] = {
    "dialogue_generator.md": ("Section A", "Section B", "非运行时模板", "build_ephemeral_tail"),
    "block_eviction_summarizer.md": ("<untrusted_memory_data", "rolling_summary"),
    "post_turn_analyzer.md": ("{{CURRENT_DATE}}", "{{RECENT_TURNS_CONTEXT}}", "profile_slot_updates", "flag_updates", "ooc_review"),
    "router.md": ("fast_path", "deep_inline", "deep_tool"),
    "critic_gate.md": ("persona_voice", "anti_ai_cliche", "memory_consistency", "boundary_safety"),
    "voice_rewriter.md": ("{{CHARACTER_NAME}}", "{{BRAIN_DRAFT}}", "{{DIRECTOR_CUE}}"),
    "group_memory_extractor.md": (
        "{{CURRENT_MESSAGE}}", "{{RECENT_GROUP_MESSAGES}}", "source_message_ids",
    ),
}


def _configure_utf8_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _get_nested(data: dict[str, Any], path: str) -> Any:
    curr: Any = data
    for key in path.split("."):
        if not isinstance(curr, dict) or key not in curr:
            return None
        curr = curr[key]
    return curr


def validate_schemas(errors: list[str]) -> dict[str, Draft202012Validator]:
    validators: dict[str, Draft202012Validator] = {}
    schema_files = sorted(SCHEMAS_DIR.glob("*.json")) + sorted(EVAL_SCHEMAS_DIR.glob("*.json"))
    for path in schema_files:
        try:
            schema = _load_json(path)
            Draft202012Validator.check_schema(schema)
            validators[path.name] = Draft202012Validator(schema)
        except Exception as exc:
            errors.append(f"Schema invalid ({path.relative_to(ROOT)}): {exc}")
    print(f"[INFO] Checked {len(schema_files)} JSON Schema files")
    return validators


def _validate_instance(
    instance: Any,
    validator: Draft202012Validator,
    label: str,
    errors: list[str],
) -> None:
    for err in sorted(validator.iter_errors(instance), key=lambda e: list(e.path)):
        loc = ".".join(str(p) for p in err.path) or "<root>"
        errors.append(f"{label}: [{loc}] {err.message}")


def validate_templates_and_characters(
    validators: dict[str, Draft202012Validator],
    errors: list[str],
) -> None:
    card_val = validators.get("character_card.schema.json")
    state_val = validators.get("character_state.schema.json")
    mem_schema = _load_json(SCHEMAS_DIR / "memory_item.schema.json")
    lore_entry_schema = mem_schema["properties"]["lorebook_entry"]
    lore_val = Draft202012Validator(lore_entry_schema)

    def check_pack(
        label: str,
        card_path: Path,
        state_path: Path,
        lore_path: Path,
    ) -> None:
        if card_val and card_path.exists():
            card = _load_json(card_path)
            _validate_instance(card, card_val, f"{label}/{card_path.name}", errors)
            try:
                CharacterCard.model_validate(card)
            except ValueError as exc:
                errors.append(f"{label}/{card_path.name}: runtime card validation failed ({exc})")
        else:
            errors.append(f"Missing {card_path.relative_to(ROOT)}")

        if state_val and state_path.exists():
            _validate_instance(_load_json(state_path), state_val, f"{label}/{state_path.name}", errors)
        else:
            errors.append(f"Missing {state_path.relative_to(ROOT)}")

        if lore_path.exists():
            lore_doc = _load_json(lore_path)
            entries = lore_doc.get("entries")
            if not isinstance(entries, list):
                errors.append(f"{label}/{lore_path.name}: expected 'entries' list")
            else:
                for idx, entry in enumerate(entries):
                    _validate_instance(entry, lore_val, f"{label}/{lore_path.name}[entries.{idx}]", errors)
        else:
            errors.append(f"Missing {lore_path.relative_to(ROOT)}")

    check_pack(
        "templates",
        TEMPLATES_DIR / "character_card.template.json",
        TEMPLATES_DIR / "initial_state.template.json",
        TEMPLATES_DIR / "lorebook.template.json",
    )

    char_packs = 0
    if CHARACTERS_DIR.exists():
        canon_val = validators.get("canon_episode.schema.json")
        scene_val = validators.get("canon_scene.schema.json")
        rel_val = validators.get("relationships.schema.json")
        style_val = validators.get("style_exemplars.schema.json")
        voice_val = validators.get("voice_model.schema.json")
        for entry in sorted(CHARACTERS_DIR.iterdir()):
            if entry.is_dir() and not entry.name.startswith("."):
                char_packs += 1
                check_pack(
                    f"characters/{entry.name}",
                    entry / "character_card.json",
                    entry / "initial_state.json",
                    entry / "lorebook.json",
                )
                rel_path = entry / "relationships.json"
                if rel_val and rel_path.exists():
                    _validate_instance(
                        _load_json(rel_path),
                        rel_val,
                        f"characters/{entry.name}/relationships.json",
                        errors,
                    )
                canon_path = entry / "canon_episodes.json"
                if canon_val and canon_path.exists():
                    _validate_instance(
                        _load_json(canon_path),
                        canon_val,
                        f"characters/{entry.name}/canon_episodes.json",
                        errors,
                    )
                scenes_path = entry / "canon_scenes.json"
                if scene_val and scenes_path.exists():
                    _validate_instance(
                        _load_json(scenes_path),
                        scene_val,
                        f"characters/{entry.name}/canon_scenes.json",
                        errors,
                    )
                style_path = entry / "style_exemplars.json"
                if style_val and style_path.exists():
                    _validate_instance(
                        _load_json(style_path),
                        style_val,
                        f"characters/{entry.name}/style_exemplars.json",
                        errors,
                    )
                voice_path = entry / "voice_model.json"
                if voice_val and voice_path.exists():
                    _validate_instance(
                        _load_json(voice_path),
                        voice_val,
                        f"characters/{entry.name}/voice_model.json",
                        errors,
                    )
                kv_path = entry / "knowledge_view.json"
                kv_val = validators.get("knowledge_view.schema.json")
                if kv_val and kv_path.exists():
                    _validate_instance(
                        _load_json(kv_path),
                        kv_val,
                        f"characters/{entry.name}/knowledge_view.json",
                        errors,
                    )
                profile_path = entry / "conversation_profile.json"
                if profile_path.exists():
                    profile = _load_json(profile_path)
                    _validate_instance(
                        profile, validators["conversation_profile.schema.json"],
                        f"characters/{entry.name}/conversation_profile.json", errors,
                    )
                    # Runtime constraints include safe motive IDs and plain-text cues.
                    try:
                        ConversationProfile.model_validate(profile)
                    except ValidationError as exc:
                        errors.append(f"{profile_path}: {exc}")
                    train_ids = {
                        ep["id"] for ep in _load_json(canon_path)["episodes"] if ep.get("split") == "train"
                    } if canon_path.exists() else set()
                    if profile.get("character_id") != entry.name:
                        errors.append(f"{profile_path}: character_id mismatch")
                    for event in profile.get("events", []):
                        for ref in (event.get("outcome"), event.get("cause"), *event.get("process", [])):
                            if ref not in train_ids:
                                errors.append(f"{profile_path}: missing or non-train source {ref}")
                private_voice = entry / "private_voice_profile.json"
                schema = validators.get("private_voice_profile.schema.json")
                if private_voice.exists() and schema:
                    _validate_instance(_load_json(private_voice), schema, str(private_voice.relative_to(ROOT)), errors)
                va_val = validators.get("voice_anchors.schema.json")
                for va_path in (entry / "voice_anchors.json", entry / "private_voice_anchors.json"):
                    if va_val and va_path.exists():
                        _validate_instance(_load_json(va_path), va_val, f"characters/{entry.name}/{va_path.name}", errors)
    print(f"[INFO] Checked templates + {char_packs} character pack(s)")


def _implicit_settings(
    raw: dict[str, Any], loaded: dict[str, Any], prefix: str = "",
) -> Iterator[str]:
    """Report model defaults omitted from the distributed YAML, without logging values."""
    for key, value in loaded.items():
        path = prefix + key
        if key not in raw:
            yield path
        elif isinstance(value, dict) and isinstance(raw[key], dict):
            yield from _implicit_settings(raw[key], value, path + ".")


def validate_configs(errors: list[str]) -> None:
    pipeline_path = CONFIGS_DIR / "pipeline.config.yaml"
    gates_path = CONFIGS_DIR / "gates.rules.yaml"
    try:
        pipeline = load_config_yaml(pipeline_path)
        gates = load_config_yaml(gates_path)
    except ConfigValidationError as exc:
        errors.append(str(exc))
        return
    for path, data, model in (
        (pipeline_path, pipeline, PipelineConfig), (gates_path, gates, GatesConfig),
    ):
        try:
            loaded = model.from_raw(data)
        except ValidationError as exc:
            for error in exc.errors(include_input=False):
                key = ".".join(map(str, error["loc"]))
                errors.append(f"{path.name}: {key}: {error['msg']}")
            return
        for missing in _implicit_settings(data, loaded.model_dump()):
            errors.append(f"{path.name}: implicit model default for {missing}")

    # pipeline.config.yaml mechanical invariants
    if _get_nested(pipeline, "llm_provider.prefix_cache_ordering") is not True:
        errors.append("pipeline.config.yaml: llm_provider.prefix_cache_ordering must be true")
    if _get_nested(pipeline, "llm_provider.stream_options_include_usage") is not True:
        errors.append("pipeline.config.yaml: llm_provider.stream_options_include_usage must be true")
    if _get_nested(pipeline, "storage.single_worker_only") is not True:
        errors.append("pipeline.config.yaml: storage.single_worker_only must be true")

    q_prefix = _get_nested(pipeline, "embeddings.query_instruction_prefix")
    if not isinstance(q_prefix, str) or not q_prefix.strip():
        errors.append("pipeline.config.yaml: embeddings.query_instruction_prefix must be non-empty")
    d_prefix = _get_nested(pipeline, "embeddings.document_instruction_prefix")
    if d_prefix != "":
        errors.append("pipeline.config.yaml: embeddings.document_instruction_prefix must be empty string ''")

    hard_cap = _get_nested(pipeline, "agent_loop.deep_tool_hard_cap")
    if not isinstance(hard_cap, int) or hard_cap > 2 or hard_cap < 1:
        errors.append(f"pipeline.config.yaml: agent_loop.deep_tool_hard_cap must be 1..2 (got {hard_cap})")

    allowed_tools = _get_nested(pipeline, "agent_loop.allowed_tools") or []
    for forbidden_tool in ("propose_state_delta", "get_world_context"):
        if forbidden_tool in allowed_tools:
            errors.append(
                f"pipeline.config.yaml: {forbidden_tool} must NOT be in agent_loop.allowed_tools"
            )

    clamp = _get_nested(pipeline, "state_transition_gate.affection_delta_clamp")
    if (
        not isinstance(clamp, list)
        or len(clamp) != 2
        or not all(isinstance(v, (int, float)) for v in clamp)
        or not (clamp[0] < 0 < clamp[1])
    ):
        errors.append(
            f"pipeline.config.yaml: affection_delta_clamp must be [neg, pos] with neg < 0 < pos (got {clamp})"
        )

    p_delims = _get_nested(pipeline, "post_gate.streaming_buffer_gate.sentence_end_delimiters")
    if not isinstance(p_delims, list) or not p_delims:
        errors.append("pipeline.config.yaml: streaming_buffer_gate.sentence_end_delimiters must be non-empty list")
    else:
        bad = FORBIDDEN_FLUSH_DELIMITERS.intersection(p_delims)
        if bad:
            errors.append(f"pipeline.config.yaml: forbidden premature flush delimiters found: {sorted(bad)}")

    # gates.rules.yaml regex compilation & delimiter invariants
    regex_list_fields = (
        "pre_gate.prompt_injection_patterns",
        "low_info_skip_patterns.phatic_regexes",
        "post_gate.forbidden_ai_cliches",
        "post_gate.forbidden_internal_leaks",
        "post_gate.action_narration_patterns",
        "fast_path_escalation_triggers.memory_recall_patterns",
        "fast_path_escalation_triggers.emotional_event_patterns",
    )
    compiled_count = 0
    for intent, pattern in gates.get("private_voice", {}).items():
        try:
            re.compile(pattern)
            compiled_count += 1
        except re.error as exc:
            errors.append(f"gates.rules.yaml: invalid regex private_voice.{intent}: {exc}")
    for field in regex_list_fields:
        patterns = _get_nested(gates, field)
        if not isinstance(patterns, list) or not patterns:
            errors.append(f"gates.rules.yaml: {field} must be a non-empty list")
            continue
        for idx, pattern in enumerate(patterns):
            try:
                re.compile(str(pattern))
                compiled_count += 1
            except re.error as exc:
                errors.append(f"gates.rules.yaml: invalid regex {field}[{idx}] ({pattern!r}): {exc}")

    for field in (
        "profile_slot_validation.key_regex",
        "post_gate.expression_tag_regex",
        "relationship_origin_question",
        "shared_event",
        "web_search_trigger",
        "web_search_exclude",
        "web_search_sensitive",
    ):
        pattern = _get_nested(gates, field)
        if not isinstance(pattern, str) or not pattern:
            errors.append(f"gates.rules.yaml: {field} must be a non-empty regex string")
            continue
        try:
            re.compile(pattern)
            compiled_count += 1
        except re.error as exc:
            errors.append(f"gates.rules.yaml: invalid regex {field} ({pattern!r}): {exc}")

    # SSOT enforcement: numeric thresholds & streaming buffer settings live only in pipeline.config.yaml
    ssot_forbidden_in_gates = (
        "streaming_buffer_gate",
        "fast_path_escalation_triggers.long_gap_hours_threshold",
        "profile_slot_validation.max_value_chars",
    )
    for dup_path in ssot_forbidden_in_gates:
        if _get_nested(gates, dup_path) is not None:
            errors.append(
                f"gates.rules.yaml: duplicate config '{dup_path}' violates SSOT "
                "(define solely in pipeline.config.yaml)"
            )

    print(f"[INFO] Checked configs invariants + compiled {compiled_count} regex rules")


def validate_prompts(errors: list[str]) -> None:
    for filename, markers in PROMPT_REQUIRED_MARKERS.items():
        path = PROMPTS_DIR / filename
        if not path.exists():
            errors.append(f"Missing prompt template: prompts/{filename}")
            continue
        text = path.read_text(encoding="utf-8")
        for marker in markers:
            if marker not in text:
                errors.append(f"prompts/{filename}: missing required marker '{marker}'")

    tool_planner_path = PROMPTS_DIR / "tool_planner.md"
    if not tool_planner_path.exists():
        errors.append("Missing prompt template: prompts/tool_planner.md")
    else:
        text = tool_planner_path.read_text(encoding="utf-8")
        match = re.search(r"```json\s*(\[.*?\])\s*```", text, flags=re.DOTALL)
        if not match:
            errors.append("prompts/tool_planner.md: missing fenced JSON tool array block")
        else:
            try:
                tools = json.loads(match.group(1))
                if not isinstance(tools, list):
                    errors.append("prompts/tool_planner.md: tool definition block must be a JSON array")
                else:
                    names = [
                        t.get("function", {}).get("name")
                        for t in tools
                        if isinstance(t, dict)
                    ]
                    for forbidden_tool in ("propose_state_delta", "get_world_context"):
                        if forbidden_tool in names:
                            errors.append(
                                f"prompts/tool_planner.md: forbidden tool '{forbidden_tool}' must not be exposed"
                            )
                    print("[INFO] Checked prompts/tool_planner.md tool list: " + str(names))
            except json.JSONDecodeError as exc:
                errors.append(f"prompts/tool_planner.md: invalid tool JSON block: {exc.msg}")


def validate_corpora(
    validators: dict[str, Draft202012Validator],
    errors: list[str],
) -> None:
    if not CORPUS_DIR.exists():
        print("[SKIP] corpus/ not initialized yet")
        return
    corpus_schema_path = SCHEMAS_DIR / "corpus_record.schema.json"
    if "corpus_record.schema.json" not in validators or not corpus_schema_path.exists():
        errors.append("Missing schemas/corpus_record.schema.json for corpus validation")
        return
    corpus_schema = _load_json(corpus_schema_path)
    defs = corpus_schema.get("$defs", {})
    sources_val = Draft202012Validator({"$ref": "#/$defs/sources_registry", "$defs": defs})
    manifest_val = Draft202012Validator({"$ref": "#/$defs/manifest", "$defs": defs})
    fact_val = Draft202012Validator({"$ref": "#/$defs/canon_fact", "$defs": defs})
    beh_val = Draft202012Validator({"$ref": "#/$defs/behavior_pattern", "$defs": defs})

    checked = 0
    for entry in sorted(CORPUS_DIR.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        checked += 1
        sources_path = entry / "sources.json"
        if sources_path.exists():
            _validate_instance(_load_json(sources_path), sources_val, f"corpus/{entry.name}/sources.json", errors)
        manifest_path = entry / "manifest.json"
        if manifest_path.exists():
            _validate_instance(_load_json(manifest_path), manifest_val, f"corpus/{entry.name}/manifest.json", errors)
        for fact_file in (entry / "canon" / "identity.jsonl", entry / "canon" / "world_facts.jsonl"):
            if not fact_file.exists():
                continue
            for line_no, raw in enumerate(fact_file.read_text(encoding="utf-8").splitlines(), start=1):
                stripped = raw.strip()
                if not stripped:
                    continue
                _validate_instance(
                    json.loads(stripped),
                    fact_val,
                    f"corpus/{entry.name}/canon/{fact_file.name}:{line_no}",
                    errors,
                )
        for beh_file in (entry / "behavior" / "personality.jsonl", entry / "behavior" / "anti_patterns.jsonl"):
            if not beh_file.exists():
                continue
            for line_no, raw in enumerate(beh_file.read_text(encoding="utf-8").splitlines(), start=1):
                stripped = raw.strip()
                if not stripped:
                    continue
                _validate_instance(
                    json.loads(stripped),
                    beh_val,
                    f"corpus/{entry.name}/behavior/{beh_file.name}:{line_no}",
                    errors,
                )

    print(f"[INFO] Checked {checked} offline corpus pack(s)")


def _norm_alias(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()


def validate_world_canon(
    validators: dict[str, Draft202012Validator],
    errors: list[str],
) -> None:
    """Validate shared world pack, entity disambiguation invariants, and per-character views."""
    wc_val = validators.get("world_canon.schema.json")
    wc_path = ROOT / "shared_canon" / "world_canon.json"
    wc_doc: dict[str, Any] | None = None
    if wc_val and wc_path.exists():
        wc_doc = _load_json(wc_path)
        _validate_instance(wc_doc, wc_val, "shared_canon/world_canon.json", errors)
        summary_path = wc_path.with_name("build_summary.json")
        try:
            errors.extend(summary_errors(wc_doc, _load_json(summary_path)))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            errors.append(f"Cannot verify shared_canon/build_summary.json: {exc}")
    elif not wc_path.exists():
        errors.append("Missing shared_canon/world_canon.json (shared world canon pack required)")

    entity_ids: set[str] = set()
    if wc_doc is not None:
        ents = wc_doc.get("entities", [])
        facts = wc_doc.get("facts", [])
        rels = wc_doc.get("relations", [])
        events = wc_doc.get("events", [])
        for coll_name, items in (("entities", ents), ("facts", facts), ("relations", rels), ("events", events)):
            seen_ids: set[str] = set()
            for item in items:
                iid = item.get("id", "")
                if iid in seen_ids:
                    errors.append(f"world_canon duplicate id in {coll_name}: {iid}")
                seen_ids.add(iid)
        entity_ids = {e.get("id", "") for e in ents}
        members = set(wc_doc.get("work_members", []))
        people = {e["id"] for e in ents if e.get("entity_type") == "person"}
        if members - people:
            errors.append(f"world_canon invalid work members: {sorted(members - people)}")
        titles = set(wc_doc.get("work_aliases", []))
        if (members and not titles) or titles.intersection(wc_doc.get("other_works", [])):
            errors.append("world_canon missing or contradictory work aliases")

        person_alias_owner: dict[str, str] = {}
        for ent in ents:
            eid = ent.get("id", "")
            etype = ent.get("entity_type", "")
            for alias in [ent.get("name_zh", ""), ent.get("name_ja", ""), *ent.get("aliases", [])]:
                na = _norm_alias(str(alias))
                if len(na) < 2:
                    errors.append(f"world_canon entity {eid} has <2 char alias/name: {alias!r}")
                    continue
                if etype == "person":
                    prev = person_alias_owner.get(na)
                    if prev is not None and prev != eid:
                        errors.append(
                            f"world_canon person alias collision {alias!r}: {prev} vs {eid}"
                        )
                    else:
                        person_alias_owner[na] = eid

        ent_by_id = {e["id"]: e for e in ents}
        for fact in facts:
            sid = fact.get("subject_entity_id", "")
            if sid not in entity_ids:
                errors.append(f"world_canon fact {fact.get('id')} unknown subject {sid}")
            if fact.get("verification_status") == "derived_from_canon" and not fact.get("evidence_quote"):
                errors.append(f"world_canon fact {fact.get('id')} missing evidence_quote")
        for rel in rels:
            for ep_key in ("subject_entity_id", "object_entity_id"):
                if rel.get(ep_key) not in entity_ids:
                    errors.append(f"world_canon relation {rel.get('id')} bad {ep_key}")
        for ev in events:
            for peid in ev.get("participant_entity_ids", []):
                if peid not in entity_ids:
                    errors.append(f"world_canon event {ev.get('id')} bad participant {peid}")

        # Regression invariants from observed pack bugs (offline asset contract only).
        if "npc_juo_ryusei" in ent_by_id:
            aliases = {_norm_alias(a) for a in ent_by_id["npc_juo_ryusei"].get("aliases", [])}
            if _norm_alias("十王邦夫") in aliases:
                errors.append("world_canon npc_juo_ryusei must NOT alias 十王邦夫")
        if "npc_juo_kunio" in ent_by_id:
            aliases = {_norm_alias(a) for a in ent_by_id["npc_juo_kunio"].get("aliases", [])}
            if _norm_alias("十王社長") in aliases or _norm_alias("十王社长") in aliases:
                errors.append("world_canon npc_juo_kunio must NOT alias 十王社長")
        if "term_sho_live" in ent_by_id:
            if "初" in ent_by_id["term_sho_live"].get("aliases", []):
                errors.append("world_canon term_sho_live must NOT have bare 1-char alias 初")
        if "idol_hkne" not in entity_ids:
            errors.append("world_canon missing 14th playable idol idol_hkne (氷渡香名江)")

    # Per-character knowledge view referential integrity + lorebook 1-char trigger hygiene.
    for entry in sorted(CHARACTERS_DIR.glob("*/lorebook.json")):
        lore = _load_json(entry)
        for lore_entry in lore.get("entries", []):
            for trig in lore_entry.get("triggers", []):
                t = trig.strip()
                if len(t) == 1 and ord(t) > 127:
                    errors.append(
                        f"{entry.parent.name}/lorebook.json {lore_entry.get('id')}: "
                        f"1-char CJK trigger {t!r} forbidden"
                    )
                if any(t.count(a) != t.count(b) for a, b in (("《", "》"), ("【", "】"), ("「", "」"))):
                    errors.append(
                        f"{entry.parent.name}/lorebook.json {lore_entry.get('id')}: "
                        f"unclosed-bracket trigger fragment {t!r} forbidden"
                    )
    kv_schema = validators.get("knowledge_view.schema.json")
    if kv_schema:
        for kv_path in sorted(CHARACTERS_DIR.glob("*/knowledge_view.json")):
            kv = _load_json(kv_path)
            label = str(kv_path.relative_to(ROOT))
            if wc_doc is not None:
                if kv.get("self_entity_id") and kv.get("self_entity_id") not in entity_ids:
                    errors.append(f"{label} unknown self_entity_id {kv.get('self_entity_id')}")
                seen_ev: set[str] = set()
                for ev in kv.get("entity_views", []):
                    eid = ev.get("entity_id", "")
                    if eid not in entity_ids:
                        errors.append(f"{label} unknown entity_view entity_id {eid}")
                    if eid in seen_ev:
                        errors.append(f"{label} duplicate entity_view for {eid}")
                    seen_ev.add(eid)
    print("[INFO] Checked shared world canon integrity, disambiguation, and knowledge views")


def _norm_compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _char_4grams(text: str) -> set[str]:
    return {text[i : i + 4] for i in range(max(0, len(text) - 3))}


def _iter_strings(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_strings(item)


def holdout_prompt_strings(row: dict[str, Any]) -> list[str]:
    """Extract user-facing question/prompt texts from a holdout row (never answer keys)."""
    out: list[str] = []
    for key in ("question", "input", "post_rollback_question"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            out.append(val)
    turns = row.get("turns")
    if isinstance(turns, list):
        for t in turns:
            if isinstance(t, str) and t.strip():
                out.append(t)
    return out


def find_holdout_leaks(
    queries: Iterable[tuple[str, str]],
    assets: Iterable[tuple[str, str]],
    *,
    verbatim_min_chars: int = HOLDOUT_VERBATIM_MIN_CHARS,
    containment_threshold: float = HOLDOUT_4GRAM_CONTAINMENT_THRESHOLD,
) -> list[str]:
    """Return leak descriptions for verbatim or high 4-gram containment overlap.

    `queries` is (row_label, prompt_text); `assets` is (asset_label, asset_string).
    """
    norm_assets: list[tuple[str, str, set[str]]] = []
    for label, text in assets:
        nt = _norm_compact(text)
        if len(nt) >= verbatim_min_chars:
            norm_assets.append((label, nt, _char_4grams(nt)))

    leaks: list[str] = []
    for q_label, q_text in queries:
        nq = _norm_compact(q_text)
        if len(nq) < verbatim_min_chars:
            continue
        q4 = _char_4grams(nq)
        for a_label, na, a4 in norm_assets:
            if nq in na:
                leaks.append(f"{q_label}: verbatim substring of pack asset {a_label} ({q_text[:40]})")
                break
            if q4 and len(q4 & a4) / len(q4) >= containment_threshold:
                ratio = len(q4 & a4) / len(q4)
                leaks.append(
                    f"{q_label}: 4-gram containment {ratio:.2f} >= {containment_threshold:.2f} "
                    f"with pack asset {a_label} ({q_text[:40]})"
                )
                break
    return leaks


def validate_holdout_leakage(errors: list[str]) -> int:
    """Scan evals/datasets/holdout/*.jsonl prompts against character pack strings."""
    if not HOLDOUT_DIR.is_dir():
        errors.append("Missing holdout directory: evals/datasets/holdout/")
        return 0
    asset_texts: list[tuple[str, str]] = []
    for pack_file in sorted(CHARACTERS_DIR.glob("*/*.json")):
        for s in _iter_strings(_load_json(pack_file)):
            asset_texts.append((str(pack_file.relative_to(ROOT)), s))

    queries: list[tuple[str, str]] = []
    file_count = 0
    for hf in sorted(HOLDOUT_DIR.glob("*.jsonl")):
        file_count += 1
        for line_no, raw in enumerate(hf.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            for p in holdout_prompt_strings(row):
                queries.append((f"{hf.name}:{line_no}({row.get('id', '?')})", p))
    for leak in find_holdout_leaks(queries, asset_texts):
        errors.append(f"Holdout leakage: {leak}")
    return file_count


def validate_voice_bench_leakage(errors: list[str]) -> int:
    """Guard P0 voice_bench prompts against pack voice assets, and enforce blind-split reference rows."""
    vb_dir = ROOT / "evals" / "datasets" / "voice_bench"
    if not vb_dir.is_dir():
        return 0
    canon_file = vb_dir / "canon_pairs.jsonl"
    drift_file = vb_dir / "drift_cases.jsonl"
    if not canon_file.exists() or not drift_file.exists():
        errors.append("Missing voice_bench datasets (canon_pairs.jsonl / drift_cases.jsonl)")
        return 0

    canon_rows = [json.loads(line) for line in canon_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    drift_rows = [json.loads(line) for line in drift_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    bad_splits = [r.get("id") for r in canon_rows if r.get("split") != "blind"]
    if bad_splits:
        errors.append(f"voice_bench canon_pairs must be blind-split only, violations: {bad_splits[:5]}")

    queries: list[tuple[str, str]] = []
    for r in drift_rows:
        queries.append((str(r.get("id")), str(r.get("question", ""))))
    for r in canon_rows:
        queries.append((str(r.get("id")), str(r.get("prompt", ""))))

    voice_names = ("character_card.json", "voice_anchors.json", "private_voice_anchors.json",
                   "private_voice_profile.json", "style_exemplars.json", "voice_model.json")
    asset_texts: list[tuple[str, str]] = []
    for pack_file in sorted(CHARACTERS_DIR.glob("*/*.json")):
        if pack_file.name not in voice_names:
            continue
        obj = _load_json(pack_file)
        for s in _iter_strings(obj):
            asset_texts.append((str(pack_file.relative_to(ROOT)), s))
        # Blind story_id references inside canon reference rows must never appear in voice assets.
        canon_sids = {str(r.get("story_id", "")) for r in canon_rows if r.get("story_id")}
        raw = pack_file.read_text(encoding="utf-8")
        leaked_ids = sorted(sid for sid in canon_sids if sid and sid in raw)
        if leaked_ids:
            errors.append(f"Blind reference story_id(s) leaked into {pack_file.relative_to(ROOT)}: {leaked_ids[:5]}")

    for leak in find_holdout_leaks(queries, asset_texts):
        errors.append(f"voice_bench prompt leakage into pack voice asset: {leak}")
    return 2  # number of files checked


def main() -> int:
    _configure_utf8_stdio()
    errors: list[str] = []

    validators = validate_schemas(errors)
    validate_templates_and_characters(validators, errors)
    validate_configs(errors)
    validate_prompts(errors)
    validate_corpora(validators, errors)
    validate_provenance(ROOT, errors)
    validate_world_canon(validators, errors)
    holdout_files = validate_holdout_leakage(errors)
    vb_checked = validate_voice_bench_leakage(errors)
    if vb_checked:
        print(f"[INFO] Checked voice_bench 4-gram anti-leakage across {vb_checked} dataset file(s)")
    print(f"[INFO] Checked holdout 4-gram anti-leakage across {holdout_files} file(s)")

    if errors:
        print("\nAsset validation failed:", file=sys.stderr)
        for err in errors:
            print(f"- {err}", file=sys.stderr)
        return 1

    print("[PASS] All schemas, templates, configs, and prompts satisfy v3.0 invariants.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
