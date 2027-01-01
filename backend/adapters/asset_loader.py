"""Filesystem loader for configs/*.yaml, prompts/*.md, and characters/<id>/*.json."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from backend.engine.shared.config import GatesConfig, PipelineConfig, RuntimeConfig
from backend.engine.shared.errors import CharacterNotFoundError, ConfigValidationError
from backend.engine.shared.models import (
    CanonEpisodesPack,
    CanonScenesPack,
    CharacterCard,
    CharacterKnowledgeView,
    CharacterState,
    ConversationProfile,
    Lorebook,
    RelationshipsPack,
    StyleExemplarsPack,
    VoiceAnchorsPack,
    VoiceModelPack,
    WorldCanonPack,
)
from backend.engine.shared.private_profile import PrivateVoiceProfile


def load_dotenv_file(root: Path) -> Path | None:
    """Minimal .env loader that never overrides existing environment variables."""
    env_path = root / ".env"
    if not env_path.exists():
        return None
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val
    return env_path


class _ConfigLoader(yaml.SafeLoader):
    """Reject repeated explicit keys before PyYAML discards the earlier value."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[str] = set()
        for key, _ in node.value:
            if key.tag == "tag:yaml.org,2002:merge":
                continue
            if not isinstance(key.value, str):
                raise ConfigValidationError(f"Expected scalar key at line {key.start_mark.line + 1}")
            if key.value in seen:
                raise ConfigValidationError(
                    f"Duplicate key {key.value!r} at line {key.start_mark.line + 1}"
                )
            seen.add(key.value)
        mapping: dict[Any, Any] = super().construct_mapping(node, deep=deep)
        return mapping


def load_config_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_ConfigLoader)
    except (yaml.YAMLError, ConfigValidationError) as exc:
        raise ConfigValidationError(f"{path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigValidationError(f"Expected YAML mapping in {path}")
    return data


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigValidationError(f"Expected JSON object in {path}")
    return data


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


class FileSystemAssetProvider:
    def __init__(
        self,
        root: Path,
        *,
        pipeline_overrides: dict[str, Any] | None = None,
    ) -> None:
        self.root = root
        self._pipeline_overrides = pipeline_overrides or {}
        self._config: RuntimeConfig = self._load_config()
        self._prompts: dict[str, str] = self._load_prompts()
        self._cards: dict[str, CharacterCard] = {}
        self._lorebooks: dict[str, Lorebook] = {}
        self._relationships: dict[str, RelationshipsPack] = {}
        self._canon_episodes: dict[str, CanonEpisodesPack] = {}
        self._canon_scenes: dict[str, CanonScenesPack] = {}
        self._style_exemplars: dict[str, StyleExemplarsPack] = {}
        self._voice_models: dict[str, VoiceModelPack] = {}
        self._voice_anchors: dict[str, VoiceAnchorsPack] = {}
        self._initial_states: dict[str, CharacterState] = {}
        self._knowledge_views: dict[str, CharacterKnowledgeView] = {}
        self._world_canon: WorldCanonPack = WorldCanonPack()
        self._load_characters()

    def _load_config(self) -> RuntimeConfig:
        pipeline_raw = load_config_yaml(self.root / "configs" / "pipeline.config.yaml")
        for section, vals in self._pipeline_overrides.items():
            if isinstance(vals, dict) and isinstance(pipeline_raw.get(section), dict):
                if section == "context_budget" and "max_total_tokens" in vals and not (
                    {"dynamic_enabled", "enhanced_total_tokens", "long_total_tokens"} & vals.keys()
                ):
                    # Legacy callers supply a single cap. It applies to every tier.
                    vals = dict(vals, dynamic_enabled=False, enhanced_total_tokens=vals["max_total_tokens"],
                                long_total_tokens=vals["max_total_tokens"])
                pipeline_raw[section] = {**pipeline_raw[section], **vals}
            else:
                pipeline_raw[section] = vals
        gates_raw = load_config_yaml(self.root / "configs" / "gates.rules.yaml")
        try:
            return RuntimeConfig(
                pipeline=PipelineConfig.from_raw(pipeline_raw),
                gates=GatesConfig.from_raw(gates_raw),
            )
        except ValidationError as exc:
            details = [
                f"{'.'.join(map(str, e['loc']))}: {e['msg']}"
                for e in exc.errors(include_input=False)
            ]
            raise ConfigValidationError("Config validation failed: " + "; ".join(details)) from exc

    def _load_prompts(self) -> dict[str, str]:
        prompts_dir = self.root / "prompts"
        loaded: dict[str, str] = {}
        for path in sorted(prompts_dir.glob("*.md")):
            loaded[path.stem] = path.read_text(encoding="utf-8")
        return loaded

    def _load_characters(self) -> None:
        chars_dir = self.root / "characters"
        cards: dict[str, CharacterCard] = {}
        lores: dict[str, Lorebook] = {}
        rels: dict[str, RelationshipsPack] = {}
        canon_packs: dict[str, CanonEpisodesPack] = {}
        scene_packs: dict[str, CanonScenesPack] = {}
        style_packs: dict[str, StyleExemplarsPack] = {}
        voice_packs: dict[str, VoiceModelPack] = {}
        profiles: dict[str, ConversationProfile] = {}
        anchor_packs: dict[str, VoiceAnchorsPack] = {}
        states: dict[str, CharacterState] = {}
        views: dict[str, CharacterKnowledgeView] = {}
        if chars_dir.exists():
            for entry in sorted(chars_dir.iterdir()):
                if not entry.is_dir() or entry.name.startswith("."):
                    continue
                card_path = entry / "character_card.json"
                lore_path = entry / "lorebook.json"
                state_path = entry / "initial_state.json"
                if not (card_path.exists() and lore_path.exists() and state_path.exists()):
                    continue
                card = CharacterCard.model_validate(_load_json(card_path))
                lore = Lorebook.model_validate(_load_json(lore_path))
                rel_path = entry / "relationships.json"
                if rel_path.exists():
                    rel_pack = RelationshipsPack.model_validate(_load_json(rel_path))
                else:
                    rel_pack = RelationshipsPack(character_id=card.id)
                canon_path = entry / "canon_episodes.json"
                if canon_path.exists():
                    canon_pack = CanonEpisodesPack.model_validate(_load_json(canon_path))
                else:
                    canon_pack = CanonEpisodesPack(character_id=card.id)
                profile_path = entry / "conversation_profile.json"
                profile = (
                    ConversationProfile.model_validate(_load_json(profile_path))
                    if profile_path.exists() else ConversationProfile(character_id=card.id)
                )
                valid_ids = {ep.id for ep in canon_pack.episodes if ep.split == "train"}
                if profile.character_id != card.id or any(
                    ref not in valid_ids for event in profile.events
                    for ref in (event.outcome, event.cause, *event.process)
                ):
                    raise ConfigValidationError(f"Invalid conversation profile or non-train reference: {profile_path}")
                profiles[card.id] = profile
                scenes_path = entry / "canon_scenes.json"
                if scenes_path.exists():
                    scene_pack = CanonScenesPack.model_validate(_load_json(scenes_path))
                else:
                    scene_pack = CanonScenesPack(character_id=card.id)
                style_path = entry / "style_exemplars.json"
                if style_path.exists():
                    style_pack = StyleExemplarsPack.model_validate(_load_json(style_path))
                else:
                    style_pack = StyleExemplarsPack(character_id=card.id)
                voice_path = entry / "voice_model.json"
                if voice_path.exists():
                    voice_pack = VoiceModelPack.model_validate(_load_json(voice_path))
                else:
                    voice_pack = VoiceModelPack(character_id=card.id)
                init_state = CharacterState.model_validate(_load_json(state_path))
                cards[card.id] = card
                lores[card.id] = lore
                rels[card.id] = rel_pack
                canon_packs[card.id] = canon_pack
                scene_packs[card.id] = scene_pack
                style_packs[card.id] = style_pack
                voice_packs[card.id] = voice_pack
                anchor_path = entry / "voice_anchors.json"
                if anchor_path.exists():
                    anchor_packs[card.id] = VoiceAnchorsPack.model_validate(_load_json(anchor_path))
                else:
                    anchor_packs[card.id] = VoiceAnchorsPack(character_id=card.id)
                private_path = entry / "private_voice_anchors.json"
                anchors = anchor_packs[card.id]
                if anchors.character_id != card.id or anchors.private_pairs:
                    raise ConfigValidationError(f"Invalid anchor pack identity or embedded private pairs in {anchor_path}")
                if private_path.exists():
                    private = VoiceAnchorsPack.model_validate(_load_json(private_path))
                    if (private.character_id != card.id or private.private_pairs
                            or len({row.id for row in private.pairs}) != len(private.pairs)):
                        raise ConfigValidationError(f"Invalid private voice pack in {private_path}")
                    anchors.private_pairs = private.pairs
                overlay = entry / "private_voice_profile.json"
                if overlay.exists():
                    try:
                        PrivateVoiceProfile.model_validate(_load_json(overlay)).bind(card, anchors)
                    except ValueError as exc:
                        raise ConfigValidationError(f"Invalid private voice profile: {overlay}") from exc
                kv_path = entry / "knowledge_view.json"
                if kv_path.exists():
                    views[card.id] = CharacterKnowledgeView.model_validate(_load_json(kv_path))
                else:
                    views[card.id] = CharacterKnowledgeView(character_id=card.id)
                states[card.id] = init_state
        shared_path = self.root / "shared_canon" / "world_canon.json"
        self._world_canon = (
            WorldCanonPack.model_validate(_load_json(shared_path))
            if shared_path.exists()
            else WorldCanonPack()
        )
        self._cards = cards
        self._lorebooks = lores
        self._relationships = rels
        self._canon_episodes = canon_packs
        self._canon_scenes = scene_packs
        self._style_exemplars = style_packs
        self._voice_models = voice_packs
        self._conversation_profiles = profiles
        self._voice_anchors = anchor_packs
        self._knowledge_views = views
        self._initial_states = states

    def get_config(self) -> RuntimeConfig:
        return self._config

    def list_characters(self) -> list[CharacterCard]:
        return list(self._cards.values())

    def get_character_card(self, character_id: str) -> CharacterCard:
        card = self._cards.get(character_id)
        if card is None:
            raise CharacterNotFoundError(f"Character '{character_id}' not found.")
        return card

    def get_lorebook(self, character_id: str) -> Lorebook:
        lore = self._lorebooks.get(character_id)
        if lore is None:
            raise CharacterNotFoundError(f"Lorebook for '{character_id}' not found.")
        return lore

    def get_relationships(self, character_id: str) -> RelationshipsPack:
        pack = self._relationships.get(character_id)
        if pack is None:
            return RelationshipsPack(character_id=character_id)
        return pack

    def get_canon_episodes(self, character_id: str) -> CanonEpisodesPack:
        pack = self._canon_episodes.get(character_id)
        if pack is None:
            return CanonEpisodesPack(character_id=character_id)
        return pack

    def get_canon_scenes(self, character_id: str) -> CanonScenesPack:
        pack = self._canon_scenes.get(character_id)
        if pack is None:
            return CanonScenesPack(character_id=character_id)
        return pack

    def get_style_exemplars(self, character_id: str) -> StyleExemplarsPack:
        pack = self._style_exemplars.get(character_id)
        if pack is None:
            return StyleExemplarsPack(character_id=character_id)
        return pack

    def get_voice_model(self, character_id: str) -> VoiceModelPack:
        pack = self._voice_models.get(character_id)
        if pack is None:
            return VoiceModelPack(character_id=character_id)
        return pack

    def get_conversation_profile(self, character_id: str) -> ConversationProfile:
        return self._conversation_profiles[character_id]

    def get_voice_anchors(self, character_id: str) -> VoiceAnchorsPack:
        pack = self._voice_anchors.get(character_id)
        if pack is None:
            return VoiceAnchorsPack(character_id=character_id)
        return pack

    def get_world_canon(self) -> WorldCanonPack:
        return self._world_canon

    def get_knowledge_view(self, character_id: str) -> CharacterKnowledgeView:
        view = self._knowledge_views.get(character_id)
        if view is None:
            return CharacterKnowledgeView(character_id=character_id)
        return view

    def get_initial_state(self, character_id: str, session_id: str) -> CharacterState:
        template = self._initial_states.get(character_id)
        if template is None:
            raise CharacterNotFoundError(f"Initial state for '{character_id}' not found.")
        state = template.model_copy(deep=True)
        state.session_id = session_id
        return state

    def get_prompt_template(self, name: str) -> str:
        tpl = self._prompts.get(name)
        if tpl is None:
            raise ConfigValidationError(f"Prompt template '{name}.md' not found.")
        return tpl

    def save_lorebook(self, character_id: str, lorebook: Lorebook) -> Lorebook:
        if character_id not in self._cards:
            raise CharacterNotFoundError(f"Character '{character_id}' not found.")
        validated = Lorebook.model_validate(lorebook.model_dump(mode="json"))
        char_dir = self.root / "characters" / character_id
        _atomic_write_json(char_dir / "lorebook.json", validated.model_dump(mode="json"))
        self._lorebooks[character_id] = validated
        return validated

    def save_relationships(
        self, character_id: str, pack: RelationshipsPack
    ) -> RelationshipsPack:
        if character_id not in self._cards:
            raise CharacterNotFoundError(f"Character '{character_id}' not found.")
        validated = RelationshipsPack.model_validate(pack.model_dump(mode="json"))
        char_dir = self.root / "characters" / character_id
        _atomic_write_json(
            char_dir / "relationships.json", validated.model_dump(mode="json")
        )
        self._relationships[character_id] = validated
        return validated

    def reload(self) -> RuntimeConfig:
        new_cfg = self._load_config()
        # Editing a card also reloads YAML. Preserve the bound client's runtime projection.
        current = self._config.pipeline
        new_cfg.pipeline.web_search._strategy = current.web_search._strategy
        if (mode := current.web_search._reliability_override) is not None:
            new_cfg.pipeline.web_search.reliability_mode = new_cfg.pipeline.web_search._reliability_override = mode
        if current.llm_provider._original_slots:
            from backend.adapters.runtime_bootstrap import project_slots, slot_values

            project_slots(new_cfg.pipeline, slot_values(current), only=current.llm_provider.opencode_only)
        new_prompts = self._load_prompts()
        self._load_characters()
        self._config = new_cfg
        self._prompts = new_prompts
        return new_cfg
