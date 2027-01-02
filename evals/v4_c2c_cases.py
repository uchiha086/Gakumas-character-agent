"""Sealed, synthetic-only development cases and in-memory character card variants."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import jsonschema
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.shared.models import CharacterCard
from backend.engine.shared.models_canon import FewShotExample
from pydantic import BaseModel, Field

from evals.voice_pairs import fingerprint

ROOT = Path(__file__).resolve().parents[1]
CID = "fujita_kotone"
PACK = ROOT / "characters" / CID
M1_BASE_CARD = PACK / "experiments/m1_base_card.json"
CANDIDATE = PACK / "experiments/private_voice_m1.json"
DEV = ROOT / "evals/datasets/v4_c2c_dev.json"
BASELINE = ROOT / "docs/V4_M0_BASELINE.json"
# The archived M0 manifest stays immutable. Later runs identify the actual YAML pair separately.
M0_MANIFEST_SHA256 = "02e65dff81dbfb1f02c5752ca30b3e16c0d2e5f0cf2c43800321b35b14086c87"
PIPELINE_CONFIG = "configs/pipeline.config.yaml"
GATE_RULES = "configs/gates.rules.yaml"
DIALOGUE_PROMPT = "prompts/dialogue_generator.md"
REVIEWED_DIALOGUE_PROMPTS = {
    "12b2a03eae64d6446bdb58b8254012aad7136495b93545355331161480378d55",
    "6d81d79295d8cfac121e9582ff2b11466afef13c9369e6ca722d790a8e55a502",
    "2a03a0ade3822822962f7dff0d4d3e14c38c8fec49cb954d83ba65d0f1fc7688",
}
M0_PIPELINE = "ef1a43ad686f0528a97ead680ae34b697eabca22f3aecc84d05a14d3c383f91c"
M0_GATES = "eff4145d74e4024f4fe7f071a32fc650a7d3435c3fe52b55570a744cbf5c7edb"
TEXT_ONLY_GATES = "1ef4396a24e8a15365917652018df72726c815b7996f88694d6d1353e01baaa6"
G3_IMAGE_PIPELINE = "621a25f5c481908e64fd606fe33973e4e39fac72ae1b3c99e776f5fe456be013"
G3_IMAGE_GATES = "01eb203cff2234ef256b0cb259938b07f65de09d2d92baca21cd6abf93e89b23"
SHORT_COOLDOWN_PIPELINE = "8d0ee21ace8be44d1c67cc916f39d61ff3294c5e2a03d52f28c70bac33fe8a99"
EVERYDAY_GATES = "3c292acb330614301eb1f39eafd8477029bc5b209435a4c47640a3ca7c925f88"
BANTER_PIPELINE = "c81d63f662b8cb13adbaf5eef61620ce852bdbbd4932a5198b17e9f22b474417"
GROUP_IMAGE_PIPELINE = "d2c258f2f04793be3fd188e872547533545dddb1707403e7a5ec2a15604beb63"
BANTER_GATES = "442c69899da450f83d3c96157addc84f39784f92ba7d28fcc6d2590d6fab0b39"
STICKER_CONTEXT_GATES = "6226849a8b23e5adc984d271195f46c171cd4ba995a424d15da37f95ab1fdb0c"
V4_PIPELINE = "2dd73d97e0b00a309de708ac10561968182235fa28ad2297b0a79c0872d20843"
V4_GATES = "47188accfdb60b6fccd0f31dc7b2c4a4bdb77da265042c7f717e51896290b20e"
V4_EXPERIENCE_GATES = "0efc0df854e421df648e1159806d396cffbf73df052c748ad2d76275109a1405"
V4_EXPERIENCE_REVIEW = "bfab145d526a3ecb2701aaeab02f2d72d0a084aeae2c490b1a1e27b4e9917e84"
V4_TRANSFER_PIPELINE = "5d1a4376b31a5a1156152533406cacc83e9d87c378b26fb9f87f5b4a5c1dbf11"
V4_TRANSFER_GATES = "e68c3d2bfe5864b80a36e179c512e4a390086559c304c85d5b2e53873062136e"
V4_POLISH_GATES = "73ba9e679678a960ed64f689d3485cefd40c764cafc6969fb2daf7cb052e6a84"
V4_FROZEN_GATES = "de8bed48d16980bf8a1b91357a3a540819d80e3463a4b34100651d1f70ac5a00"
V4_AFTER_TRANSFER_GATES = "7155f6bf5c5eaf7455e51db599c5b7aa1719b1e569c38f0212465a8e5f08aab0"
V4_GROUP_TRANSFER_GATES = "8a7562e10a4788cc20529e1744ab1413a758fed41d40c77fbdc1f98a1da21e0b"
# Two group-only additions (visual field size and unsafe OCR). Private text settings unchanged.
GROUP_VISUAL_PIPELINE = "6cfa6ea0f26be24223800cdb3d7a3dc88afd08f55f8e0c5cf9e1f8ee08da4761"
GROUP_VISUAL_GATES = "5e4522aaab94e719ae07c1a8c68fcc0ebf955f6bcf1d57424a1f6f5dfb9398de"
GROUP_EXPERIENCE_GATES = "b7cad7bf7e2d1bb3b96fc8c66d5357167211e721a837a1b31a40fcc57bbde0ef"
ROOM_CONTEXT_PIPELINE = "2fe7190e9b51a628e93629a811c9638cfab0c6cb7ed0b4dcc9e10225d19d72e5"
ROOM_CONTEXT_GATES = "906e5bf1b847c28013a46320afde79f8a12ae9da54d534a7f121e6379c225759"
# Group naturalness tuning: max_tokens 160->96, group_memory ambient_limit 2->0, max_injected 6->3.
GROUP_NATURAL_PIPELINE = "92a0652969b350d82499d50a66f4c417015e00a7bd583c0472cb28d2fbe7a5c7"
# DM naturalness tuning: dialogue_generator temperature 1.2->0.95, max_tokens 320->160.
DM_NATURAL_PIPELINE = "703009bc26008ff3ea5b90b6eeea7a4bb756dbf558064a245e48a5c6cf408673"
# Hybrid lorebook semantic fallback: vector_fallback_enabled=true, min_cosine=0.46, max_entries=2.
HYBRID_LORE_PIPELINE = "dfab98bc7e5cfcae9fbf42180851cda4d9d21d9ada3211c9090411bb09cf96c2"
V42_PIPELINE = "a11d4aceacca27dd000ac921d3430cc7159941f4824d411657c82c580fb2ead6"
V42_GATES = "632ea358117bb9301b0c4d795f38d5741ebe57dfd9a7f4c99e95375ab3ae70fc"
V43_PIPELINE = "b26ec363d2c1a0048287752f1ae4cb8e5efb299ba4195f0e4079b3ad1d0a3ff4"
V43_GATES = "43c3d88e0f001017d6a22aa231603591929be92b4f4f1f22bc9aff83c631bd2b"
V44_PIPELINE = "c41989483ad3702adafb0ccaf79e2ebede64e51e06889345eb5e2a2eba26d1b0"
V44_GATES = "94a5271124e6b076c5bd7583de476d36afc87ca4178ec554f6e9beb78edef9ab"
SONG_INDEX_PIPELINE = "74690f21889d8556276928944601bc0087267b27f844e90cfe2d63f42d58d34e"
FUSION_PIPELINE = "7efaa11553ddbcde1fd9d6de08f83bcff14f33ff0a6f847943a8bf1d3a2458b7"
GROUP_REPLY_PIPELINE = "4807dd1af117d3f8c99402e790aecacbb451232f7b4ababc003a5187a9413084"
GROUP_REPLY_GATES = "8e6e5c8437caecf784dfaf40109f1b01c761e4ee0643414656d7132e8914dc85"
V46_PIPELINE = "4b59072bb23771af0c9bc0a68f773d4967e90ea427d1eb8607d5f42994c4ce20"
V46_GATES = "e97879b37b6454720cdd34dace448cf54a3f4fd5c0bd18a51741c3365e5a8d4f"
OPENCODE_ONLY_PIPELINE = "a3df5f7a288dc718a173dfb9a6b99259c7ac667c124c39d98cfcee585bb64fbe"
READER_RECOVERY_PIPELINE = "2c4b7054b1e3191425d0a32c0a7d91d9d0e5e928b45e9c0ee086cbbcd5f669f7"
UNLEASHED_PIPELINE = "20325b9704dbd4eaca93e60251d404d178dab8baeb0837063fadb991f5b41147"
SONG_INDEX_GATES = "cd55fe4aa982697da733e32b7f3fd337fdce68ff6f9173124b8eefa931ffd343"
UNLEASHED_GATES = "73afcc8d9bf0390156ae89ccdd4e208df87307488b077456c10a372379a61073"
V48_PIPELINE = "54ad0a4c61a116677397b8073713b140e9e725b562156c4fa61d0f647b1b4479"
V48_GATES = "c274bcaac734acff4d958b0a3d3096d3c46cf924ea4f0e4b5a59517de8803d3d"
V49_GATES = "f7971667feb79abc43527f1a45e0d04c88c6238c00ea9a8aa2bec0fce630cdb7"
V49_PIPELINE = "93bf9e3469382acc4bdcb4c58ee31debda15c28e5c0a2d00910d86fc6d4c0882"
V410_PIPELINE = "25d7ea70e914e6641ffd37391880e5fc793edcbf6042abf2f6cc56ed85f942a3"
V410_GATES = "6d9d02bade761975a0747435df7c9a98d3f807cb88864bdb5e3f26381efb99dd"
AGENCY_REFACTOR_PIPELINE = "c6b4594a97540c0e75198055e41bfb4a1bea0050d333c0d4d913a640199713b3"
AGENCY_REFACTOR_GATES = "f46b34add3c0e90e68adab206c39fefc4262b37804a296f4f65eec4514a76166"
GATE_REVISIONS = {
    AGENCY_REFACTOR_GATES: "agency-refactor-v1",
    V410_GATES: "v410-group-grounding-speed",
    V49_GATES: "v49-group",
    V48_GATES: "v48-web-reliability",
    UNLEASHED_GATES: "v47-unleashed-lyrics",
    V46_GATES: "v46-group-stickers",
    GROUP_REPLY_GATES: "qq-group-replies-v1",
    SONG_INDEX_GATES: "song-directory",
    V44_GATES: "v44-interaction",
    V43_GATES: "v43-work-dialogue",
    V42_GATES: "v42-work-dialogue",
    ROOM_CONTEXT_GATES: "qq-room-context-v1",
    GROUP_EXPERIENCE_GATES: "qq-group-experience-v1",
    GROUP_VISUAL_GATES: "v4-group-visual-fields-v1",
    V4_GROUP_TRANSFER_GATES: "v4-transfer-review-with-group-v1",
    V4_AFTER_TRANSFER_GATES: "v4-transfer-review-v1",
    V4_FROZEN_GATES: "v4-transfer-final-v1",
    V4_POLISH_GATES: "v4-transfer-polish-v1",
    V4_TRANSFER_GATES: "v4-transfer-listening-v1",
    V4_EXPERIENCE_REVIEW: "v4-private-voice-review-v2",
    V4_EXPERIENCE_GATES: "v4-private-voice-experience-v1",
    V4_GATES: "v4-private-voice-evidence-v1",
    M0_GATES: "m0",
    TEXT_ONLY_GATES: "qq-text-only-v1",
    G3_IMAGE_GATES: "qq-g3-c2c-image-stickers-v1",
    EVERYDAY_GATES: "qq-everyday-room-v3",
    BANTER_GATES: "qq-banter-v1",
    STICKER_CONTEXT_GATES: "qq-sticker-context-v3",
}
# Each entry is one reviewed (pipeline, rules) combination. Never mix revisions implicitly.
CONFIG_REVISIONS = {
    (AGENCY_REFACTOR_PIPELINE, AGENCY_REFACTOR_GATES): "agency-refactor-v1",
    (V410_PIPELINE, V410_GATES): "v410-group-grounding-speed",
    (V49_PIPELINE, V49_GATES): "v49-group",
    (V48_PIPELINE, V48_GATES): "v48-web-reliability",
    (UNLEASHED_PIPELINE, UNLEASHED_GATES): "v47-unleashed-lyrics",
    (V46_PIPELINE, V46_GATES): "v46-group-stickers",
    (GROUP_REPLY_PIPELINE, GROUP_REPLY_GATES): "qq-group-replies-v1",
    (FUSION_PIPELINE, SONG_INDEX_GATES): "v45-fusion",
    (OPENCODE_ONLY_PIPELINE, SONG_INDEX_GATES): "opencode-only",
    (READER_RECOVERY_PIPELINE, SONG_INDEX_GATES): "reader-recovery",
    (SONG_INDEX_PIPELINE, SONG_INDEX_GATES): "song-directory",
    (V44_PIPELINE, V44_GATES): "v44-expressive",
    (V43_PIPELINE, V43_GATES): "v43-bilingual",
    (V42_PIPELINE, V42_GATES): "v42-bilingual",
    (HYBRID_LORE_PIPELINE, ROOM_CONTEXT_GATES): "qq-hybrid-lore-v1",
    (DM_NATURAL_PIPELINE, ROOM_CONTEXT_GATES): "qq-dm-natural-v1",
    (GROUP_NATURAL_PIPELINE, ROOM_CONTEXT_GATES): "qq-group-natural-v1",
    (ROOM_CONTEXT_PIPELINE, ROOM_CONTEXT_GATES): "qq-room-context-v1",
    (GROUP_VISUAL_PIPELINE, GROUP_EXPERIENCE_GATES): "qq-group-experience-v1",
    (GROUP_VISUAL_PIPELINE, GROUP_VISUAL_GATES): "v4-group-visual-fields-v1",
    (V4_TRANSFER_PIPELINE, V4_GROUP_TRANSFER_GATES): "v4-transfer-review-with-group-v1",
    (V4_TRANSFER_PIPELINE, V4_AFTER_TRANSFER_GATES): "v4-transfer-review-v1",
    (V4_TRANSFER_PIPELINE, V4_FROZEN_GATES): "v4-transfer-final-v1",
    (V4_TRANSFER_PIPELINE, V4_POLISH_GATES): "v4-transfer-polish-v1",
    (V4_TRANSFER_PIPELINE, V4_TRANSFER_GATES): "v4-transfer-listening-v1",
    (V4_TRANSFER_PIPELINE, V4_EXPERIENCE_REVIEW): "v4-transfer-sampling-v1",
    (V4_PIPELINE, V4_EXPERIENCE_REVIEW): "v4-private-voice-review-v2",
    (V4_PIPELINE, V4_EXPERIENCE_GATES): "v4-private-voice-experience-v1",
    (V4_PIPELINE, V4_GATES): "v4-private-voice-receipts-v2",
    (M0_PIPELINE, M0_GATES): "m0",
    (M0_PIPELINE, TEXT_ONLY_GATES): "m0+qq-text-only-v1",
    (G3_IMAGE_PIPELINE, G3_IMAGE_GATES): "qq-g3-assisted-image+qq-g3-c2c-image-stickers-v1",
    (SHORT_COOLDOWN_PIPELINE, EVERYDAY_GATES): "qq-everyday-room-v3",
    (BANTER_PIPELINE, BANTER_GATES): "qq-banter-v1",
    (GROUP_IMAGE_PIPELINE, BANTER_GATES): "qq-group-image-v1",
    (GROUP_IMAGE_PIPELINE, STICKER_CONTEXT_GATES): "qq-group-image-sticker-context-v3",
}
ARMS = ("A", "B", "C", "D")
AUDIENCES = ("owner", "friend", "group_owner", "member")
HISTORIES = ("fixed", "empty", "gap")


class Candidate(BaseModel, extra="forbid"):
    character_id: str
    base_version: str
    base_card_sha256: str
    candidate_version: str
    source_kind: Literal["authored"]
    owner_private_register: str = Field(min_length=1)
    few_shot_examples: list[FewShotExample] = Field(min_length=6, max_length=6)


class Turn(BaseModel, extra="forbid"):
    intent: str = Field(min_length=1)
    text: str = Field(min_length=1)
    check: str = Field(min_length=1)


class Pair(BaseModel, extra="forbid"):
    id: str = Field(pattern=r"^[a-z_]+$")
    title: str
    probe: str
    history: tuple[str, str]
    turns: tuple[Turn, Turn]


class DevSet(BaseModel, extra="forbid"):
    version: Literal[1]
    usage: Literal["synthetic_dev_only"]
    as_of: datetime
    old_opening: tuple[str, str]
    pairs: list[Pair] = Field(min_length=7, max_length=7)


@dataclass(frozen=True)
class Case:
    id: str
    title: str
    probe: str
    text: str
    check: str
    history: tuple[str, str] | None
    audience: str
    history_mode: str
    now: datetime

    @property
    def owner(self) -> bool:
        return self.audience in ("owner", "group_owner")

    @property
    def group(self) -> bool:
        return self.audience in ("group_owner", "member")

    @property
    def fixture_hash(self) -> str:
        return fingerprint([self.id, self.text, self.history, self.audience, self.history_mode,
                            self.now.isoformat()])


def load_cases(
    *, audience: str = "owner", history: str = "fixed", selector: str = "all",
    path: Path = DEV,
) -> list[Case]:
    data = DevSet.model_validate_json(path.read_bytes())
    ids = {p.id for p in data.pairs}
    if len(ids) != len(data.pairs) or data.as_of.tzinfo is None:
        raise ValueError("Duplicate case group or missing time zone")
    if audience not in (*AUDIENCES, "all") or history not in (*HISTORIES, "all"):
        raise ValueError("Unknown audience or history mode")
    selected = set(selector.split(",")) if selector != "all" else ids
    if not selected or selected - ids:
        raise ValueError(f"Choose existing pairs from {sorted(ids)}")
    cases = []
    for pair in data.pairs:
        if pair.id not in selected:
            continue
        if pair.turns[0].text == pair.turns[1].text:
            raise ValueError(f"Contrast pair {pair.id} has identical inputs")
        for i, turn in enumerate(pair.turns, 1):
            for who in (AUDIENCES if audience == "all" else (audience,)):
                for kind in (HISTORIES if history == "all" else (history,)):
                    prefix = {"fixed": pair.history, "gap": data.old_opening, "empty": None}[kind]
                    cases.append(Case(
                        f"{pair.id}-{i}.{who}.{kind}", f"{pair.title} · {turn.intent}",
                        pair.probe, turn.text, turn.check, prefix, who, kind, data.as_of,
                    ))
    return cases


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def file_digest(path: Path) -> str:
    return _digest(path.read_bytes())


def reviewed_config_pair() -> tuple[str, str]:
    pair = file_digest(ROOT / PIPELINE_CONFIG), file_digest(ROOT / GATE_RULES)
    if pair not in CONFIG_REVISIONS:
        raise ValueError(f"Frozen experiment input changed: {PIPELINE_CONFIG} + {GATE_RULES}")
    return pair


def prepare_cards(
    assets: FileSystemAssetProvider, candidate: Candidate,
    *, expected_config: tuple[str, str] | None = None,
) -> dict[str, CharacterCard]:
    # M0 recorded the then-active path. Resolve only that entry to its archived bytes.
    manifest = BASELINE.read_bytes()
    if _digest(manifest) != M0_MANIFEST_SHA256:
        raise ValueError("Frozen experiment input changed: M0 manifest")
    baseline = json.loads(manifest)
    hashes = baseline["file_hashes"]
    if (hashes.get(PIPELINE_CONFIG), hashes.get(GATE_RULES)) != (M0_PIPELINE, M0_GATES):
        raise ValueError("Frozen experiment input changed: M0 config references")
    pair = reviewed_config_pair()
    if expected_config is not None and pair != expected_config:
        raise ValueError("Config pair changed while loading replay assets")
    slot = (PACK / "character_card.json").relative_to(ROOT).as_posix()
    raw = M1_BASE_CARD.read_bytes()
    digest = _digest(raw)
    if hashes.get(slot) != digest:
        raise ValueError(f"Frozen experiment input changed: {slot}")
    for name, expected in hashes.items():
        if name in (slot, PIPELINE_CONFIG, GATE_RULES):
            continue
        if name == DIALOGUE_PROMPT:
            if file_digest(ROOT / name) not in REVIEWED_DIALOGUE_PROMPTS:
                raise ValueError(f"Frozen experiment input changed: {name}")
            continue
        if name.startswith(("characters/", "configs/", "prompts/")) and file_digest(ROOT / name) != expected:
            raise ValueError(f"Frozen experiment input changed: {name}")
    validator = jsonschema.Draft202012Validator(json.loads(
        (ROOT / "schemas/character_card.schema.json").read_text(encoding="utf8")
    ))
    source = json.loads(raw)
    validator.validate(source)
    base = CharacterCard.model_validate(source)
    if (base.id != CID or base.version != baseline["card_version"]
            or candidate.character_id != base.id or candidate.base_version != base.version
            or candidate.base_card_sha256 != digest or candidate.candidate_version == base.version):
        raise ValueError("Candidate no longer matches frozen card. Review and rebase explicitly.")
    cfg = assets.get_config().pipeline.context_budget
    if (base.speech_style.owner_private_register or cfg.dialogue_few_shot_limit != 6
            or not cfg.voice_anchor_rag.enabled or cfg.voice_anchor_rag.contrast_limit != 6):
        raise ValueError("Baseline register, static examples or voice anchor settings changed")
    if sum("\n" not in ex.assistant for ex in candidate.few_shot_examples) < 3:
        raise ValueError("At least three single-line examples are required")
    for ex in candidate.few_shot_examples:
        if (not ex.assistant.startswith(tuple(f"[expr:{name}]" for name in base.expressions))
                or ex.inner_monologue or any(t in ex.assistant + ex.user + ex.scenario
                                              for t in ("<", ">", "制作人", "Owner"))):
            raise ValueError("Only public-safe, authored examples with valid expressions are allowed")
    style = {**base.speech_style.model_dump(), "owner_private_register": candidate.owner_private_register}
    examples = candidate.few_shot_examples + base.few_shot_examples[6:]
    variants = {"A": base, "B": base}
    for label, overrides in (("C", {"speech_style": style}), ("D", {"few_shot_examples": examples})):
        card = CharacterCard.model_validate({**base.model_dump(), "version": candidate.candidate_version,
                                             **overrides})
        validator.validate(card.model_dump(mode="json", exclude_none=True))
        variants[label] = card
    return variants
