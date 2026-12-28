"""Exercise private voice overlays through the production loader and an offline generator."""
from __future__ import annotations

import json
import shutil
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.voice_anchor_selector import select_voice_anchors
from backend.engine.shared.errors import ConfigValidationError
from backend.engine.shared.models import GroupContext, TimeDeltaInfo, VoiceAnchorsPack
from backend.engine.shared.private_profile import PrivateVoiceProfile
from evals.v4_c2c_cases import CID, PACK, ROOT, Case
from evals.v4_c2c_replay import Replay
from evals.v4_voice_lab import CurrentAssets
from pydantic import ValidationError


@pytest.fixture(scope="module")
def profile():
    return PrivateVoiceProfile.model_validate_json((PACK / "private_voice_profile.json").read_bytes())


def activate(assets, library="profile"):
    assets.activate("G")
    assets.options.private_temperature = 0.82
    assets.options.private_attunement = True
    assets.options.private_library = library


def pick(assets, text, *, verified, pack=None):
    return select_voice_anchors(
        pack=pack or assets.get_voice_anchors(CID), query=text, turn_count=0,
        cfg=assets.options, private_rules=assets.get_config().gates.private_voice,
        owner=True, verified_private=verified,
    )[1]


def test_bound_edits_do_not_mutate_base_or_reviewed_assets(profile):
    assets = CurrentAssets()
    pack = assets.get_voice_anchors(CID)
    style = assets.get_character_card(CID).speech_style
    original = {r.id: r.reply for r in pack.private_pairs}
    additions = {ex.id for ex in profile.examples}
    assert additions and additions.isdisjoint(original)
    assert additions.isdisjoint(r.id for r in pack.pairs)
    applied = {r.id: r.reply for r in pack._profile_pairs}
    assert profile.edits and all(applied[k] == v != original[k] for k, v in profile.edits.items())
    assert profile.owner_private not in style.model_dump_json()
    assert profile.private not in style.model_dump_json()
    assert all(k not in pack.model_dump_json() for k in additions)
    activate(assets)
    for ex in profile.examples:
        if ex.audience == "owner_private":
            # Owner flags alone are insufficient even if every keyword is present.
            rows = pick(assets, ex.other, verified=False)
            assert not any(row.audience == "owner_private" for row in rows)
    for library in ("reviewed", "base"):
        assets.options.private_library = library
        for ex in profile.examples:
            assert additions.isdisjoint(r.id for r in pick(assets, ex.other, verified=True))
        assert style.private_cue(library, verified=True) == style.owner_private_register
        assert not style.private_cue(library, verified=False)


@pytest.mark.asyncio
async def test_private_overlays_reach_only_the_expected_tail_and_rollback(profile):
    assets = CurrentAssets()
    case = Case(
        id="overlay-test", title="合成", probe="", text="我注意到你这次转身的动作进步了，真好看。",
        check="", history=None, audience="owner", history_mode="empty",
        now=datetime(2026, 9, 12, 10, tzinfo=UTC),
    )
    owner_ids = {ex.id for ex in profile.examples if ex.audience == "owner_private"}
    public_ids = {ex.id for ex in profile.examples if ex.audience == "private"}
    replies = {ex.id: ex.reply for ex in profile.examples}
    async with Replay(assets=assets) as lab:
        base, first = await lab._run(case, "A")
        activate(assets, "reviewed")
        reviewed, previous = await lab._run(case, "A")
        for prompt in (first, previous):
            assert profile.owner_private not in prompt.ephemeral_tail
            assert profile.private not in prompt.ephemeral_tail
            assert not set(prompt.used_voice_anchor_ids) & replies.keys()
        activate(assets)
        for who, proof in [
            ("owner", "verified"), ("friend", "verified"), ("owner", "missing"),
            ("owner", "revoked"), ("group_owner", "verified"), ("member", "verified"),
        ]:
            event = replace(case, audience=who)
            row, prompt = await lab._run(event, "A", identity=proof)
            privileged = event.owner and proof == "verified" and not event.group
            assert prompt.messages[0] == first.messages[0]
            assert row["system_hash"] == base["system_hash"]
            assert row["register"] == ("group" if event.group else
                                       "owner_private" if privileged else "private_default")
            assert prompt.ephemeral_tail.count(profile.owner_private) == int(privileged)
            assert prompt.ephemeral_tail.count(profile.private) == int(not event.group and not privileged)
            if privileged:
                assert row["sampling"]["temperature"] == 0.82
                selected, = row["anchor_ids"]
                assert selected in owner_ids and replies[selected] in prompt.ephemeral_tail
            else:
                assert owner_ids.isdisjoint(row["anchor_ids"])
                assert all(replies[k] not in prompt.ephemeral_tail for k in owner_ids)
            if event.group:
                assert public_ids.isdisjoint(row["anchor_ids"])
                assets.options.private_library = "reviewed"
                control, _ = await lab._run(event, "A", identity=proof)
                assert control["request_hash"] == row["request_hash"]
                assets.options.private_library = "profile"

        ordinary = replace(case, audience="friend", text="今天不想听什么道理，先听我说完。")
        row, prompt = await lab._run(ordinary, "A")
        selected, = row["anchor_ids"]
        assert selected in public_ids and replies[selected] in prompt.ephemeral_tail
        assets.options.private_library = "reviewed"
        restored, _ = await lab._run(case, "A")
        assert restored["request_hash"] == reviewed["request_hash"]
        assets.activate("A")
        restored, _ = await lab._run(case, "A")
        assert restored["request_hash"] == base["request_hash"]


@pytest.mark.parametrize("change", [
    {"split_policy": "blind"}, {"private": "<author_note>"},
    {"owner_private": "a" * 241}, {"private": "one\ntwo"}, {"unknown": True},
])
def test_reject_invalid_profile_fields(profile, change):
    with pytest.raises(ValidationError):
        PrivateVoiceProfile.model_validate({**profile.model_dump(), **change})


def test_reject_unbound_or_colliding_overlays(profile):
    assets = CurrentAssets()
    pack = assets.get_voice_anchors(CID)
    card = assets.get_character_card(CID)
    original = pack._profile_pairs
    disabled = next(r.id for r in pack.private_pairs if not r.enabled)
    for update in [
        {"character_id": "foreign"}, {"edits": {"missing": "新句子"}},
        {"edits": {disabled: "新句子"}}, {"examples": [profile.examples[0]] * 2},
        {"examples": [profile.examples[0].model_copy(update={"id": pack.pairs[0].id})]},
    ]:
        with pytest.raises(ValueError):
            profile.model_copy(update=update).bind(card, pack)
        assert pack._profile_pairs is original
    with pytest.raises(ValueError):
        profile.bind(card, VoiceAnchorsPack(character_id=CID))


def test_loader_without_profile_falls_back_and_rejects_invalid_file(tmp_path, profile):
    local = tmp_path / "characters" / CID
    local.mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    for name in ("pipeline.config.yaml", "gates.rules.yaml"):
        shutil.copyfile(ROOT / "configs" / name, tmp_path / "configs" / name)
    for name in ("character_card.json", "lorebook.json", "initial_state.json",
                 "voice_anchors.json", "private_voice_anchors.json"):
        shutil.copyfile(PACK / name, local / name)
    plain = FileSystemAssetProvider(tmp_path)
    pack = plain.get_voice_anchors(CID)
    style = plain.get_character_card(CID).speech_style
    assets = CurrentAssets()
    activate(assets)
    for verified in (True, False):
        assert style.private_cue("profile", verified=verified) == style.private_cue("reviewed", verified=verified)
        text = "你辛苦了，早点休息。"
        assets.options.private_library = "profile"
        actual = pick(assets, text, verified=verified, pack=pack)
        assets.options.private_library = "reviewed"
        assert actual and actual == pick(assets, text, verified=verified, pack=pack)
    invalid = {**profile.model_dump(), "character_id": "other"}
    (local / "private_voice_profile.json").write_text(json.dumps(invalid), encoding="utf8")
    with pytest.raises(ConfigValidationError, match="private voice profile"):
        FileSystemAssetProvider(tmp_path)


def test_profile_only_switch_does_not_rotate_unrelated_examples():
    assets = CurrentAssets()
    assets.options.private_library = "profile"
    assert not assets.options.private_selective and not assets.options.private_rhythm
    pack = assets.get_voice_anchors(CID).model_copy(deep=True)
    example = next(row for row in pack._profile_pairs if row.intent == "self_eval")
    pack._profile_pairs = [example]
    assert not pick(assets, "换个话题吧", verified=True, pack=pack)


@pytest.mark.parametrize("group", [False, True])
def test_assembly_rechecks_a_stale_private_selection(group):
    assets = CurrentAssets()
    activate(assets)
    pack = assets.get_voice_anchors(CID)
    owner = next(row for row in pack._profile_pairs if row.audience == "owner_private")
    ordinary = next(row for row in pack._profile_pairs if row.audience == "private")
    ctx = ContextOrchestrator(
        budget_config=assets.get_config().pipeline.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
    )
    room = GroupContext(mode="group", speaker_id="user", speaker_name="某人", mentioned_bot=True) if group else None
    out = ctx.assemble(
        card=assets.get_character_card(CID), state=assets.get_initial_state(CID, "test"),
        history=[], user_input="我想想", time_delta=TimeDeltaInfo(elapsed_seconds=0),
        time_delta_text="下午", execution_path="fast_path", lorebook_hits=[], episodic_hits=[],
        deflect_in_character=False, next_turn_anchor="", voice_anchor_pairs=[owner, ordinary],
        group_context=room,
    )
    assert out.used_voice_anchor_ids == ([] if group else [ordinary.id])
    assert owner.reply not in out.ephemeral_tail
    assert (ordinary.reply in out.ephemeral_tail) == (not group)
