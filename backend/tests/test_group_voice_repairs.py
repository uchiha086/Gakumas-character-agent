"""Offline regressions for group-chat ephemeral-tail prompt repairs and Kotone pack updates."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer1_perception.group_address import decide_participation
from backend.engine.layer1_perception.understanding import interpret, select_topic
from backend.engine.layer2_context_rag.context_orchestrator import ContextOrchestrator
from backend.engine.layer2_context_rag.lorebook import LorebookRetriever
from backend.engine.layer3_agent_loop.reply_plan import plan_reply
from backend.engine.shared.config import LorebookBudgetConfig
from backend.engine.shared.models import (
    CharacterState,
    ConversationProfile,
    ConversationState,
    ConversationUnderstanding,
    GroupContext,
    GroupImageItem,
    GroupMessageItem,
    GroupPublicMemory,
    GroupSocial,
    Lorebook,
    RetrievalPlan,
    SpeakerPolicy,
    TimeDeltaInfo,
)
from backend.tests.conftest import REPO_ROOT
from jsonschema import Draft202012Validator

FIXED_NOW = datetime(2026, 12, 28, 10, 0, tzinfo=UTC)
CHAR_ID = "fujita_kotone"


def _assets() -> FileSystemAssetProvider:
    return FileSystemAssetProvider(REPO_ROOT)


def _orchestrator(assets: FileSystemAssetProvider) -> ContextOrchestrator:
    cfg = assets.get_config()
    return ContextOrchestrator(
        budget_config=cfg.pipeline.context_budget,
        dialogue_template=assets.get_prompt_template("dialogue_generator"),
        eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
        never_say_hard_exclude=cfg.gates.post_gate.never_say_hard_exclude,
    )


def _assemble_tail(
    *,
    user_input: str,
    group: GroupContext | None,
    session_id: str = "qq_grp_demo",
    native: bool = True,
    public_memories: list[GroupPublicMemory] | None = None,
    speaker_policy: SpeakerPolicy | None = None,
    deflect: bool = False,
) -> tuple[str, str, str]:
    assets = _assets()
    card = assets.get_character_card(CHAR_ID)
    state = assets.get_initial_state(CHAR_ID, session_id)
    orch = _orchestrator(assets)
    assembled = orch.assemble(
        card=card,
        state=state,
        history=[],
        user_input=user_input,
        time_delta=TimeDeltaInfo(elapsed_seconds=0, gap_bucket="continuous", local_time_of_day="afternoon"),
        time_delta_text="下午 15:00",
        execution_path="fast_path",
        lorebook_hits=[],
        episodic_hits=[],
        deflect_in_character=deflect,
        next_turn_anchor="",
        group_context=group,
        group_public_memories=public_memories,
        speaker_policy=speaker_policy,
        native_group_history=native,
        group_register_note=card.speech_style.group_register if group else "",
        now=FIXED_NOW,
    )
    tail = assembled.ephemeral_tail
    note = tail.split("<author_note>")[1].split("</author_note>")[0]
    return assembled.system_prompt_hash, tail, note


@pytest.mark.parametrize("native", [True, False])
def test_group_ordinary_tail_covers_interaction_discipline_and_hygiene(native: bool) -> None:
    group = GroupContext(
        mode="group",
        group_name="日常群",
        speaker_id="u1",
        speaker_name="阿满",
        recent_messages=[
            GroupMessageItem(speaker_id="u2", speaker_name="小周", content="刚才嗓子有点疼"),
        ],
        recent_images=[
            GroupImageItem(image_id="im1", speaker_name="小周", caption="一杯热水的照片"),
        ],
    )
    pub = [GroupPublicMemory(id="gp1", content="上周群里聊过周末去爬山")]
    _, tail, note = _assemble_tail(
        user_input="我今天头有点晕",
        group=group,
        session_id="local_grp",
        native=native,
        public_memories=pub,
    )
    assert "像朋友水群一样干脆利落" in note
    assert "群聊随口接一句就好" in note
    assert "少分段、少用破折号或引号点评" in note
    assert "别硬扯无关旧事" in note
    assert "明确问问题时再答全" in note
    assert "普通群友" in note
    assert "公开群聊" in note
    assert "失落者与接替者" not in note
    assert "委托人、受话人" not in note
    assert "群记忆仅作参考，无关别硬提" in note
    assert "仅在追问或相关时参考，不当图片解说员" in tail
    assert len(note.strip()) <= 260


def test_group_proactive_image_share_uses_brief_single_reaction_without_narration() -> None:
    group = GroupContext(
        mode="group",
        speaker_id="u1",
        speaker_name="阿满",
        sampled=True,
        social=GroupSocial(target="room", reason="image_share", priority=True),
    )
    _, _, note = _assemble_tail(user_input="[附带1张图片]", group=group, session_id="qq_grp_room")
    assert "像群友一样顺着对方发图/表情包的情绪接一句" in note
    assert "别描述画面细节" in note
    assert "别分段" in note
    assert "失落者与接替者" not in note
    assert "启用表情包时" in note and "这条台词只发文字" not in note
    assert len(note.strip()) <= 260


def test_group_delegated_greeting_separates_requester_and_addressee_and_saves_face() -> None:
    group = GroupContext(
        mode="group",
        speaker_id="req1",
        speaker_name="阿岚",
        interaction_target="小雨",
        mentioned_names=["小雨"],
    )
    _, tail, note = _assemble_tail(
        user_input="帮我跟小雨打个招呼",
        group=group,
        speaker_policy=SpeakerPolicy(is_owner=True, role_directive="当前发言人是你的制作人。"),
    )
    assert "分清委托人和受话人" in note
    assert "直接对指定对话对象说话" in note
    assert "不向发言人解释、汇报或转述委托" in note
    assert "公开场合照顾双方面子" in note
    assert "直接自然问好" in note
    assert "小雨" not in note
    assert "发言人：阿岚（指定对话对象：小雨）" in tail.split("<user_message>")[1]


@pytest.mark.parametrize(
    ("user_input", "expect_greeting"),
    [
        ("重新和小雨问个好", True),
        ("别跟小雨打招呼，直接问她吃饭没", False),
        ("刚才已经跟小雨打过招呼了", False),
        ("你刚才跟小雨问好了", False),
    ],
)
def test_group_delegated_greeting_directive_only_for_actual_greeting(
    user_input: str, expect_greeting: bool
) -> None:
    group = GroupContext(
        mode="group",
        speaker_id="req1",
        speaker_name="阿岚",
        interaction_target="小雨",
        mentioned_names=["小雨"],
    )
    _, _, note = _assemble_tail(user_input=user_input, group=group, session_id="qq_grp_delegated")
    assert "直接对指定对话对象说话" in note
    assert "公开场合照顾双方面子" in note
    assert "小雨" not in note
    if expect_greeting:
        assert "直接自然问好" in note
    else:
        assert "直接自然问好" not in note
        assert "别强行寒暄" in note


def test_dm_prompt_and_frozen_system_prefix_remain_isolated() -> None:
    dm_hash, dm_tail, dm_note = _assemble_tail(user_input="今天好累啊", group=None, session_id="dm_1")
    grp_hash, _, _ = _assemble_tail(
        user_input="今天好累啊",
        group=GroupContext(mode="group", speaker_id="u1", speaker_name="阿满"),
        session_id="qq_grp_1",
    )
    assert dm_hash == grp_hash
    for group_only in (
        "委托人、受话人",
        "看清谁在接谁的话",
        "谁问谁答别混",
        "公开场合照顾面子",
        "不凭空补个人经历",
        "普通群友按实际熟悉程度",
        "不强拼过时群史",
        "不当图片解说员",
        "不要假装能定时提醒",
        "发言人昵称前缀",
        "只聊公开话题",
        "避免别扭中文",
    ):
        assert group_only not in dm_note and group_only not in dm_tail


def test_kotone_conversation_profile_validates_and_triggers_persona_reactions() -> None:
    assets = _assets()
    cfg = assets.get_config()
    raw = json.loads(
        (REPO_ROOT / "characters/fujita_kotone/conversation_profile.json").read_text(encoding="utf-8")
    )
    schema = json.loads((REPO_ROOT / "schemas/conversation_profile.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(raw)
    profile = ConversationProfile.model_validate(raw)

    cases = [
        ("今天刚发工资，这点奖金够不够回本", "收入"),
        ("我今天花了800块买你的周边", "心疼钱"),
        ("你刚才唱得真好，超可爱！", "爱被夸"),
        ("我今天有点不舒服，头疼还落选了", "不预设玩笑或原因"),
        ("这次比赛我可不服气，下回一定要赢过她", "要强"),
        ("她没选上，临时换人接替会不会很尴尬", "失落者与接替者"),
    ]
    for query, expected_fragment in cases:
        plan = plan_reply(
            query,
            ConversationState(),
            profile,
            None,
            cfg.pipeline.conversation,
            cfg.gates,
            group_chat=True,
        )
        joined = "".join(plan.cues)
        assert expected_fragment in joined, (query, plan.cues)
    praise_plan = plan_reply(
        "你刚才表现真好，夸你一句",
        ConversationState(),
        profile,
        None,
        cfg.pipeline.conversation,
        cfg.gates,
        group_chat=True,
    )
    assert "勿复制其他角色口癖" in "".join(praise_plan.cues)
    unrelated_plan = plan_reply(
        "今天天气不错",
        ConversationState(),
        profile,
        None,
        cfg.pipeline.conversation,
        cfg.gates,
        group_chat=True,
    )
    assert "失落者与接替者" not in "".join(unrelated_plan.cues)


class _PromptReader:
    def __init__(self, intent: str) -> None:
        self.intent = intent
        self.system = ""

    async def complete_json(self, **kwargs: Any) -> str:
        self.system = kwargs["messages"][0]["content"]
        return json.dumps(
            {
                "intent": self.intent,
                "speech_act": "other",
                "knowledge_gap": False,
                "topic": "天气",
                "query": "",
                "terms": [],
                "links": [],
                "target": "room",
                "participation": "react",
                "confidence": "medium",
                "social_hold": "",
            }
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reason", "visual", "intent"),
    [
        ("everyday", "", "chat"),
        ("image_share", "画面主体：一只橘猫趴在键盘上睡觉。", "image"),
    ],
)
async def test_group_understanding_prompt_separates_rejecting_advice_from_stopping(
    reason: str, visual: str, intent: str
) -> None:
    assets = _assets()
    cfg = assets.get_config()
    group = GroupContext(
        mode="group",
        sampled=True,
        speaker_id="u1",
        speaker_name="阿满",
        social=GroupSocial(target="room", reason=reason, priority=True, motive="reading"),
    )
    topic = select_topic("今天天气不错", group, FIXED_NOW, cfg)
    reader = _PromptReader(intent)
    result = await interpret(reader, "藤田琴音", "今天天气不错", topic, cfg, visual=visual)
    assert result.status == "ok"
    system = reader.system
    assert "只有明确要求停止或话题收尾时才予以尊重并让 participation 填 silent" in system
    assert "拒绝建议不等于拒绝交流" in system
    assert "仍可回应感受或完成新请求" in system
    assert "明确停止或话题收尾 closed" in system
    assert "仅拒绝建议但仍要倾诉或有新请求不算 closed" in system
    if reason == "image_share":
        assert "明确停止或话题收尾（closed）" in system
        assert "仅拒绝建议不等于停止" in system
    assert "对方要求停止、收尾或拒绝建议" not in system
    assert "停止或拒绝建议/收尾 closed" not in system


def test_understanding_closed_hold_still_vetoes_group_participation() -> None:
    assets = _assets()
    cfg = assets.get_config()
    group = GroupContext(
        mode="group",
        sampled=True,
        speaker_id="u1",
        speaker_name="甲",
        social=GroupSocial(target="room", reason="everyday", priority=True, motive="reading"),
    )
    understood = ConversationUnderstanding(
        status="ok",
        plan=RetrievalPlan(
            intent="chat",
            target="room",
            participation="react",
            confidence="medium",
            social_hold="closed",
        ),
    )
    payload: dict[str, Any] = {"reason": "skipped:no_opening", "should_reply": False}
    allowed = decide_participation(
        group,
        payload,
        understood,
        True,
        cfg,
        FIXED_NOW,
        motive="想聊聊看书的感觉。",
    )
    assert not allowed
    assert payload["reason"] == "skipped:social"
    assert payload["silence_reason"] == "model_hold"
    assert payload["social_hold"] == "closed"


def test_kotone_lorebook_sekaiichi_aliases_and_solo1_precision() -> None:
    raw = json.loads((REPO_ROOT / "characters/fujita_kotone/lorebook.json").read_text(encoding="utf-8"))
    lore_schema = json.loads(
        (REPO_ROOT / "schemas/memory_item.schema.json").read_text(encoding="utf-8")
    )["properties"]["lorebook_entry"]
    validator = Draft202012Validator(lore_schema)
    for entry in raw["entries"]:
        validator.validate(entry)
        for trig in entry["triggers"]:
            assert len(trig.strip()) >= 2

    lb = Lorebook.model_validate(raw)
    st = CharacterState(character_id=CHAR_ID, session_id="s_song")
    ret = LorebookRetriever(LorebookBudgetConfig(max_entries=5, min_trigger_chars=2, context_scan_depth=0))

    positive_queries = [
        "世界第一可爱是你唱的吗",
        "我很喜欢《世界第一可爱》",
        "世界第一可爱的我",
        "世界一可爱这首歌",
        "你solo1是什么",
        "你的solo1叫什么",
        "你 solo1 是哪首",
        "你的 solo1 很好听",
        "你的首支solo是什么",
        "你第一首solo叫啥",
        "琴音solo1是什么",
        "琴音的solo1",
    ]
    for query in positive_queries:
        hits = ret.retrieve(lorebook=lb, state=st, query=query, self_terms=["藤田琴音"])
        assert hits, f"Expected lore hit for {query!r}"
        assert any("世界一可愛い私" in (e.title + e.content) for e in hits), (query, [e.id for e in hits])

    # Lyrics / no-hallucination guardrail present on solo overview & alias entries.
    lyrics_hits = ret.retrieve(lorebook=lb, state=st, query="唱两句世界第一可爱歌词", self_terms=["藤田琴音"])
    assert any("不编造" in e.content or "不要编造" in e.content for e in lyrics_hits)

    # Pure praise must NOT hijack with song trivia.
    praise_hits = ret.retrieve(lorebook=lb, state=st, query="琴音真是世界第一可爱！", self_terms=["藤田琴音"])
    assert all("世界一可愛い私" not in (e.title + e.content) for e in praise_hits), [e.id for e in praise_hits]

    # Generic or third-party solo1 queries must NOT falsely match Kotone's song.
    negative_solo1 = [
        "咲季的solo1是什么",
        "咲季solo1叫什么",
        "手毬solo1好听吗",
        "清夏的solo1是哪首",
        "广solo1",
        "千奈的solo1",
        "solo1是什么意思",
    ]
    for query in negative_solo1:
        hits = ret.retrieve(lorebook=lb, state=st, query=query, self_terms=["藤田琴音"])
        assert all("世界一可愛い私" not in (e.title + e.content) for e in hits), (query, [e.id for e in hits])


def test_sekaiichi_lore_entries_stay_idempotent_under_enrich_lorebook() -> None:
    import scripts.enrich_canon_pack as m

    raw = json.loads((REPO_ROOT / "characters/fujita_kotone/lorebook.json").read_text(encoding="utf-8"))
    # Keep non-cfact entries and simulate a corpus world_facts row for 1st solo.
    base = {
        **raw,
        "entries": [e for e in raw["entries"] if not str(e.get("id", "")).startswith("lore_cfact_")],
    }
    sim_fact = {
        "id": "wf_song_sekaiichi",
        "category": "official_music",
        "title": "1st个人曲《世界一可愛い私》",
        "entities": ["世界一可愛い私", "HoneyWorks", "4K HDR MV"],
        "fact": "演唱：藤田ことね，作词・作曲・编曲：HoneyWorks。代表性可爱偶像曲，体现她以“世界第一/宇宙第一可爱”包装的自信与感染力，官方已公开 4K HDR 3D ライブ MV。",
    }
    enriched = m.enrich_lorebook(base, [sim_fact], [])
    by_id_before = {e["id"]: e for e in base["entries"]}
    by_id_after = {e["id"]: e for e in enriched["entries"]}
    for eid in (
        "lore_solo_song_overview",
        "lore_song_sekaiichi",
        "lore_song_sekaiichi_self_solo",
        "lore_song_sekaiichi_zh_short",
    ):
        assert by_id_after[eid] == by_id_before[eid], eid
