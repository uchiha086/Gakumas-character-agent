"""M1 replay with real QQ policy, dialogue pipeline, memory-only SQLite and no external research.

Only the generator may be connected to a paid provider. All other model calls are deterministic
fixtures. We never replay private user messages and never use a production session.
"""
from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import timedelta
from typing import Any

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.canon_store import InMemoryCanonStore
from backend.adapters.embedding_provider import FastEmbedProvider
from backend.adapters.jieba_tokenizer import PerCharacterJiebaTokenizer
from backend.adapters.qq_bot.audience import speaker_policy_for_actor, verified_qq_audience
from backend.adapters.qq_bot.session_router import QQIncomingMessage, build_session_id
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer2_context_rag.context_orchestrator import (
    AssembledPrompt,
    ContextOrchestrator,
    _format_few_shots,
    _render_style_block,
)
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.models import (
    CharacterCard,
    GroupContext,
    GroupMessageItem,
    LlmChunk,
    VoiceAnchor,
)
from backend.engine.shared.protocols import LLMClientProtocol

from evals.v4_c2c_cases import (
    ARMS,
    CANDIDATE,
    CID,
    CONFIG_REVISIONS,
    GATE_REVISIONS,
    ROOT,
    Candidate,
    Case,
    prepare_cards,
    reviewed_config_pair,
)
from evals.voice_pairs import fingerprint


class LocalEmbeddings(FastEmbedProvider):
    """A rehearsal should never trigger a model download."""

    def _load_sync(self) -> Any:
        from fastembed import TextEmbedding

        return TextEmbedding(model_name=self._config.model, cache_dir=self._cache_dir,
                             local_files_only=True)


class ReplayClient:
    """Record requests at the stream boundary. No auxiliary model calls or hidden retries."""

    def __init__(self) -> None:
        self.client: LLMClientProtocol | None = None
        self.expected = ""
        self.calls = 0
        self.request = ""
        self.sampling: dict[str, Any] = {}
        self.model = ""
        self.intent = "chat"
        self.fault = ""

    async def understand_json(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        return ('{"intent":"' + self.intent + '","confidence":"medium","knowledge_gap":false,'
                '"participation":"engage"}', {})

    async def complete_json(self, **kwargs: Any) -> str:
        return "{}"

    async def complete_text(self, **kwargs: Any) -> str:
        return ""

    async def stream_chat(
        self, *, messages: list[dict[str, str]], model: str, sampling: dict[str, Any],
        timeout_seconds: float,
    ) -> AsyncIterator[LlmChunk]:
        self.calls += 1
        if self.calls > 1:
            self.fault = "unexpected_retry"
            raise RuntimeError(self.fault)
        self.model = model
        self.sampling = sampling.copy()
        self.request = fingerprint([messages, model, sampling])
        if self.client is None:
            # This body is never exported or presented as the character's answer.
            yield LlmChunk(delta="[expr:neutral]这段话我记得很清楚。")
            return
        if not self.expected or self.request != self.expected:
            self.fault = "request_changed_after_preflight"
            raise RuntimeError(self.fault)
        async for chunk in self.client.stream_chat(
            messages=messages, model=model, sampling=sampling, timeout_seconds=timeout_seconds,
        ):
            yield chunk


class ReplayAssets(FileSystemAssetProvider):
    """Replay the frozen card with one reviewed pipeline and gate configuration."""

    def __init__(self) -> None:
        pair = reviewed_config_pair()
        super().__init__(ROOT)
        # Frozen v4 comparisons start from the pre-4.2 language and library.
        voice = self.get_config().pipeline.context_budget.voice_anchor_rag
        voice.natural_bilingual, voice.private_library = False, "base"
        candidate = Candidate.model_validate_json(CANDIDATE.read_bytes())
        self.variants = prepare_cards(self, candidate, expected_config=pair)
        self.pipeline_config_sha256, self.gate_rules_sha256 = pair
        self.config_revision = CONFIG_REVISIONS[pair]
        self.gate_revision = GATE_REVISIONS[self.gate_rules_sha256]
        self.base_card_sha256 = candidate.base_card_sha256

    def get_character_card(self, character_id: str) -> CharacterCard:
        if character_id == CID:
            return self.variants["A"]
        return super().get_character_card(character_id)

    def list_characters(self) -> list[CharacterCard]:
        return [self.get_character_card(card.id) for card in super().list_characters()]


class ReplayContext(ContextOrchestrator):
    """Inject an isolated card only at assembly, leaving route, evidence and selection unchanged."""

    def __init__(self, assets: ReplayAssets, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.cards = assets.variants
        self.renderers = {label: ContextOrchestrator(**kwargs) for label in ARMS}
        self.arm = "A"
        self.prompt: AssembledPrompt | None = None
        self.anchors: list[VoiceAnchor] = []
        self.natural_trimmed: list[str] = []
        self.plan_hash = ""

    def assemble(self, **kwargs: Any) -> AssembledPrompt:
        base = None
        if self.arm == "D":
            kwargs["card"] = self.cards["A"]
            base = self.renderers["A"].assemble(**kwargs)
        kwargs["card"] = self.cards[self.arm]
        result = self.renderers[self.arm].assemble(**kwargs, omit_dynamic_anchors=self.arm == "B")
        natural = list(result.trimmed_items)
        if base is not None and base.trimmed_items != natural:
            # D can free space for another story. Change only Msg 0 in the final A request,
            # retaining the complete original evidence and its actual budget accounting.
            delta = result.prompt_token_breakdown["static"] - base.prompt_token_breakdown["static"]
            tokens = base.estimated_tokens + delta
            limit = kwargs.get("max_total_tokens_override") or self._budget.max_total_tokens
            if tokens > limit or base.exceeds_budget:
                raise ValueError("Cannot keep A's evidence and respect the configured budget")
            result = replace(
                base, messages=[result.messages[0], *base.messages[1:]], estimated_tokens=tokens,
                system_prompt_hash=result.system_prompt_hash,
                prompt_token_breakdown={**base.prompt_token_breakdown, "static": result.prompt_token_breakdown["static"]},
            )
        if self.prompt is None:
            self.plan_hash = fingerprint(kwargs["reply_plan"].model_dump(mode="json")) if kwargs.get("reply_plan") else ""
            self.natural_trimmed = natural
            self.prompt = result
            self.anchors = list(kwargs.get("voice_anchor_pairs") or [])
        return result


def _note(prompt: AssembledPrompt) -> str:
    return prompt.ephemeral_tail.split("<author_note>\n", 1)[1].split("\n</author_note>", 1)[0]


def _anchor_block(anchors: list[VoiceAnchor], kept: list[str]) -> str:
    if not kept:
        return ""
    return _render_style_block(
        style_hits=[], voice_plan=None, voice_anchor_pairs=[a for a in anchors if a.id in kept],
        max_ex_chars=0, voice_guidance_cfg=None,
    )


def check_deltas(
    case: Case, prompts: dict[str, AssembledPrompt], cards: dict[str, CharacterCard],
    anchors: list[VoiceAnchor],
) -> None:
    """Fail if any byte outside the declared variant changed, even on a budget boundary."""
    a, b, c, d = (prompts[label] for label in ARMS)
    for prompt in (a, b, c, d):
        if not prompt.messages or prompt.messages[-1] != {"role": "user", "content": prompt.ephemeral_tail}:
            raise ValueError(f"{case.id}: user message differs from captured tail")
    for other in (b, c, d):
        if (other.trimmed_items != a.trimmed_items or other.exceeds_budget or a.exceeds_budget
                or other.messages[1:-1] != a.messages[1:-1]):
            raise ValueError(f"{case.id}: budget or history drift, cannot compare")
    block = _anchor_block(anchors, a.used_voice_anchor_ids)
    if (b.messages[:-1] != a.messages[:-1] or b.used_voice_anchor_ids
            or (block and a.ephemeral_tail.count(block) != 1)
            or b.ephemeral_tail != (a.ephemeral_tail.replace(block, "", 1) if block else a.ephemeral_tail)):
        raise ValueError(f"{case.id}: B changed content outside the dynamic examples")
    expected = a.ephemeral_tail
    if case.audience == "owner":
        old = _note(a).splitlines()[0]
        lead, sep, _ = old.partition("。")
        if not sep or "像平时给朋友发消息" not in old or c.voice_register != "owner_private":
            raise ValueError(f"{case.id}: private register did not replace the default")
        new = lead + sep + cards["C"].speech_style.owner_private_register
        expected = expected.replace("<author_note>\n" + old, "<author_note>\n" + new, 1)
    if (c.messages[:-1] != a.messages[:-1] or c.ephemeral_tail != expected
            or c.used_voice_anchor_ids != a.used_voice_anchor_ids):
        raise ValueError(f"{case.id}: C changed more than the verified private note")
    before, after = _format_few_shots(cards["A"]), _format_few_shots(cards["D"])
    original = a.messages[0]["content"]
    if (original.count(before) != 1 or before == after
            or original.replace(before, after, 1) != d.messages[0]["content"]
            or d.messages[1:] != a.messages[1:] or a.system_prompt_hash == d.system_prompt_hash):
        raise ValueError(f"{case.id}: D changed more than the six static examples")


def _event(case: Case) -> tuple[QQIncomingMessage, GroupContext | None]:
    # No bridge, sender or server is started. These are generated fixtures in an isolated process.
    actor = "fixture_owner" if case.owner else "fixture_visitor"
    msg = QQIncomingMessage(
        channel_type="group" if case.group else "c2c", content=case.text, msg_id=case.id,
        member_openid=actor if case.group else "", group_openid="lab" if case.group else "",
        user_openid="" if case.group else actor, received_at=case.now,
    )
    if not case.group:
        return msg, None
    recent = []
    if case.history:
        recent = [
            GroupMessageItem(speaker_id=actor, speaker_name="小林", content=case.history[0], message_id="q1"),
            GroupMessageItem(speaker_id="bot", speaker_name="琴音", is_bot=True,
                             content=case.history[1], message_id="a1"),
        ]
    return msg, GroupContext(
        mode="group", speaker_id=actor, speaker_name="小林", group_scope="lab",
        mentioned_bot=True, recent_messages=recent, trigger_message_id=case.id,
    )


class Replay:
    def __init__(
        self, *, bge: bool = False, assets: ReplayAssets | None = None, client: ReplayClient | None = None,
    ) -> None:
        assets = self.assets = assets if assets is not None else ReplayAssets()
        cfg = assets.get_config()
        self.ctx = ReplayContext(
            assets, budget_config=cfg.pipeline.context_budget,
            dialogue_template=assets.get_prompt_template("dialogue_generator"),
            eviction_template=assets.get_prompt_template("block_eviction_summarizer"),
            never_say_hard_exclude=cfg.gates.post_gate.never_say_hard_exclude,
        )
        self.client = client if client is not None else ReplayClient()
        tokenizer = PerCharacterJiebaTokenizer()
        tokenizer.load_character_terms(CID, [t for e in assets.get_lorebook(CID).entries for t in e.triggers])
        self.store = SQLiteSessionStore(":memory:", tokenizer=tokenizer)
        self.embed = LocalEmbeddings(cfg.pipeline.embeddings, base_dir=ROOT) if bge else None
        canon = InMemoryCanonStore(
            assets=assets, tokenizer=tokenizer, embedding_provider=self.embed,
            cache_dir=ROOT / cfg.pipeline.embeddings.local_cache_dir if bge else None,
        )
        self.engine = TurnOrchestrator(
            assets=assets, store=self.store, llm_client=self.client, context=self.ctx,
            embedding_provider=self.embed, canon_store=canon,
        )

    async def __aenter__(self) -> Replay:
        if self.embed is not None:
            await self.embed.warmup()
        await self.store.initialize()
        return self

    async def __aexit__(self, *args: object) -> None:
        try:
            await self.engine.shutdown()
        finally:
            await self.store.close()

    async def _run(
        self, case: Case, arm: str, *, client: LLMClientProtocol | None = None, expected: str = "",
        identity: str = "verified",
    ) -> tuple[dict[str, Any], AssembledPrompt]:
        msg, group = _event(case)
        sid = build_session_id(msg, "per_user")
        state = self.assets.get_initial_state(CID, sid)
        state.last_interaction_at = case.now - (
            timedelta(days=5) if case.history_mode == "gap" else timedelta(seconds=22)
        )
        state.turn_count = int(bool(case.history))
        await self.store.create_session(state)
        policy = speaker_policy_for_actor(is_owner=case.owner, allow_long_term_memory=True)
        proof = verified_qq_audience(msg, session_id=sid, owner_lock=True, owner_match=case.owner)
        if identity == "missing":
            proof = None
        elif identity == "revoked":
            policy = speaker_policy_for_actor(is_owner=False, allow_long_term_memory=True)
        self.ctx.prompt = None
        self.ctx.arm = arm
        self.client.client, self.client.expected = client, expected
        self.client.calls, self.client.request, self.client.fault = 0, "", ""
        self.client.intent = "canon" if case.id.startswith("practice-2.") else "chat"
        trace: dict[str, Any] = {}
        try:
            if case.history and not group:
                await self.store.append_turn_messages(
                    sid, turn_index=1, user_content=case.history[0], assistant_content=case.history[1]
                )
            start = time.perf_counter()
            first = None
            async for ev in self.engine.run_turn_stream(
                session_id=sid, user_input=case.text, now=case.now,
                group_context=group, speaker_policy=policy, verified_audience=proof,
            ):
                if ev.event == "bubble_chunk" and first is None:
                    first = round((time.perf_counter() - start) * 1000)
                if ev.event == "error":
                    raise RuntimeError(f"{case.id}: {ev.data.get('code', 'engine_error')}")
                if ev.event == "trace_complete":
                    trace = ev.data
            prompt: AssembledPrompt | None = self.ctx.prompt
            if not trace or not prompt or self.client.calls != 1 or self.client.fault:
                raise RuntimeError(f"{case.id}/{arm}: {self.client.fault or 'missing request or trace'}")
            request = fingerprint([prompt.messages, self.client.model, self.client.sampling])
            if request != self.client.request or trace["system_prompt_hash"] != prompt.system_prompt_hash:
                raise RuntimeError(f"{case.id}/{arm}: generator did not receive captured messages")
            if trace["aborted"] or not trace["final_output"].strip() or trace["post_gate"]["used_fallback"]:
                raise RuntimeError(f"{case.id}/{arm}: generation failed or substituted")
            if self.client.client and first is None:
                raise RuntimeError(f"{case.id}/{arm}: no visible output")
            data = {
                "request_hash": request, "system_hash": prompt.system_prompt_hash,
                "estimated_tokens": prompt.estimated_tokens, "model": self.client.model,
                "sampling": self.client.sampling, "register": prompt.voice_register,
                "author_note": _note(prompt), "anchor_ids": prompt.used_voice_anchor_ids,
                "trimmed": prompt.trimmed_items, "natural_trimmed": self.ctx.natural_trimmed,
                "budget_locked": self.ctx.natural_trimmed != prompt.trimmed_items,
                "selected": [a.id for a in self.ctx.anchors],
                "anchor_block": _anchor_block(self.ctx.anchors, prompt.used_voice_anchor_ids),
                "canon_ids": prompt.used_canon_ids, "scene_ids": prompt.used_canon_scene_ids,
                "line_ids": prompt.used_canon_line_ids, "history_ids": prompt.history_turn_ids,
                "route": trace["execution_path"], "gate": trace["post_gate"] if client else None,
                "answer": trace["final_output"] if client else None,
                "visible_ttft_ms": first if client else None,
                "usage": trace["cache_metrics"] if client else None,
                "voice_trace": trace["rag_retrieval"]["retrieval_status"]["voice"],
                "gap": trace["time_delta"]["gap_bucket"],
            }
            return data, prompt
        finally:
            self.client.client = None
            await self.engine.async_queue.drain_session(sid)
            await self.store.delete_session(sid)

    async def compare(self, case: Case) -> dict[str, Any]:
        arms: dict[str, dict[str, Any]] = {}
        prompts: dict[str, AssembledPrompt] = {}
        for label in ARMS:
            arms[label], prompts[label] = await self._run(case, label)
        check_deltas(case, prompts, self.ctx.cards, self.ctx.anchors)
        if (arms["A"]["request_hash"] == arms["B"]["request_hash"]) == bool(arms["A"]["anchor_ids"]):
            raise ValueError(f"{case.id}: B exposure differs from the request")
        for key in ("model", "sampling", "selected", "route", "gap"):
            if any(row[key] != arms["A"][key] for row in arms.values()):
                raise ValueError(f"{case.id}: inconsistent {key}")
        return {
            "id": case.id, "title": case.title, "probe": case.probe, "question": case.text,
            "expected_behavior": case.check, "audience": case.audience, "history_mode": case.history_mode,
            "fixture_hash": case.fixture_hash, "history": case.history, "arms": arms,
            "dynamic_exposed": bool(arms["A"]["anchor_ids"]), "status": "verified",
        }

    async def generate(
        self, case: Case, label: str, client: LLMClientProtocol, *, expected: str,
    ) -> dict[str, Any]:
        data, _ = await self._run(case, label, client=client, expected=expected)
        return data
