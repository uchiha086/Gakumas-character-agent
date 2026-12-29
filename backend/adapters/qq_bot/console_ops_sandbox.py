"""ConsoleOps isolated in-memory sandbox and script-runner mixin (B8b)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.adapters.qq_bot.telemetry import QQInvocationRecord, QQTelemetryHub
from backend.adapters.sqlite_store import SQLiteSessionStore
from backend.engine.layer4_post_gate.state_transition_gate import StateTransitionGate
from backend.engine.orchestrator import TurnOrchestrator
from backend.engine.shared.errors import SessionNotFoundError
from backend.engine.shared.models import (
    CharacterState,
    GroupContext,
    SpeakerPolicy,
    TurnDebugOverrides,
    TurnTrace,
    utc_now,
)
from backend.engine.shared.protocols import LLMClientProtocol

_FAULT_MODES = ("", "llm_timeout", "llm_500", "llm_400_risk", "embed_fail")


class _SimTelemetryProxy:
    """Routes simulated bridge telemetry to record_simulated without polluting live stats/sessions."""

    def __init__(self, hub: QQTelemetryHub) -> None:
        self._hub = hub
        self.performance = hub.performance

    def next_event_id(self) -> int:
        return self._hub.next_event_id()

    def update_session_queue(self, **kwargs: Any) -> None:
        return None

    def record(self, rec: QQInvocationRecord, *, turn_count: int | None = None) -> None:
        self._hub.record_simulated(rec)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._hub, name)


class _ConsoleOpsSandboxMixin:
    """Mixin holding isolated in-memory sandbox chat, fault injection, and gate trial helpers."""

    if TYPE_CHECKING:
        bridge: Any
        _sandbox_store: SQLiteSessionStore | None
        _sandbox_orch: TurnOrchestrator | None
        _sim_store: SQLiteSessionStore | None
        _sim_orch: TurnOrchestrator | None
        _sim_bridge: Any
        _sandbox_llm: Any
        _sandbox_embed: Any
        _sandbox_assets: FileSystemAssetProvider | None
        _sandbox_lock: asyncio.Lock
        fault_mode: str
        def audit(self, action: str, *, target: str = "", before: Any = None, after: Any = None, note: str = "") -> dict[str, Any]: ...
        def _default_character_id(self) -> str: ...
        def _default_policy_for_session(self, session_id: str) -> Any: ...
        def _parse_identity(self, session_id: str) -> tuple[str, str, str]: ...
        def _group_context_for(self, session_id: str | None, override: GroupContext | None) -> GroupContext | None: ...
        def turn_overrides_for_session(self, session_id: str) -> TurnDebugOverrides | None: ...
        def effective_speaker_policy(self, session_id: str, policy: SpeakerPolicy | None) -> SpeakerPolicy | None: ...

    async def _ensure_sandbox(
        self, *, force_new: bool = False
    ) -> tuple[SQLiteSessionStore, TurnOrchestrator]:
        if force_new and self._sandbox_orch is not None:
            try:
                await self._sandbox_orch.async_queue.drain_all(timeout=5.0)
            except Exception:
                pass
            if self._sandbox_store is not None:
                await self._sandbox_store.close()
            self._sandbox_orch = None
            self._sandbox_store = None
        if self._sandbox_store is not None and self._sandbox_orch is not None:
            return self._sandbox_store, self._sandbox_orch

        sb_store = SQLiteSessionStore(":memory:")
        await sb_store.initialize()
        root_attr = getattr(self.bridge.assets, "root", None)
        if isinstance(root_attr, Path):
            sb_assets: Any = FileSystemAssetProvider(root_attr)
            self._sandbox_assets = sb_assets
            from backend.adapters.qq_bot.opencode_mode import project_slots, slot_values

            live = self.bridge.assets.get_config().pipeline
            sb_assets.get_config().pipeline.web_search._strategy = live.web_search._strategy
            if live.llm_provider.opencode_only:
                project_slots(sb_assets.get_config().pipeline, slot_values(live), only=True)
        else:
            sb_assets = self.bridge.assets
        from backend.adapters.qq_bot.console_ops import FaultEmbedProvider, FaultInjectingLLM

        inner_llm: LLMClientProtocol = self.bridge.orchestrator._llm
        fault_llm = FaultInjectingLLM(inner_llm, lambda: self.fault_mode)
        embed_wrap = FaultEmbedProvider(
            getattr(self.bridge, "embedding_provider", None), lambda: self.fault_mode
        )
        sb_orch = TurnOrchestrator(
            assets=sb_assets,
            store=sb_store,
            llm_client=fault_llm,
            memory_store=sb_store,
            embedding_provider=embed_wrap,
            web_search=None,
            external_research=None,
        )
        self._sandbox_store = sb_store
        self._sandbox_orch = sb_orch
        return sb_store, sb_orch

    def set_fault_mode(self, mode: str) -> dict[str, Any]:
        if mode not in _FAULT_MODES:
            raise ValueError(f"未知故障模式: {mode}（可选 {list(_FAULT_MODES)}）")
        before = self.fault_mode
        self.fault_mode = mode
        self.audit("sandbox.fault_mode", before=before, after=mode, note="仅影响隔离沙盒")
        return {"fault_mode": mode, "scope": "sandbox_only"}

    def _sync_sim_bridge_config(self, sim_bridge: Any) -> None:
        live_cfg = self.bridge.config
        for key in (
            "send_bubbles_separately",
            "reply_enabled",
            "random_reply_enabled",
            "random_reply_probability",
            "avoid_group_at_reply",
        ):
            setattr(sim_bridge.config, key, getattr(live_cfg, key))
        sim_bridge.config.owner_openids = list(self.bridge.list_owner_openids())
        sim_bridge.set_bot_identity(
            bot_id=str(getattr(self.bridge, "_self_bot_id", "") or ""),
            bot_name=str(getattr(self.bridge, "_self_bot_name", "") or ""),
        )

    async def _ensure_sim_bridge(self) -> Any:
        if self._sim_bridge is not None:
            self._sync_sim_bridge_config(self._sim_bridge)
            return self._sim_bridge
        from backend.adapters.qq_bot.bridge import NoopReplySender, QQBotBridge
        from backend.adapters.qq_bot.session_router import QQAliasStore, QQBindingStore

        sim_store = SQLiteSessionStore(":memory:")
        await sim_store.initialize()
        live_orch = self.bridge.orchestrator
        sim_orch = TurnOrchestrator(
            assets=self.bridge.assets,
            store=sim_store,
            llm_client=live_orch._llm,
            memory_store=sim_store,
            embedding_provider=getattr(live_orch, "_embed", None),
            canon_store=getattr(live_orch, "_canon_store", None),
            style_store=getattr(live_orch, "_style_store", None),
            voice_store=getattr(live_orch, "_voice_store", None),
            web_search=getattr(live_orch, "_web_search", None),
            external_research=getattr(live_orch, "_external_research", None),
        )
        sim_cfg = self.bridge.config.model_copy(
            update={
                "bindings_file": "",
                "aliases_file": "",
                "runtime_settings_file": "",
                "safety_words_file": "",
            }
        )
        sim_bridge = QQBotBridge(
            config=sim_cfg,
            assets=self.bridge.assets,
            store=sim_store,
            orchestrator=sim_orch,
            sender=NoopReplySender(sim_cfg),
            memory_store=sim_store,
            embedding_provider=getattr(self.bridge, "embedding_provider", None),
            tokenizer=getattr(self.bridge, "tokenizer", None),
            bindings=QQBindingStore(
                default_character_id=sim_cfg.default_character_id, bindings_file=None
            ),
            aliases=QQAliasStore(None),
            safety_filter=self.bridge.safety_filter,
            telemetry=cast(QQTelemetryHub, _SimTelemetryProxy(self.bridge.telemetry)),
        )
        self._sync_sim_bridge_config(sim_bridge)
        self._sim_store = sim_store
        self._sim_orch = sim_orch
        self._sim_bridge = sim_bridge
        return sim_bridge

    async def simulate_incoming(self, msg: Any) -> None:
        sim_bridge = await self._ensure_sim_bridge()
        await sim_bridge.handle_incoming(msg)

    async def _find_trace_in_stores(
        self, trace_id: str, session_id: str, turn_index: int | None
    ) -> tuple[Any, TurnTrace | None]:
        stores = [
            s
            for s in (self.bridge.store, self._sim_store, self._sandbox_store)
            if s is not None
        ]
        for store_any in stores:
            trace: TurnTrace | None = None
            if trace_id:
                trace = await store_any.get_trace_by_id(trace_id)
            if trace is None and session_id:
                if turn_index is not None:
                    trace = await store_any.get_trace_by_turn(session_id, turn_index)
                else:
                    traces = await store_any.get_traces(session_id, limit=1)
                    trace = traces[0] if traces else None
            if trace is not None:
                return store_any, trace
        return self.bridge.store, None

    async def _close_sim_bridge(self) -> None:
        if self._sim_bridge is not None:
            try:
                await self._sim_bridge.shutdown(timeout_seconds=5.0)
            except Exception:
                pass
            try:
                self._sim_bridge.delivery.close()
            except Exception:
                pass
        if self._sim_orch is not None:
            try:
                await self._sim_orch.shutdown()
            except Exception:
                pass
        if self._sim_store is not None:
            try:
                await self._sim_store.close()
            except Exception:
                pass
        self._sim_bridge = None
        self._sim_orch = None
        self._sim_store = None

    async def reset_sandbox(self) -> dict[str, Any]:
        await self._ensure_sandbox(force_new=True)
        await self._close_sim_bridge()
        self.audit("sandbox.reset", target="sandbox")
        return {"reset": True}

    async def _ensure_sandbox_session(
        self,
        sandbox_orch_session_id: str,
        *,
        source_session_id: str | None,
        character_id: str | None,
        sync_from_real: bool,
    ) -> CharacterState:
        sb_store, _sb_orch = await self._ensure_sandbox()
        if not sync_from_real:
            try:
                st_cached: CharacterState = await sb_store.get_state(sandbox_orch_session_id)
                return st_cached
            except Exception:
                pass
        if source_session_id:
            try:
                real_state: CharacterState = await self.bridge.store.get_state(source_session_id)
                sb_state = real_state.model_copy(
                    update={"session_id": sandbox_orch_session_id}
                )
                try:
                    await sb_store.create_session(sb_state)
                except Exception:
                    await sb_store.update_state_columns(
                        sandbox_orch_session_id,
                        {
                            "affection": real_state.affection,
                            "relationship_stage": real_state.relationship_stage,
                            "mood": real_state.mood,
                            "custom_flags": dict(real_state.custom_flags),
                        },
                    )
                return sb_state
            except SessionNotFoundError:
                pass
        cid = character_id or self._default_character_id()
        st: CharacterState = self.bridge.assets.get_initial_state(cid, sandbox_orch_session_id)
        try:
            await sb_store.create_session(st)
        except Exception:
            pass
        return st

    async def sandbox_chat(
        self,
        *,
        session_id: str,
        text: str,
        character_id: str | None = None,
        speaker_openid: str | None = None,
        speaker_name: str = "",
        is_owner: bool | None = None,
        temperature: float | None = None,
        sync_from_real: bool = False,
        overrides: dict[str, Any] | None = None,
        dry_run: bool = False,
        group_mode: bool | None = None,
    ) -> dict[str, Any]:
        if not text.strip():
            raise ValueError("沙盒消息内容不能为空")
        sb_store, sb_orch = await self._ensure_sandbox()
        sb_sid = session_id if session_id.startswith("sb_") else f"sb_{session_id}"
        await self._ensure_sandbox_session(
            sb_sid,
            source_session_id=session_id,
            character_id=character_id,
            sync_from_real=sync_from_real,
        )
        st = await sb_store.get_state(sb_sid)
        ch, gid, parsed_aid = self._parse_identity(session_id)
        actor = (speaker_openid or "").strip() or (
            parsed_aid if ch == "group" or parsed_aid else f"sandbox_{st.character_id}"
        )
        policy = self.bridge.build_speaker_policy(actor) if actor else None
        if is_owner is True and (policy is None or not policy.is_owner):
            title = str(self.bridge.config.owner_role_title or "制作人")
            policy = SpeakerPolicy(is_owner=True, role_label=title, role_title=title)
        elif is_owner is False and policy is not None and policy.is_owner:
            policy = SpeakerPolicy(
                is_owner=False,
                role_label="群友",
                role_title=str(self.bridge.config.owner_role_title or "制作人"),
                max_affection=20.0,
                max_stage="close",
            )
        is_group = (ch == "group") if group_mode is None else group_mode
        gctx = GroupContext(
            mode="group" if is_group else "dm",
            group_name="沙盒群聊",
            group_scope=(gid or session_id or "") if is_group else "",
            speaker_id=actor,
            speaker_name=speaker_name or ("制作人" if (policy and policy.is_owner) else "沙盒群友"),
            mentioned_bot=True,
            force_reply=True,
        )
        ov_dict = dict(overrides or {})
        if temperature is not None:
            ov_dict["temperature_override"] = float(temperature)
        if dry_run:
            ov_dict["dry_run_only"] = True
        ov = TurnDebugOverrides.model_validate(ov_dict) if ov_dict else None

        trace_data: dict[str, Any] | None = None
        err_text = ""
        err_code = ""
        aborted = False
        tokens: list[str] = []
        try:
            async for evt in sb_orch.run_turn_stream(
                session_id=sb_sid,
                user_input=text.strip(),
                speaker_policy=policy,
                group_context=gctx,
                overrides=ov,
            ):
                if evt.event == "token":
                    if isinstance(evt.data, dict):
                        tokens.append(str(evt.data.get("delta") or evt.data.get("text") or ""))
                    elif isinstance(evt.data, str):
                        tokens.append(evt.data)
                elif evt.event == "trace_complete":
                    trace_data = dict(evt.data)
                elif evt.event == "error":
                    err_code = str(evt.data.get("code") or "error")
                    err_text = str(evt.data.get("message") or evt.data)
        except Exception as exc:
            err_text = f"{type(exc).__name__}: {exc}"
        trace: TurnTrace | None = TurnTrace.model_validate(trace_data) if trace_data else None
        if trace is not None:
            aborted = trace.aborted
        reply = trace.final_output if trace is not None else "".join(tokens)
        return {
            "sandbox_session_id": sb_sid,
            "session_id": session_id,
            "reply": reply,
            "error": err_text or None,
            "error_code": err_code or None,
            "aborted": aborted,
            "is_owner": bool(policy.is_owner) if policy else None,
            "speaker_role_label": policy.role_label if policy else "",
            "actor_openid": actor,
            "character_id": st.character_id,
            "fault_mode": self.fault_mode,
            "temperature": temperature,
            "trace_id": trace.trace_id if trace else "",
            "turn_index": trace.turn_index if trace else None,
            "injected_context_counts": trace.injected_context_counts if trace else {},
            "state_gate": trace.state_gate if trace else None,
            "post_gate": trace.post_gate.model_dump(mode="json") if trace else None,
            "trimmed_items": trace.trimmed_items if trace else [],
        }

    async def sandbox_rollback_last(self, sandbox_session_id: str) -> dict[str, Any]:
        _sb_store, sb_orch = await self._ensure_sandbox()
        st = await _sb_store.get_state(sandbox_session_id)
        if st.turn_count <= 0:
            raise ValueError("沙盒会话还没有可回退轮次")
        ns = await sb_orch.rollback_session(sandbox_session_id, st.turn_count - 1)
        return {"turn_count": ns.turn_count}

    async def run_group_script(
        self,
        *,
        script_id: str,
        steps: list[dict[str, Any]],
        character_id: str | None = None,
        temperature: float | None = None,
        reset_first: bool = True,
        group_openid: str = "sandbox_group",
    ) -> dict[str, Any]:
        if not steps:
            raise ValueError("剧本步骤不能为空")
        sb_base = f"sb_script_{script_id}"
        if reset_first:
            sb_store, _orch = await self._ensure_sandbox()
            try:
                await _orch.rollback_session(sb_base, 0)
            except Exception:
                pass
        out_steps: list[dict[str, Any]] = []
        for i, step in enumerate(steps[:30]):
            actor = str(step.get("actor_openid") or f"member_{i + 1}")
            name = str(step.get("sender_name") or step.get("name") or f"群友{i + 1}")
            content = str(step.get("content") or "")
            step_owner = step.get("is_owner")
            res = await self.sandbox_chat(
                session_id=sb_base,
                text=content,
                character_id=character_id,
                speaker_openid=actor,
                speaker_name=name,
                is_owner=bool(step_owner) if step_owner is not None else None,
                temperature=temperature,
                sync_from_real=False,
                group_mode=True,
            )
            res["step_index"] = i + 1
            res["sender_name"] = name
            out_steps.append(res)
            # Let sandbox post-turn memory jobs finish so next speaker sees realistic state.
            if self._sandbox_orch is not None:
                try:
                    await self._sandbox_orch.async_queue.drain_session(sb_base, timeout=25.0)
                except Exception:
                    pass
        return {
            "sandbox_session_id": sb_base,
            "group_openid": group_openid,
            "step_count": len(out_steps),
            "steps": out_steps,
            "note": "剧本仅写入隔离沙盒（内存 SQLite + Noop 发送），不触达真实 QQ 与正式 DB。",
        }

    async def state_gate_trial(
        self, session_id: str, proposed_delta: float
    ) -> dict[str, Any]:
        state = await self.bridge.store.get_state(session_id)
        cfg = self.bridge.assets.get_config()
        gate = StateTransitionGate(cfg)
        outcome = gate.settle_affection(
            state=state, proposed_delta=float(proposed_delta), now=utc_now()
        )
        policy = self._default_policy_for_session(session_id)
        return {
            "session_id": session_id,
            "current_affection": state.affection,
            "current_stage": state.relationship_stage,
            "speaker_max_affection": policy.max_affection if policy else None,
            "outcome": outcome.model_dump(mode="json"),
            "note": "纯函数试算，不写库、不改小时配额；真实 SpeakerPolicy 封顶仍由 PostTurnAnalyzer 执行。",
        }

    async def close_sandbox(self) -> None:
        await self._close_sim_bridge()
        if self._sandbox_store is not None:
            try:
                await self._sandbox_store.close()
            except Exception:
                pass
        self._sandbox_store = None
        self._sandbox_orch = None

