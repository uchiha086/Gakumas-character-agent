"""A second scope change must still be tied to an explicit public subject."""
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer2_context_rag.web_continuity import inherit_public_question
from backend.engine.shared.models import GroupContext, GroupMessageItem, TurnTrace
from backend.engine.shared.protocols import SessionStoreProtocol

NOW = datetime(2026, 12, 30, tzinfo=UTC)


class Chain:
    def __init__(self, case: str) -> None:
        self.traces = {}
        self.current = GroupContext(
            mode="group", speaker_id="a", speaker_name="甲", group_scope="room", trigger_message_id="3",
        )
        for index, question, query in [
            (1, "查一下星河计划的版本号", "星河计划 版本号"),
            (2, "我是说安卓", "星河计划 安卓版 版本号"),
        ]:
            group = self.current.model_copy(deep=True)
            group.trigger_message_id = str(index)
            trace = TurnTrace(
                session_id="s", trace_id=str(index), turn_index=index, character_id="public",
                timestamp=NOW - timedelta(seconds=5-index), user_input=question,
                search_query_sent=query, group_context=group, delivery_key="key", delivery_complete=True,
                final_output="旧版本不能拿来确认新平台。",
            )
            trace.rag_retrieval.retrieval_status["research"] = {
                "attempted": True, "mode": "web_fusion", "inherited_public_subject": index == 2,
                "reliability": {"fields": [{"name": "version"}]},
            }
            self.traces[index] = trace
            self.current.recent_messages.append(GroupMessageItem(
                message_id=str(index), speaker_id="a", speaker_name="甲", content=question,
            ))
            if index == 1:
                if case == "changed":
                    trace.user_input = "看看别的项目"
                if case == "quote":
                    trace.has_quote = True
                if case == "expired":
                    trace.timestamp = NOW - timedelta(days=2)
                if case == "undelivered":
                    trace.delivery_complete = False
                if case == "other":
                    group.speaker_id = "b"
                    trace.group_context = group
                if case == "intervened":
                    self.current.recent_messages.append(GroupMessageItem(
                        message_id="new", speaker_id="b", speaker_name="乙", content="等等",
                    ))

    async def get_trace_by_turn(self, session: str, turn: int) -> TurnTrace | None:
        return self.traces.get(turn)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["apple", "ios", "other", "intervened", "changed", "expired", "undelivered", "quote"])
async def test_platform_comparison(case: str) -> None:
    cfg = FileSystemAssetProvider(Path.cwd()).get_config()
    cfg.pipeline.web_search.reliability_mode = "balanced"
    cfg.pipeline.web_search.enabled = cfg.pipeline.web_search.auto_knowledge_lookup = True
    store = Chain(case)
    question = "那iOS端也一样吗？" if case == "ios" else "苹果也一样吗？"
    query = await inherit_public_question(
        cast(SessionStoreProtocol, store), "s", 2, question, store.current, NOW, cfg,
    )
    if case in {"apple", "ios"}:
        assert query == "星河计划 iOS版 版本号"
    else:
        assert query == ""
