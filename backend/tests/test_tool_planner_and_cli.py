"""Unit tests for tool_planner (bounded native FC) and backend.cli --mock --once."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from backend import cli
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer3_agent_loop.tool_planner import LoreArgs, MemoryArgs, plan_tools
from backend.tests.conftest import REPO_ROOT
from pydantic import ValidationError


def test_tool_args_reject_extra_fields_and_invalid_ranges() -> None:
    assert MemoryArgs(query="  排练  ", top_k=3).query == "排练"
    assert LoreArgs(entity="十王邦夫").entity == "十王邦夫"
    with pytest.raises(ValidationError):
        MemoryArgs(query="hi", extra_field=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        MemoryArgs(query="hi", top_k=9)
    with pytest.raises(ValidationError):
        LoreArgs(entity="")


@pytest.mark.asyncio
async def test_plan_tools_disabled_and_enforces_hard_cap_and_allowlist() -> None:
    assets = FileSystemAssetProvider(REPO_ROOT)
    pipe = assets.get_config().pipeline.model_copy(deep=True)
    template = assets.get_prompt_template("tool_planner")

    # Disabled by default -> returns immediately without touching planner client.
    pipe.agent_loop.deep_tool_enabled = False
    client = SimpleNamespace(plan_tool=AsyncMock())
    trace, obs = await plan_tools(
        pipeline=pipe,
        client=client,
        template=template,
        character_name="测试角色",
        context=[{"role": "user", "content": "hi"}],
        search_memory=AsyncMock(return_value=["mem1"]),
        lookup_lore=lambda _e: ["lore1"],
    )
    assert trace.steps_taken == 0 and obs == []
    client.plan_tool.assert_not_called()

    # Enabled with forbidden tool -> rejected before execution.
    pipe.agent_loop.deep_tool_enabled = True
    pipe.agent_loop.use_native_function_calling = True
    client.plan_tool = AsyncMock(
        return_value=SimpleNamespace(name="propose_state_delta", arguments="{}")
    )
    trace2, obs2 = await plan_tools(
        pipeline=pipe,
        client=client,
        template=template,
        character_name="测试角色",
        context=[{"role": "user", "content": "hi"}],
        search_memory=AsyncMock(return_value=[]),
        lookup_lore=lambda _e: [],
    )
    assert trace2.stop_reason == "rejected"
    assert trace2.rejection_reason == "not_allowed"
    assert obs2 == []

    # Allowed tool executes once and stops on None.
    client.plan_tool = AsyncMock(
        side_effect=[
            SimpleNamespace(name="lookup_lore", arguments='{"entity": "初星学园"}'),
            None,
        ]
    )
    trace3, obs3 = await plan_tools(
        pipeline=pipe,
        client=client,
        template=template,
        character_name="测试角色",
        context=[{"role": "user", "content": "hi"}],
        search_memory=AsyncMock(return_value=[]),
        lookup_lore=lambda e: [f"info:{e}"],
    )
    assert trace3.steps_taken == 1
    assert trace3.stop_reason in {"done", "step_limit"}
    assert len(obs3) == 1 and "初星学园" in obs3[0]


@pytest.mark.asyncio
async def test_cli_mock_once_runs_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    args = argparse.Namespace(
        character="",
        session="cli_smoke_test",
        mock=True,
        evict_watermark=0,
        once="早安呀",
    )
    rc = await cli._main_async(args)
    out = capsys.readouterr().out
    assert rc == 0
    assert "path=" in out
    assert Path(REPO_ROOT / "backend" / "cli.py").is_file()
