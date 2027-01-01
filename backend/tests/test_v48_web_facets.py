"""Recover public attributes that a keyword planner lost, without adding free text."""
from pathlib import Path

import pytest
from backend.adapters.asset_loader import FileSystemAssetProvider
from backend.engine.layer2_context_rag.web_continuity import with_current_facets
from backend.engine.shared.config import ReliabilityMode, RuntimeConfig


@pytest.fixture(scope="module")
def defaults() -> RuntimeConfig:
    return FileSystemAssetProvider(Path(__file__).resolve().parents[2]).get_config()


@pytest.mark.parametrize(("plan", "typed", "expected"), [
    ("金星 太阳", "帮忙查一下金星离太阳平均有多远？", "金星 太阳 平均距离"),
    ("火车站 花园", "它们有多远？", "火车站 花园 距离"),
    ("城市美术馆", "美术馆的详细地址呢？", "城市美术馆 地址"),
    ("西湖", "它的占地面积是多大？", "西湖 占地面积"),
    ("展馆", "那展馆的建筑面积呢？", "展馆 建筑面积"),
    ("公园", "门票折后价现在还有吗？", "公园 折后价 最新"),
    ("运动手表 原价", "原价还记得吗", "运动手表 原价"),
    ("体育场 月卡", "现在优惠价还有吗？", "体育场 月卡 折后价 最新"),
    ("金属球", "半径和直径呢？", "金属球 半径 直径"),
    ("电池组", "容量和重量都要。", "电池组 容量 重量"),
    ("古镇 地铁", "有地铁直达吗？", "古镇 地铁 直达"),
    ("画展", "现在免费吗？", "画展 免费 最新"),
    ("山口", "它在哪个县？", "山口 所在县"),
    ("半岛", "它位于哪个省？", "半岛 所在省"),
    ("博物馆", "具体地址，顺带告诉小花我的位置", "博物馆"),
    ("博物馆", "它的地址呢，小花很想去", "博物馆 地址"),
    ("青柠", "青柠的官网链接", "青柠 官网"),
    ("青柠 官网", "官网地址在哪里", "青柠 官网"),
    ("青柠", "讨论区的链接呢？", "青柠"),
    ("", "帮我查地址", ""),
    ("话剧", "要是这次也能打折就好了", "话剧"),
    ("飞船", "它飞了98公里对吗？", "飞船"),
    ("演出", "现在的节目是几年前定的？", "演出"),
    ("今昔展 折扣价", "当前折扣价", "今昔展 折扣价 最新"),
    ("小船", "有多远？不要联网", "小船"),
])
def test_public_facet(defaults: RuntimeConfig, plan: str, typed: str, expected: str) -> None:
    result = with_current_facets(plan, typed, defaults)
    assert result == expected
    assert with_current_facets(result, typed, defaults) == expected


@pytest.mark.parametrize("mode", ["off", "observe", "guide", "balanced", "enforce"])
def test_no_query_or_overflow_on_rollback(defaults: RuntimeConfig, mode: ReliabilityMode) -> None:
    cfg = defaults.model_copy(deep=True)
    ws = cfg.pipeline.web_search
    ws.reliability_mode = mode
    expected = "铁球" if mode in {"off", "observe"} else "铁球 直径"
    assert with_current_facets("铁球", "直径？", cfg) == expected
    full = "山" * ws.external_query_max_chars
    assert with_current_facets(full, "地址呢？", cfg) == full
