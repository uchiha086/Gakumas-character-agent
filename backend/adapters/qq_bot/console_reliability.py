"""Local fact-check policy. Its one-field setting is independent of model credentials."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from backend.adapters.runtime_bootstrap import (
    ReliabilitySetting,
    restore_reliability,
)
from backend.adapters.runtime_bootstrap import (
    apply_reliability as _apply,
)
from backend.adapters.runtime_bootstrap import (
    atomic_write_json as _atomic_write_json,
)

if TYPE_CHECKING:
    from backend.adapters.qq_bot.llm_provider_service import LLMProviderService

_FILE = "qq_web_reliability.json"
__all__ = ["ReliabilitySetting", "_FILE", "_apply", "require_idle", "restore_reliability", "switch_reliability"]


def require_idle(service: LLMProviderService) -> None:
    """Shared by the model, search and fact-check controls, without triggering any probes."""
    bridge = service.bridge
    ops = getattr(bridge, "_ops", None)
    bridges = (bridge, getattr(ops, "_sim_bridge", None))
    engines = (bridge.orchestrator, getattr(ops, "_sim_orch", None), getattr(ops, "_sandbox_orch", None))
    if (any(getattr(o, "busy", False) for o in engines)
            or any(getattr(b, "_in_flight", None) for b in bridges)
            or any(getattr(getattr(b, "sessions", None), name, None)
                   for b in bridges for name in ("_slots", "_owners"))
            or service._probes):
        raise ValueError("正在处理消息或测试供应商，请在处理完成后切换。")


def switch_reliability(service: LLMProviderService, setting: ReliabilitySetting) -> dict[str, Any]:
    """Commit on the single QQ event loop. Do not rebuild clients or touch model routes."""
    if service._path is None:
        raise ValueError("当前服务未开启配置持久化。")
    bridge = service.bridge
    web = bridge.assets.get_config().pipeline.web_search
    if web._reliability_override == setting.mode:
        return service.get_public_state()
    require_idle(service)
    old = web.reliability_mode
    ops = getattr(bridge, "_ops", None)
    sandbox = getattr(ops, "_sandbox_orch", None)
    isolated = sandbox._assets.get_config().pipeline.web_search if sandbox is not None else None
    try:
        _atomic_write_json(service._path.with_name(_FILE), setting.model_dump())
    except OSError as exc:
        raise ValueError("无法保存事实检查设置，已保留原配置。") from exc
    # The simulator shares live assets. The sandbox has its own assets and no web client.
    _apply(web, setting.mode)
    if isolated is not None:
        _apply(isolated, setting.mode)
    if ops is not None:
        ops.audit("web.reliability", before={"mode": old}, after={"mode": setting.mode})
    return service.get_public_state()
