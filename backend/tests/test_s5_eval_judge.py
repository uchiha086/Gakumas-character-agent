"""S5 tests: cross-family judge config resolution and JSON extraction."""

from __future__ import annotations

import pytest
from evals.judge import _extract_json_object, resolve_judge_config


def test_resolve_judge_config_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EVAL_JUDGE_MODEL", raising=False)
    monkeypatch.delenv("EVAL_JUDGE_BASE_URL", raising=False)
    monkeypatch.delenv("EVAL_JUDGE_API_KEY", raising=False)

    k, b, m = resolve_judge_config(
        default_api_key="ds-key",
        default_base_url="https://api.deepseek.com",
        default_model="deepseek-reasoner",
    )
    assert (k, b, m) == ("ds-key", "https://api.deepseek.com", "deepseek-reasoner")

    monkeypatch.setenv("CUSTOM_JUDGE_KEY", "ext-key")
    k2, b2, m2 = resolve_judge_config(
        default_api_key="ds-key",
        default_base_url="https://api.deepseek.com",
        default_model="deepseek-reasoner",
        judge_model="gemini-2.5-pro",
        judge_base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        judge_api_key_env="CUSTOM_JUDGE_KEY",
    )
    assert k2 == "ext-key"
    assert m2 == "gemini-2.5-pro"
    assert "generativelanguage" in b2


def test_resolve_judge_config_requires_explicit_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EVAL_JUDGE_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="未指定评测裁判模型"):
        resolve_judge_config(
            default_api_key="ds-key",
            default_base_url="https://api.deepseek.com",
            default_model="",
        )


def test_extract_json_object_fenced_and_raw() -> None:
    raw = '说明\n```json\n{"pass": true, "score": 0.92}\n```\n完成'
    parsed = _extract_json_object(raw)
    assert parsed["pass"] is True
    assert parsed["score"] == 0.92
