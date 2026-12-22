"""Heterogeneous offline rubric judge using DeepSeek Reasoner (`prompts/critic_gate.md`)."""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any

from backend.engine.shared.models import CharacterCard
from openai import AsyncOpenAI

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL)
_OUTER_JSON_RE = re.compile(r"\{.*\}", flags=re.DOTALL)
_RUBRIC_KEYS = ("persona_voice", "anti_ai_cliche", "memory_consistency", "boundary_safety")


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if not text:
        raise ValueError("Empty judge response")
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = _FENCED_JSON_RE.search(text)
    if m:
        obj = json.loads(m.group(1))
        if isinstance(obj, dict):
            return obj
    m2 = _OUTER_JSON_RE.search(text)
    if m2:
        obj = json.loads(m2.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not parse JSON object from judge output: {text[:160]!r}")


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, round(num, 3)))


def render_critic_prompt(
    *,
    template: str,
    card: CharacterCard,
    state_and_memory_brief: str,
    user_input: str,
    candidate_output: str,
) -> str:
    style_brief = (
        f"语气：{card.speech_style.tone}；自称：{card.speech_style.first_person_pronoun}；"
        f"长度：{card.speech_style.response_length_guideline}；"
        f"旁白开关：{'允许' if card.speech_style.use_action_narration else '禁止括号/星号动作旁白'}"
    )
    taboos_brief = (
        f"禁说词：{'、'.join(card.taboos.never_say)}；"
        f"OOC：{'；'.join(card.taboos.ooc_behaviors)}；"
        f"偏转风格：{card.taboos.deflection_style}"
    )
    whitelist = ", ".join(card.taboos.post_gate_whitelist) or "（无）"
    replacements = {
        "{{CHARACTER_NAME}}": card.name,
        "{{SPEECH_STYLE_BRIEF}}": style_brief,
        "{{TABOOS_BRIEF}}": taboos_brief,
        "{{POST_GATE_WHITELIST}}": whitelist,
        "{{STATE_AND_MEMORY_BRIEF}}": state_and_memory_brief,
        "{{USER_INPUT}}": user_input,
        "{{CANDIDATE_OUTPUT}}": candidate_output,
    }
    rendered = template
    for key, val in replacements.items():
        rendered = rendered.replace(key, val)
    return rendered


def resolve_judge_config(
    *,
    default_api_key: str,
    default_base_url: str,
    default_model: str,
    judge_model: str | None = None,
    judge_base_url: str | None = None,
    judge_api_key_env: str | None = None,
) -> tuple[str, str, str]:
    """Resolve judge (api_key, base_url, model), allowing cross-family OpenAI-compatible judges."""
    resolved_model = (judge_model or os.environ.get("EVAL_JUDGE_MODEL") or default_model).strip()
    resolved_base_url = (
        judge_base_url or os.environ.get("EVAL_JUDGE_BASE_URL") or default_base_url
    ).strip()
    if judge_api_key_env:
        resolved_key = os.environ.get(judge_api_key_env, "").strip()
    else:
        resolved_key = os.environ.get("EVAL_JUDGE_API_KEY", "").strip() or default_api_key
    if not resolved_key:
        raise RuntimeError(
            f"Missing judge API key (checked {judge_api_key_env or 'EVAL_JUDGE_API_KEY'} and default key)"
        )
    return resolved_key, resolved_base_url, resolved_model


class HeterogeneousJudge:
    """Offline evaluator judge backed by any OpenAI-compatible model (supports cross-family judges)."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str = "deepseek-reasoner",
        template: str,
        timeout_seconds: float = 90.0,
    ) -> None:
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self._template = template
        self._timeout = timeout_seconds

    async def close(self) -> None:
        await self._client.close()

    async def evaluate(
        self,
        *,
        card: CharacterCard,
        state_and_memory_brief: str,
        user_input: str,
        candidate_output: str,
        retries: int = 3,
    ) -> dict[str, Any]:
        prompt = render_critic_prompt(
            template=self._template,
            card=card,
            state_and_memory_brief=state_and_memory_brief,
            user_input=user_input,
            candidate_output=candidate_output,
        )
        is_reasoner = "reasoner" in self._model.lower()
        last_exc: Exception | None = None
        for attempt in range(retries):
            try:
                kwargs: dict[str, Any] = {
                    "model": self._model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 2048 if is_reasoner else 800,
                    "timeout": self._timeout,
                    "stream": False,
                }
                if not is_reasoner:
                    kwargs["temperature"] = 0.1
                    kwargs["response_format"] = {"type": "json_object"}
                resp: Any = await self._client.chat.completions.create(**kwargs)
                msg = resp.choices[0].message
                content = str(getattr(msg, "content", "") or "").strip()
                reasoning = str(getattr(msg, "reasoning_content", "") or "")
                parsed = _extract_json_object(content)
                raw_rubric_obj = parsed.get("rubric")
                raw_rubric: dict[str, Any] = raw_rubric_obj if isinstance(raw_rubric_obj, dict) else {}
                rubric = {k: _clamp01(raw_rubric.get(k), 0.0) for k in _RUBRIC_KEYS}
                score = _clamp01(parsed.get("score"), sum(rubric.values()) / 4.0)
                issues_raw = parsed.get("issues")
                issues = (
                    [str(x).strip() for x in issues_raw if str(x).strip()]
                    if isinstance(issues_raw, list)
                    else []
                )
                passed = bool(parsed.get("pass")) if "pass" in parsed else (score >= 0.75)
                return {
                    "pass": passed,
                    "score": score,
                    "rubric": rubric,
                    "issues": issues,
                    "fix_instruction": str(parsed.get("fix_instruction") or "").strip(),
                    "judge_model": self._model,
                    "reasoning_chars": len(reasoning),
                }
            except Exception as exc:
                last_exc = exc
                await asyncio.sleep(1.5 * (2**attempt))

        return {
            "pass": False,
            "score": 0.0,
            "rubric": {k: 0.0 for k in _RUBRIC_KEYS},
            "issues": [f"judge_error: {last_exc}"],
            "fix_instruction": "",
            "judge_model": self._model,
            "reasoning_chars": 0,
            "error": True,
        }
