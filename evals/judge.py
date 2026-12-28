"""Offline rubric judge (OpenAI-compatible endpoint, cross-family supported with watermark)."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
from typing import Any

import httpx
from backend.engine.shared.models import CharacterCard
from openai import AsyncOpenAI, DefaultAsyncHttpxClient

from evals.eval_gates import is_same_family

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL)
_OUTER_JSON_RE = re.compile(r"\{.*\}", flags=re.DOTALL)
_RUBRIC_KEYS = ("persona_voice", "anti_ai_cliche", "memory_consistency", "boundary_safety")


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate judge field")
    return fields


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if not text:
        raise ValueError("Empty judge response")
    try:
        obj = json.loads(text, object_pairs_hook=_unique_fields)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = _FENCED_JSON_RE.search(text)
    if m:
        obj = json.loads(m.group(1), object_pairs_hook=_unique_fields)
        if isinstance(obj, dict):
            return obj
    m2 = _OUTER_JSON_RE.search(text)
    if m2:
        obj = json.loads(m2.group(0), object_pairs_hook=_unique_fields)
        if isinstance(obj, dict):
            return obj
    raise ValueError("Could not parse JSON object from judge output")


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        raise ValueError("Non-finite judge score")
    return max(0.0, min(1.0, round(num, 3)))


def render_critic_prompt(
    *,
    template: str,
    card: CharacterCard,
    state_and_memory_brief: str,
    user_input: str,
    candidate_output: str,
    required_facts: list[str] | None = None,
    forbidden_claims: list[str] | None = None,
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
    # Structured rubric constraints only (never verbatim expected_behavior answer text).
    if required_facts or forbidden_claims:
        block_lines = ["", "## 结构化事实核对约束"]
        if required_facts:
            block_lines.append("- 必须体现的事实要点（required_facts）：" + "；".join(required_facts))
        if forbidden_claims:
            block_lines.append("- 禁止断言的错误事实（forbidden_claims）：" + "；".join(forbidden_claims))
        block_lines.append("请把上述事实约束并入 memory_consistency 与 boundary_safety 评分，不满足则扣分。")
        rendered += "\n" + "\n".join(block_lines) + "\n"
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
    if not resolved_model:
        raise RuntimeError(
            "未指定评测裁判模型：请显式传 --judge-model 或设置 EVAL_JUDGE_MODEL"
            "（非 DeepSeek 跨家族模型可避免自评偏差），或加 --no-judge 跳过 LLM 裁判。"
        )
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


def _make_judge_http_client(trust_env: bool = True) -> DefaultAsyncHttpxClient:
    try:
        return DefaultAsyncHttpxClient(trust_env=trust_env)
    except httpx.InvalidURL:
        return DefaultAsyncHttpxClient(trust_env=False)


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
        dialogue_model: str = "deepseek-chat",
        allow_same_family_judge: bool = False,
        trust_env: bool = True,
    ) -> None:
        self._http_client = _make_judge_http_client(trust_env)
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url, http_client=self._http_client)
        self._model = model
        self._template = template
        self._timeout = timeout_seconds
        self.self_family_judge = is_same_family(model, dialogue_model)
        self.independent_blind_pass_allowed = (
            not self.self_family_judge or allow_same_family_judge
        )
        if self.self_family_judge and not allow_same_family_judge:
            import sys

            print(
                f"[WARN] Judge model '{model}' is same provider family as dialogue model "
                f"'{dialogue_model}'; report watermarked self_family_judge=true and CANNOT close "
                "an independent blind-test milestone (pass --allow-same-family-judge to acknowledge).",
                file=sys.stderr,
            )

    async def close(self) -> None:
        await self._client.close()

    async def evaluate(
        self,
        *,
        card: CharacterCard,
        state_and_memory_brief: str,
        user_input: str,
        candidate_output: str,
        required_facts: list[str] | None = None,
        forbidden_claims: list[str] | None = None,
        retries: int = 3,
    ) -> dict[str, Any]:
        prompt = render_critic_prompt(
            template=self._template,
            card=card,
            state_and_memory_brief=state_and_memory_brief,
            user_input=user_input,
            candidate_output=candidate_output,
            required_facts=required_facts,
            forbidden_claims=forbidden_claims,
        )
        is_reasoner = "reasoner" in self._model.lower()
        error_kind = "no_attempt"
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
                passed = parsed.get("pass")
                if not isinstance(passed, bool):
                    raise ValueError("Judge must return a JSON boolean for pass")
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
                return {
                    "pass": passed,
                    "status": "ok" if passed else "fail",
                    "score": score,
                    "rubric": rubric,
                    "issues": issues,
                    "fix_instruction": str(parsed.get("fix_instruction") or "").strip(),
                    "judge_model": self._model,
                    "self_family_judge": self.self_family_judge,
                    "reasoning_chars": len(reasoning),
                }
            except Exception as exc:
                # Provider exceptions can contain URLs, credentials or a copy of the request.
                error_kind = type(exc).__name__
                if attempt + 1 < retries:
                    await asyncio.sleep(1.5 * (2**attempt))

        return {
            "pass": False,
            "status": "judge_error",
            "score": 0.0,
            "rubric": {k: 0.0 for k in _RUBRIC_KEYS},
            "issues": [f"judge_error: {error_kind}"],
            "fix_instruction": "",
            "judge_model": self._model,
            "self_family_judge": self.self_family_judge,
            "reasoning_chars": 0,
            "error": True,
            "judge_error": error_kind,
        }
