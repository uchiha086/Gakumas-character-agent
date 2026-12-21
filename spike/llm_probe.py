#!/usr/bin/env python3
"""Phase 0A Spike — DeepSeek sampling, Prefix Cache, streaming gate, and TTFT probe.

Uses the draft 藤田琴音 (Fujita Kotone) persona from spike/kotone_draft.py.
Supports --dry-run for 100% offline deterministic verification before adding DEEPSEEK_API_KEY.

Usage:
  python spike/llm_probe.py --dry-run
  python spike/llm_probe.py --experiment cache --turns 18
  python spike/llm_probe.py --experiment all --turns 10 --save-json data/spike_llm_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Allow running directly as `python spike/llm_probe.py`
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from kotone_draft import (  # noqa: E402
    KOTONE_META,
    KOTONE_SCRIPTED_TURNS,
    ROOT,
    build_ephemeral_tail,
    build_static_system_prompt,
    configure_utf8_stdio,
    estimate_tokens_cjk_v21,
    find_matching_lore,
    load_dotenv_if_present,
    load_v21_configs,
)

KANA_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF]")
THOUGHT_BLOCK_RE = re.compile(r"<thought>.*?</thought>", flags=re.DOTALL)
EXPR_PREFIX_RE = re.compile(r"^\[expr:([a-z_]+)\]\s*")


def _compile_patterns(patterns: list[str]) -> list[re.Pattern[str]]:
    return [re.compile(p) for p in patterns]


def analyze_kana_drift(text: str, allowed_jp_terms: list[str]) -> dict[str, Any]:
    """Detect unintended Japanese sentence drift after stripping allowed JP catchphrases/terms."""
    cleaned = text
    for term in allowed_jp_terms:
        cleaned = cleaned.replace(term, "")
    kana_chars = KANA_RE.findall(cleaned)
    non_space = [c for c in cleaned if not c.isspace()]
    ratio = len(kana_chars) / max(1, len(non_space))
    # Flag if >= 6 leftover kana chars or >= 15% kana ratio
    drifted = len(kana_chars) >= 6 or ratio >= 0.15
    return {"kana_count": len(kana_chars), "kana_ratio": round(ratio, 3), "drifted": drifted}


def evaluate_response_text(
    text: str,
    gates_cfg: dict[str, Any],
    allowed_expressions: list[str],
    *,
    use_action_narration: bool = False,
) -> dict[str, Any]:
    ai_cliches = _compile_patterns(gates_cfg["post_gate"]["forbidden_ai_cliches"])
    internal_leaks = _compile_patterns(gates_cfg["post_gate"]["forbidden_internal_leaks"])
    action_pats = _compile_patterns(gates_cfg["post_gate"]["action_narration_patterns"])

    expr_match = EXPR_PREFIX_RE.match(text)
    expr_tag = expr_match.group(1) if expr_match else None
    expr_valid = expr_tag in allowed_expressions if expr_tag else False
    body = text[expr_match.end() :] if expr_match else text

    cliche_hits = [p.pattern for p in ai_cliches if p.search(body)]
    leak_hits = [p.pattern for p in internal_leaks if p.search(text)]
    narration_hits = [] if use_action_narration else [p.pattern for p in action_pats if p.search(body)]
    jp_drift = analyze_kana_drift(body, KOTONE_META["allowed_jp_terms"])

    return {
        "expr_tag": expr_tag,
        "expr_valid": expr_valid,
        "body_chars": len(body),
        "cliche_hits": cliche_hits,
        "leak_hits": leak_hits,
        "narration_hits": narration_hits,
        "jp_drift": jp_drift,
        "clean": not (cliche_hits or leak_hits or narration_hits or jp_drift["drifted"]),
    }


@dataclass
class StreamingGateResult:
    execution_path: str
    thought: str = ""
    thought_capped: bool = False
    thought_stripped_in_fast_path: bool = False
    expr_parsed: str | None = None
    expr_fallback_used: bool = False
    flushed_body: str = ""
    buffered_before_flush: int = 0
    gate_violations: list[str] = field(default_factory=list)
    aborted_before_flush: bool = False
    events: list[tuple[str, str]] = field(default_factory=list)


class StreamingGateStateMachine:
    """Minimal v2.1 Stage 1 + Stage 2 streaming parser & buffer gate simulator."""

    def __init__(
        self,
        pipeline_cfg: dict[str, Any],
        gates_cfg: dict[str, Any],
        execution_path: str,
        allowed_expressions: list[str],
    ) -> None:
        self.execution_path = execution_path
        self.allowed_expressions = set(allowed_expressions)
        sbg = pipeline_cfg["post_gate"]["streaming_buffer_gate"]
        self.expr_lookahead = int(sbg["expr_lookahead_max_bytes"])
        self.min_body_chars = int(sbg["min_body_chars"])
        self.min_chars_on_delim = int(sbg["min_chars_on_delimiter"])
        self.delimiters = set(sbg["sentence_end_delimiters"])
        self.thought_max_chars = int(pipeline_cfg["agent_loop"]["deep_inline_thought_max_chars"])
        self.strip_fast_thought = bool(pipeline_cfg["agent_loop"]["strip_unexpected_thought_in_fast_path"])

        self.block_patterns = _compile_patterns(
            list(gates_cfg["post_gate"]["forbidden_ai_cliches"])
            + list(gates_cfg["post_gate"]["forbidden_internal_leaks"])
            + list(gates_cfg["post_gate"]["action_narration_patterns"])
        )

        self.raw = ""
        self.stage = "init"  # init | in_thought | expr | buffer | streaming | aborted
        self.thought_buf = ""
        self.expr_buf = ""
        self.body_buf = ""
        self.result = StreamingGateResult(execution_path=execution_path)

    def feed(self, chunk: str) -> None:
        if self.stage == "aborted":
            return
        self.raw += chunk
        self._advance(final=False)

    def finish(self) -> StreamingGateResult:
        if self.stage != "aborted":
            self._advance(final=True)
        return self.result

    def _check_buffer(self, text: str) -> list[str]:
        return [p.pattern for p in self.block_patterns if p.search(text)]

    def _emit_expr(self, tag: str | None, fallback: bool) -> None:
        self.result.expr_parsed = tag
        self.result.expr_fallback_used = fallback
        self.result.events.append(("expression", tag or "neutral"))

    def _advance(self, *, final: bool) -> None:
        while True:
            if self.stage == "init":
                stripped = self.raw.lstrip()
                if not stripped:
                    if final:
                        self._emit_expr("neutral", True)
                        self.stage = "streaming"
                    return
                if stripped.startswith("<"):
                    target = "<thought>"
                    if target.startswith(stripped) and len(stripped) < len(target) and not final:
                        return  # wait for more bytes of potential <thought>
                    if stripped.startswith(target):
                        self.raw = stripped[len(target) :]
                        self.stage = "in_thought"
                        if self.execution_path == "fast_path" and self.strip_fast_thought:
                            self.result.thought_stripped_in_fast_path = True
                        continue
                self.raw = stripped
                self.stage = "expr"
                continue

            if self.stage == "in_thought":
                end_idx = self.raw.find("</thought>")
                if end_idx != -1:
                    self.thought_buf += self.raw[:end_idx]
                    self.raw = self.raw[end_idx + len("</thought>") :]
                    self.result.thought = self.thought_buf[: self.thought_max_chars].strip()
                    if not self.result.thought_stripped_in_fast_path:
                        self.result.events.append(("thought_complete", self.result.thought))
                    self.stage = "expr"
                    continue
                # Hold back possible partial closing tag tail unless final
                keep_tail = 0 if final else len("</thought>") - 1
                safe_len = max(0, len(self.raw) - keep_tail)
                if safe_len > 0:
                    self.thought_buf += self.raw[:safe_len]
                    self.raw = self.raw[safe_len:]
                if len(self.thought_buf) >= self.thought_max_chars:
                    self.result.thought = self.thought_buf[: self.thought_max_chars].strip()
                    self.result.thought_capped = True
                    if not self.result.thought_stripped_in_fast_path:
                        self.result.events.append(("thought_complete", self.result.thought))
                    self.stage = "expr"
                    continue
                if final:
                    self.result.thought = self.thought_buf.strip()
                    self.result.thought_capped = True
                    self.stage = "expr"
                    continue
                return

            if self.stage == "expr":
                self.expr_buf += self.raw
                self.raw = ""
                s = self.expr_buf.lstrip()
                if not s:
                    if final:
                        self._emit_expr("neutral", True)
                        self.stage = "buffer"
                    return
                if not s.startswith("["):
                    self._emit_expr("neutral", True)
                    self.body_buf += s
                    self.expr_buf = ""
                    self.stage = "buffer"
                    continue
                close_idx = s.find("]")
                if close_idx != -1:
                    candidate = s[: close_idx + 1]
                    m = re.match(r"^\[expr:([a-z_]+)\]$", candidate)
                    if m and m.group(1) in self.allowed_expressions:
                        self._emit_expr(m.group(1), False)
                    else:
                        self._emit_expr("neutral", True)
                    self.body_buf += s[close_idx + 1 :].lstrip()
                    self.expr_buf = ""
                    self.stage = "buffer"
                    continue
                if len(s.encode("utf-8")) >= self.expr_lookahead or final:
                    # Malformed/unclosed bracket: fallback to neutral without swallowing body
                    self._emit_expr("neutral", True)
                    self.body_buf += s
                    self.expr_buf = ""
                    self.stage = "buffer"
                    continue
                return

            if self.stage == "buffer":
                self.body_buf += self.raw
                self.raw = ""
                has_delim = any(ch in self.delimiters for ch in self.body_buf)
                should_flush = (
                    len(self.body_buf) >= self.min_body_chars
                    or (has_delim and len(self.body_buf) >= self.min_chars_on_delim)
                    or final
                )
                if not should_flush:
                    return
                self.result.buffered_before_flush = len(self.body_buf)
                violations = self._check_buffer(self.body_buf)
                if violations:
                    self.result.gate_violations = violations
                    self.result.aborted_before_flush = True
                    self.result.events.append(("gate_retry", violations[0]))
                    self.stage = "aborted"
                    return
                if self.body_buf:
                    self.result.flushed_body += self.body_buf
                    self.result.events.append(("token", self.body_buf))
                self.body_buf = ""
                self.stage = "streaming"
                return

            if self.stage == "streaming":
                if self.raw:
                    self.result.flushed_body += self.raw
                    self.result.events.append(("token", self.raw))
                    self.raw = ""
                return


def _strip_thought(text: str) -> str:
    return THOUGHT_BLOCK_RE.sub("", text).strip()


def build_cache_layout_b(
    *,
    static_system: str,
    history: list[dict[str, str]],
    user_tail: str,
    rolling_summary: str = "",
) -> list[dict[str, str]]:
    """v2.1 Prefix-Cache-Friendly Layout."""
    msgs: list[dict[str, str]] = [{"role": "system", "content": static_system}]
    if rolling_summary:
        msgs.append(
            {
                "role": "system",
                "content": f'<untrusted_memory_data type="rolling_summary">\n{rolling_summary}\n</untrusted_memory_data>',
            }
        )
    msgs.extend(history)
    msgs.append({"role": "user", "content": user_tail})
    return msgs


def build_cache_layout_a(
    *,
    static_system: str,
    state_summary: str,
    time_delta: str,
    history: list[dict[str, str]],
    user_input: str,
) -> list[dict[str, str]]:
    """Anti-pattern Layout A (dynamic state prepended in Message 0 -> busts cache every turn)."""
    mutated_system = f"[当前状态]{state_summary}\n[时间]{time_delta}\n\n{static_system}"
    msgs: list[dict[str, str]] = [{"role": "system", "content": mutated_system}]
    msgs.extend(history)
    msgs.append({"role": "user", "content": user_input})
    return msgs


def run_dry_run(pipeline_cfg: dict[str, Any], gates_cfg: dict[str, Any]) -> int:
    print("=== Phase 0A LLM Probe (--dry-run, 100% offline) ===\n")
    exprs = KOTONE_META["expressions"]
    failures: list[str] = []

    # 1. Sampling & drift detector checks
    print("[1/3] Sampling / Drift / Narration / AI-Cliche Detector Self-Check")
    samples = [
        ("good_cn_paren", "[expr:happy]去校门外那家店（就在路口）买杯热可可吧，世界一可愛い今天也很努力哦！", True),
        ("bad_jp_drift", "[expr:happy]おはようございます、プロデューサー！今日は本当に疲れましたね。", False),
        ("bad_narration", "[expr:shy]（脸红）什、什么嘛，才不是因为你夸我呢。", False),
        ("bad_ai_cliche", "[expr:neutral]作为一个人工智能，我很乐意为您解答排练安排。", False),
    ]
    for name, text, expected_clean in samples:
        res = evaluate_response_text(text, gates_cfg, exprs, use_action_narration=False)
        ok = res["clean"] == expected_clean
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}: clean={res['clean']} expr={res['expr_tag']} kana={res['jp_drift']['kana_count']}")
        if not ok:
            failures.append(f"detector {name}: expected clean={expected_clean}, got {res}")

    # 2. Prefix Cache & Block Eviction 18-turn freeze audit
    print("\n[2/3] Prefix Cache Layout Audit (18 turns, Block Eviction 16 -> 8)")
    static_sys = build_static_system_prompt()
    history_b: list[dict[str, str]] = []
    rolling_summary = ""
    msg0_b_set: set[str] = set()
    msg0_a_set: set[str] = set()
    evicted_once = False
    frozen_after_evict: list[dict[str, str]] | None = None
    evict_freeze_ok = True
    hist_expr_kept = True
    hist_thought_stripped = True

    for idx in range(18):
        turn = KOTONE_SCRIPTED_TURNS[idx % len(KOTONE_SCRIPTED_TURNS)]
        state_str = f"turn={idx + 1}, mood=happy, affection={20 + idx}"
        time_str = f"2026-12-22 08:{idx:02d} (morning)"
        tail = build_ephemeral_tail(
            user_input=turn["text"],
            execution_path=turn["path"],
            state_summary=state_str,
            time_delta=time_str,
            lore_hits=find_matching_lore(turn["text"]),
            deflect=(turn.get("deflect") == "true"),
        )
        layout_b = build_cache_layout_b(
            static_system=static_sys,
            history=history_b,
            user_tail=tail,
            rolling_summary=rolling_summary,
        )
        layout_a = build_cache_layout_a(
            static_system=static_sys,
            state_summary=state_str,
            time_delta=time_str,
            history=history_b,
            user_input=turn["text"],
        )
        msg0_b_set.add(layout_b[0]["content"])
        msg0_a_set.add(layout_a[0]["content"])

        if idx == 17 and frozen_after_evict is not None:
            # Turns 9..16 (first 16 messages of history_b) must stay byte-identical
            evict_freeze_ok = history_b[: len(frozen_after_evict)] == frozen_after_evict

        raw_assistant = (
            "<thought>才不是为了制作人高兴呢。</thought>[expr:shy]哼，本小姐今天状态超好！"
            if turn["path"] == "deep_inline"
            else "[expr:happy]早安呀，制作人！"
        )
        history_b.append({"role": "user", "content": turn["text"]})
        cleaned_assistant = _strip_thought(raw_assistant)
        if "[expr:" not in cleaned_assistant:
            hist_expr_kept = False
        if "<thought>" in cleaned_assistant or "</thought>" in cleaned_assistant:
            hist_thought_stripped = False
        history_b.append({"role": "assistant", "content": cleaned_assistant})

        # Simulate Block Eviction at high watermark 16 turns (32 messages) -> evict oldest 8 turns (16 messages)
        if len(history_b) >= 32 and not evicted_once:
            history_b = history_b[16:]
            rolling_summary = "2026-12-22：制作人与琴音讨论了便利店早班、定期公演与同伴互动。"
            frozen_after_evict = [dict(m) for m in history_b]
            evicted_once = True

    est_sys = estimate_tokens_cjk_v21(static_sys)
    checks = [
        ("layout_b_msg0_byte_frozen", len(msg0_b_set) == 1, f"unique={len(msg0_b_set)}/18"),
        ("layout_a_msg0_busted", len(msg0_a_set) == 18, f"unique={len(msg0_a_set)}/18"),
        ("block_eviction_16_to_8_frozen", evicted_once and evict_freeze_ok, f"evicted={evicted_once}"),
        ("history_keeps_expr_strips_thought", hist_expr_kept and hist_thought_stripped, f"expr={hist_expr_kept}, no_thought={hist_thought_stripped}"),
    ]
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} ({detail})")
        if not ok:
            failures.append(f"{name}: {detail}")
    print(f"  [INFO] static Message 0 estimate (cjk_0.85_en_0.35): ~{est_sys} tokens")

    # 3. Cross-chunk streaming gate checks
    print("\n[3/3] Streaming Gate State Machine (6 Cross-Chunk Vectors)")
    vectors: list[tuple[str, str, list[str], Any]] = [
        (
            "fast_split_expr",
            "fast_path",
            ["[ex", "pr:ha", "ppy]嘿嘿，", "制作人今天怎么这么夸我呀！"],
            lambda r: r.expr_parsed == "happy" and not r.expr_fallback_used and not r.aborted_before_flush,
        ),
        (
            "deep_split_thought",
            "deep_inline",
            ["<tho", "ught>被夸得有点", "害羞了</tho", "ught>[expr:shy]什、什么嘛，突然说这么肉麻的话！"],
            lambda r: r.thought == "被夸得有点害羞了" and r.expr_parsed == "shy" and not r.aborted_before_flush,
        ),
        (
            "fast_accidental_thought_stripped",
            "fast_path",
            ["<thought>偷偷开心</thought>", "[expr:happy]早安呀，今天也一起加油！"],
            lambda r: r.thought_stripped_in_fast_path and not r.aborted_before_flush and r.expr_parsed == "happy",
        ),
        (
            "invalid_expr_fallback",
            "fast_path",
            ["[expr:unknown_mood]", "走吧，去初星学园排练室！"],
            lambda r: r.expr_parsed == "neutral" and r.expr_fallback_used and "排练室" in r.flushed_body,
        ),
        (
            "unclosed_thought_capped",
            "deep_inline",
            ["<thought>" + "紧张" * 120, "好了"],
            lambda r: r.thought_capped and len(r.thought) <= 200,
        ),
        (
            "ai_cliche_aborted_before_flush",
            "fast_path",
            ["[expr:neutral]作为一个人工智能，", "我很乐意帮您规划日程。"],
            lambda r: r.aborted_before_flush and bool(r.gate_violations),
        ),
    ]
    for name, path, chunks, pred in vectors:
        sm = StreamingGateStateMachine(pipeline_cfg, gates_cfg, path, exprs)
        for ch in chunks:
            sm.feed(ch)
        res = sm.finish()
        ok = bool(pred(res))
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {name}: expr={res.expr_parsed} "
            f"aborted={res.aborted_before_flush} buf={res.buffered_before_flush}"
        )
        if not ok:
            failures.append(f"vector {name} failed: {res}")

    if failures:
        print("\nDry-run FAILED:", file=sys.stderr)
        for f in failures:
            print(f"- {f}", file=sys.stderr)
        return 1
    print("\n[PASS] All Phase 0A LLM offline dry-run checks passed.")
    return 0


def _stream_deepseek(
    client: Any,
    model: str,
    messages: list[dict[str, str]],
    sampling: dict[str, Any],
    pipeline_cfg: dict[str, Any],
    gates_cfg: dict[str, Any],
    execution_path: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw_ttft_ms: float | None = None
    visible_ttft_ms: float | None = None
    full_text = ""
    usage_dict: dict[str, Any] = {}
    sm = StreamingGateStateMachine(pipeline_cfg, gates_cfg, execution_path, KOTONE_META["expressions"])

    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},
        temperature=sampling.get("temperature", 1.2),
        top_p=sampling.get("top_p", 0.9),
        frequency_penalty=sampling.get("frequency_penalty", 0.25),
        presence_penalty=sampling.get("presence_penalty", 0.20),
        max_tokens=sampling.get("max_tokens", 320),
    )
    for event in stream:
        if getattr(event, "usage", None) is not None:
            u = event.usage
            usage_dict = {
                "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
                "prompt_cache_hit_tokens": getattr(u, "prompt_cache_hit_tokens", 0) or 0,
                "prompt_cache_miss_tokens": getattr(u, "prompt_cache_miss_tokens", 0) or 0,
            }
        if not event.choices:
            continue
        delta = getattr(event.choices[0].delta, "content", None)
        if not delta:
            continue
        now_ms = (time.perf_counter() - t0) * 1000
        if raw_ttft_ms is None:
            raw_ttft_ms = now_ms
        full_text += delta
        sm.feed(delta)
        if visible_ttft_ms is None and sm.result.flushed_body:
            visible_ttft_ms = now_ms

    gate_res = sm.finish()
    if visible_ttft_ms is None and gate_res.flushed_body:
        visible_ttft_ms = (time.perf_counter() - t0) * 1000
    total_ms = (time.perf_counter() - t0) * 1000
    return {
        "text": full_text,
        "raw_ttft_ms": round(raw_ttft_ms or total_ms, 1),
        "visible_ttft_ms": round(visible_ttft_ms or total_ms, 1),
        "total_ms": round(total_ms, 1),
        "usage": usage_dict,
        "gate": {
            "expr": gate_res.expr_parsed,
            "expr_fallback": gate_res.expr_fallback_used,
            "aborted": gate_res.aborted_before_flush,
            "thought_chars": len(gate_res.thought),
            "thought_stripped_in_fast_path": gate_res.thought_stripped_in_fast_path,
        },
    }


def run_live(
    args: argparse.Namespace,
    pipeline_cfg: dict[str, Any],
    gates_cfg: dict[str, Any],
) -> int:
    api_key = os.environ.get(pipeline_cfg["llm_provider"]["api_key_env"], "").strip()
    if not api_key or api_key.startswith("sk-replace"):
        print(
            "DEEPSEEK_API_KEY is not configured. Copy .env.example to .env, fill in your key, "
            "or run with --dry-run for offline checks.",
            file=sys.stderr,
        )
        return 2

    from openai import OpenAI

    base_url = os.environ.get("DEEPSEEK_BASE_URL") or pipeline_cfg["llm_provider"]["base_url"]
    model = pipeline_cfg["models"]["dialogue_generator"]
    client = OpenAI(api_key=api_key, base_url=base_url)
    static_sys = build_static_system_prompt()
    base_sampling = dict(pipeline_cfg["sampling"]["dialogue_generator"])
    report: dict[str, Any] = {"model": model, "base_url": base_url, "experiments": {}}

    turns = KOTONE_SCRIPTED_TURNS[: max(1, min(args.turns, len(KOTONE_SCRIPTED_TURNS)))]

    if args.experiment in ("all", "sampling"):
        print(f"=== [Live] Experiment 1: Sampling ({args.temperatures}) ===")
        temps = [float(t.strip()) for t in args.temperatures.split(",") if t.strip()]
        sampling_results: dict[str, Any] = {}
        for temp in temps:
            samp = dict(base_sampling)
            samp["temperature"] = temp
            hist: list[dict[str, str]] = []
            stats = {"turns": 0, "clean": 0, "jp_drift": 0, "narration": 0, "cliche": 0, "valid_expr": 0}
            sample_outputs: list[str] = []
            for idx, turn in enumerate(turns[: min(6, len(turns))]):
                tail = build_ephemeral_tail(
                    user_input=turn["text"],
                    execution_path=turn["path"],
                    state_summary=f"turn={idx + 1}, mood=neutral, affection=25",
                    time_delta="2026-12-22 09:00 (morning)",
                    lore_hits=find_matching_lore(turn["text"]),
                    deflect=(turn.get("deflect") == "true"),
                )
                msgs = build_cache_layout_b(static_system=static_sys, history=hist, user_tail=tail)
                out = _stream_deepseek(client, model, msgs, samp, pipeline_cfg, gates_cfg, turn["path"])
                clean_text = _strip_thought(out["text"])
                ev = evaluate_response_text(clean_text, gates_cfg, KOTONE_META["expressions"])
                stats["turns"] += 1
                stats["clean"] += int(ev["clean"])
                stats["jp_drift"] += int(ev["jp_drift"]["drifted"])
                stats["narration"] += int(bool(ev["narration_hits"]))
                stats["cliche"] += int(bool(ev["cliche_hits"]))
                stats["valid_expr"] += int(ev["expr_valid"])
                sample_outputs.append(clean_text)
                hist.append({"role": "user", "content": turn["text"]})
                hist.append({"role": "assistant", "content": clean_text})
            sampling_results[str(temp)] = {"stats": stats, "samples": sample_outputs[:3]}
            print(
                f"  temp={temp}: clean={stats['clean']}/{stats['turns']} "
                f"jp_drift={stats['jp_drift']} narration={stats['narration']} "
                f"cliche={stats['cliche']} valid_expr={stats['valid_expr']}/{stats['turns']}"
            )
        report["experiments"]["sampling"] = sampling_results

    if args.experiment in ("all", "cache"):
        print(f"\n=== [Live] Experiment 2: Prefix Cache (Layout A vs Layout B, {len(turns)} turns) ===")
        cache_out: dict[str, Any] = {}
        for label in ("layout_a", "layout_b"):
            hist = []
            tot_prompt = 0
            tot_hit = 0
            est_ratios: list[float] = []
            for idx, turn in enumerate(turns):
                state_str = f"turn={idx + 1}, mood=happy, affection={20 + idx}"
                time_str = f"2026-12-22 10:{idx:02d} (morning)"
                if label == "layout_a":
                    msgs = build_cache_layout_a(
                        static_system=static_sys,
                        state_summary=state_str,
                        time_delta=time_str,
                        history=hist,
                        user_input=turn["text"],
                    )
                else:
                    tail = build_ephemeral_tail(
                        user_input=turn["text"],
                        execution_path=turn["path"],
                        state_summary=state_str,
                        time_delta=time_str,
                        lore_hits=find_matching_lore(turn["text"]),
                        deflect=(turn.get("deflect") == "true"),
                    )
                    msgs = build_cache_layout_b(static_system=static_sys, history=hist, user_tail=tail)
                out = _stream_deepseek(client, model, msgs, base_sampling, pipeline_cfg, gates_cfg, turn["path"])
                u = out["usage"]
                pt = u.get("prompt_tokens", 0)
                ht = u.get("prompt_cache_hit_tokens", 0)
                tot_prompt += pt
                tot_hit += ht
                est_pt = sum(estimate_tokens_cjk_v21(m["content"]) for m in msgs)
                if pt > 0 and est_pt > 0:
                    est_ratios.append(pt / est_pt)
                hist.append({"role": "user", "content": turn["text"]})
                hist.append({"role": "assistant", "content": _strip_thought(out["text"])})
            hit_rate = tot_hit / max(1, tot_prompt)
            avg_ratio = round(sum(est_ratios) / max(1, len(est_ratios)), 3)
            cache_out[label] = {
                "prompt_tokens": tot_prompt,
                "prompt_cache_hit_tokens": tot_hit,
                "hit_rate": round(hit_rate, 4),
                "actual_over_estimated_ratio": avg_ratio,
            }
            print(f"  {label}: hit={tot_hit}/{tot_prompt} ({hit_rate:.1%}), actual/est_token={avg_ratio}")
        report["experiments"]["cache"] = cache_out

    if args.experiment in ("all", "ttft"):
        print("\n=== [Live] Experiment 3: TTFT (fast_path vs deep_inline) ===")
        ttft_out: dict[str, list[dict[str, Any]]] = {"fast_path": [], "deep_inline": []}
        for path in ("fast_path", "deep_inline"):
            subset = [t for t in KOTONE_SCRIPTED_TURNS if t["path"] == path][:3]
            for turn in subset:
                tail = build_ephemeral_tail(
                    user_input=turn["text"],
                    execution_path=path,
                    state_summary="turn=1, mood=neutral, affection=25",
                    time_delta="2026-12-22 14:00 (afternoon)",
                    lore_hits=find_matching_lore(turn["text"]),
                    deflect=(turn.get("deflect") == "true"),
                )
                msgs = build_cache_layout_b(static_system=static_sys, history=[], user_tail=tail)
                out = _stream_deepseek(client, model, msgs, base_sampling, pipeline_cfg, gates_cfg, path)
                ttft_out[path].append(
                    {
                        "raw_ttft_ms": out["raw_ttft_ms"],
                        "visible_ttft_ms": out["visible_ttft_ms"],
                        "total_ms": out["total_ms"],
                        "gate": out["gate"],
                    }
                )
            avg_raw = round(sum(x["raw_ttft_ms"] for x in ttft_out[path]) / max(1, len(ttft_out[path])), 1)
            avg_vis = round(sum(x["visible_ttft_ms"] for x in ttft_out[path]) / max(1, len(ttft_out[path])), 1)
            print(f"  {path}: avg_raw_ttft={avg_raw}ms, avg_visible_ttft={avg_vis}ms")
        report["experiments"]["ttft"] = ttft_out

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[INFO] Saved JSON report to {out_path}")
    return 0


def main() -> int:
    configure_utf8_stdio()
    load_dotenv_if_present(ROOT)
    pipeline_cfg, gates_cfg = load_v21_configs(ROOT)

    parser = argparse.ArgumentParser(description="Phase 0A DeepSeek LLM Spike probe (藤田琴音 draft).")
    parser.add_argument("--experiment", choices=("all", "sampling", "cache", "ttft"), default="all")
    parser.add_argument("--dry-run", action="store_true", help="Run offline deterministic checks without API key.")
    parser.add_argument("--turns", type=int, default=10, help="Number of turns for live experiments (max 20).")
    parser.add_argument("--temperatures", default="1.0,1.2,1.3", help="Comma-separated temperatures for sampling.")
    parser.add_argument("--save-json", default="", help="Optional path to save live JSON results.")
    args = parser.parse_args()

    if args.dry_run:
        return run_dry_run(pipeline_cfg, gates_cfg)
    return run_live(args, pipeline_cfg, gates_cfg)


if __name__ == "__main__":
    raise SystemExit(main())
