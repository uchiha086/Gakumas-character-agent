"""Interleavings are deterministic because an acquire or finish never awaits."""
from __future__ import annotations

import pytest
from backend.engine.shared.understanding_health import UnderstandingHealth


def trip(health: UnderstandingHealth) -> None:
    for at, failure in enumerate(("timeout", "unavailable")):
        ticket = health.acquire("a", now=at)
        assert ticket.mode == "primary"
        health.finish(ticket, result=failure, now=at, threshold=2, cooldown=3)
    assert health.snapshot("a", now=1) == {"state": "open", "failures": 2, "retry_after_ms": 3000}


@pytest.mark.parametrize("result", ["ok", "invalid"])
def test_available_response_breaks_streak_and_recovers_probe(result: str):
    health = UnderstandingHealth()
    for status in ("timeout", result):
        ticket = health.acquire("a", now=0)
        health.finish(ticket, result=status, now=0, threshold=2, cooldown=3)
    assert health.snapshot("a", now=0)["failures"] == 0
    trip(health)
    blocked = health.acquire("a", now=3.75)
    assert blocked.mode == "open"
    health.finish(blocked, result="ok", now=3.75, threshold=2, cooldown=3)
    assert health.snapshot("a", now=3.75)["retry_after_ms"] == 250
    assert health.snapshot("a", now=4)["state"] == "half_open"
    probe = health.acquire("a", now=4)
    assert probe.mode == "probe"
    assert health.acquire("a", now=10).mode == "open"
    health.finish(probe, result=result, now=11, threshold=2, cooldown=3)
    assert health.snapshot("a", now=11) == {"state": "closed", "failures": 0, "retry_after_ms": 0}
    assert health.acquire("a", now=11).mode == "primary"


def test_probe_cancel_releases_slot_and_failed_probe_restarts_cooldown():
    health = UnderstandingHealth()
    trip(health)
    cancelled = health.acquire("a", now=4)
    health.finish(cancelled, result="cancelled", now=5, threshold=2, cooldown=3)
    assert health.snapshot("a", now=5)["failures"] == 2
    replacement = health.acquire("a", now=5)
    assert replacement.mode == "probe"
    health.finish(cancelled, result="ok", now=5, threshold=2, cooldown=3)
    assert health.acquire("a", now=5).mode == "open"
    health.finish(replacement, result="timeout", now=6, threshold=10, cooldown=4)
    assert health.snapshot("a", now=7) == {"state": "open", "failures": 3, "retry_after_ms": 3000}
    assert health.acquire("a", now=10).mode == "probe"


def test_late_completions_do_not_change_new_epoch():
    health = UnderstandingHealth()
    late = [health.acquire("a", now=0) for _ in range(3)]
    trip(health)
    health.finish(late[0], result="ok", now=2, threshold=2, cooldown=3)
    assert health.acquire("a", now=3).mode == "open"
    probe = health.acquire("a", now=4)
    health.finish(late[1], result="ok", now=5, threshold=2, cooldown=3)
    assert health.acquire("a", now=5).mode == "open"
    health.finish(probe, result="ok", now=6, threshold=2, cooldown=3)
    health.finish(late[2], result="timeout", now=7, threshold=1, cooldown=3)
    assert health.snapshot("a", now=7)["failures"] == 0


def test_model_switch_resets_state_and_snapshot_is_read_only():
    health = UnderstandingHealth()
    trip(health)
    assert health.snapshot("b", now=2)["state"] == "closed"
    assert health.snapshot("a", now=2)["state"] == "open"
    probe = health.acquire("a", now=4)
    assert health.acquire("b", now=4).mode == "primary"
    assert health.acquire("a", now=4).mode == "primary"
    health.finish(probe, result="unavailable", now=5, threshold=1, cooldown=3)
    assert health.snapshot("a", now=5)["state"] == "closed"


def test_cancelled_primary_and_duplicate_finish_do_not_count():
    health = UnderstandingHealth()
    ticket = health.acquire("a", now=0)
    for _ in range(2):
        health.finish(ticket, result="timeout", now=1, threshold=2, cooldown=3)
    cancelled = health.acquire("a", now=2)
    assert cancelled.mode == "primary"
    health.finish(cancelled, result="cancelled", now=2, threshold=2, cooldown=3)
    assert health.snapshot("a", now=2) == {"state": "closed", "failures": 1, "retry_after_ms": 0}
