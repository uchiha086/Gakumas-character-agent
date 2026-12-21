"""Deterministic Layer 1 Time-Delta Hook (emotional decay + cross-day scene refresh).

All mutations produced here are returned as `sync_column_patch` so the foreground sync path
commits them atomically to SQLite even when a turn triggers `low_info_skip`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from backend.engine.shared.config import TemporalHookConfig
from backend.engine.shared.models import CharacterCard, CharacterState, TimeDeltaInfo, utc_now


def _resolve_tz(tz_name: str) -> tzinfo:
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        # Safe Windows fallback when tzdata package is unavailable
        if tz_name == "Asia/Shanghai":
            return timezone(timedelta(hours=8))
        return timezone.utc


class TimeDeltaHook:
    def __init__(self, config: TemporalHookConfig) -> None:
        self._config = config
        self._tz = _resolve_tz(config.timezone)

    def update_config(self, config: TemporalHookConfig) -> None:
        self._config = config
        self._tz = _resolve_tz(config.timezone)

    def local_time(self, instant: datetime) -> datetime:
        if instant.tzinfo is None:
            instant = instant.replace(tzinfo=timezone.utc)
        return instant.astimezone(self._tz)

    def _map_gap_bucket(self, elapsed_minutes: float) -> str:
        buckets = self._config.gap_buckets_minutes
        if elapsed_minutes <= buckets.continuous:
            return "continuous"
        if elapsed_minutes <= buckets.short_break:
            return "short_break"
        if elapsed_minutes <= buckets.hours:
            return "hours"
        if elapsed_minutes <= buckets.days:
            return "days"
        return "long_absence"

    def _map_time_of_day(self, local_dt: datetime) -> str:
        hour = local_dt.hour
        for bucket, bounds in self._config.time_of_day_buckets.items():
            if len(bounds) == 2 and bounds[0] <= hour <= bounds[1]:
                return bucket
        return "afternoon"

    def evaluate(
        self,
        *,
        card: CharacterCard,
        state: CharacterState,
        now: datetime | None = None,
    ) -> tuple[TimeDeltaInfo, dict[str, Any]]:
        current = now or utc_now()
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        local_now = current.astimezone(self._tz)
        tod = self._map_time_of_day(local_now)

        if not self._config.enabled or state.last_interaction_at is None:
            return (
                TimeDeltaInfo(
                    elapsed_seconds=0.0,
                    gap_bucket="continuous",
                    local_time_of_day=tod,
                    cross_day=False,
                    mood_decayed_from=None,
                ),
                {},
            )

        prev = state.last_interaction_at
        if prev.tzinfo is None:
            prev = prev.replace(tzinfo=timezone.utc)
        local_prev = prev.astimezone(self._tz)

        elapsed_seconds = max(0.0, (current - prev).total_seconds())
        elapsed_hours = elapsed_seconds / 3600.0
        elapsed_minutes = elapsed_seconds / 60.0
        cross_day = local_now.date() != local_prev.date()
        gap_bucket = self._map_gap_bucket(elapsed_minutes)

        sync_patch: dict[str, Any] = {}
        mood_decayed_from: str | None = None

        if elapsed_hours >= self._config.mood_decay_hours and state.mood != card.default_mood:
            mood_decayed_from = state.mood
            sync_patch["mood"] = card.default_mood

        if self._config.cross_day_scene_refresh and cross_day:
            slot = card.daily_schedule.get(tod)
            if slot is not None:
                sync_patch["scene"] = {
                    "location": slot.location,
                    "time_of_day": tod,
                    "activity": slot.activity,
                }
            else:
                sync_patch["scene"] = {
                    "location": state.scene.location,
                    "time_of_day": tod,
                    "activity": state.scene.activity,
                }

        return (
            TimeDeltaInfo(
                elapsed_seconds=round(elapsed_seconds, 2),
                gap_bucket=gap_bucket,
                local_time_of_day=tod,
                cross_day=cross_day,
                mood_decayed_from=mood_decayed_from,
            ),
            sync_patch,
        )

    @staticmethod
    def format_context(info: TimeDeltaInfo, now: datetime | None = None) -> str:
        current = now or utc_now()
        return (
            f"当前时段={info.local_time_of_day} | 距上次互动={info.elapsed_seconds / 60:.0f}分钟 "
            f"({info.gap_bucket}) | 跨天={info.cross_day} | "
            f"情绪回落={info.mood_decayed_from or '无'} | 日期={current.strftime('%Y-%m-%d')}"
        )
