"""Resolve a summary's relative date only from its cited public messages."""
from datetime import datetime, time, timedelta

from backend.engine.shared.dates import resolved_dates, to_local_time


def anchor_dates(
    content: str, refs: list[tuple[str, str]], instant: datetime, expiry: datetime, zone: str,
) -> tuple[str, datetime] | None:
    current = to_local_time(instant, zone)
    wanted = resolved_dates(content, current.date())
    choices: dict[str, set[str]] = {key: set() for key in wanted}
    for source, stamp in refs:
        if not resolved_dates(source, current.date()):
            continue
        try:
            start = datetime.fromisoformat(stamp)
        except ValueError:
            return None
        if start.tzinfo is None:
            return None
        dates = resolved_dates(source, to_local_time(start, zone).date())
        for key, day in dates.items():
            if key in choices:
                choices[key].add(day)
            elif day not in content:
                # Dropping the temporal constraint turns a temporary fact into a standing one.
                return None
            local = datetime.combine(datetime.fromisoformat(day).date(), time.min, current.tzinfo)
            expiry = min(expiry, local + timedelta(days=1))
    if expiry <= instant or any(len(days) != 1 for days in choices.values()):
        return None
    for key, days in choices.items():
        content = content.replace(key, next(iter(days)) + ("晚" if key.endswith("晚") else ""))
    return content, expiry
