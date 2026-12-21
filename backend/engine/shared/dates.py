"""Calendar expressions resolved relative to the original local turn date."""

import re
from datetime import date, timedelta

_RELATIVE = re.compile(r"(?:上|下|本|这)(?:周|星期|礼拜)[一二三四五六日天]|前天|昨天|昨晚|今天|今晚|明天|明晚|后天")
_DAYS = {"前天": -2, "昨天": -1, "昨晚": -1, "今天": 0, "今晚": 0, "明天": 1, "明晚": 1, "后天": 2}


def resolved_dates(text: str, today: date) -> dict[str, str]:
    result = {}
    for phrase in _RELATIVE.findall(text):
        if phrase in _DAYS:
            offset = _DAYS[phrase]
        else:
            weekday = "一二三四五六日".index(phrase[-1].replace("天", "日"))
            offset = {"上": -7, "下": 7, "本": 0, "这": 0}[phrase[0]] + weekday - today.weekday()
        result[phrase] = (today + timedelta(days=offset)).isoformat()
    return result
