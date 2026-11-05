"""
Grounding check (hallucination guard).

Rule: every number in the final answer must come from data the tools returned
(or from the question, today's date, or the user's own store id).

What counts as "the same number":
  * exact match:            23 left            <- on_hand: 23
  * sensible rounding:      about 19 a day     <- sells_per_weekday: 19.1
  * minutes shown as hours: about 13 hours     <- minutes_late: 770
  * times:                  7:50 pm / 19:50    <- eta_time "7:50 pm" / current_eta "... 19:50"
  * prices / percentages:   $1.58, 38.3%       <- unit_cost 1.58, margin_pct 38.3

Known limitation (by design): small whole numbers 0-10 are not checked, because they are
usually list sizes or counts the model derives ("top 5", "8 more"). Bigger numbers must match.
"""
import re
from dataclasses import dataclass, field
from datetime import date

_TIME = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_NUM = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
SMALL_INT_MAX = 10


@dataclass
class GroundingResult:
    ok: bool
    ungrounded: list[str] = field(default_factory=list)
    checked: int = 0


def _times(text: str) -> set[str]:
    """'19:50' -> {'19:50', '7:50'};  '7:50' -> {'7:50'}"""
    out = set()
    for h, m in _TIME.findall(text):
        h = int(h)
        out.add(f"{h}:{m}")
        out.add(f"{h % 12 or 12}:{m}")
    return out


def _numbers(text: str) -> list[float]:
    text = _TIME.sub(" ", text)  # times are checked separately
    return [float(n.replace(",", "")) for n in _NUM.findall(text)]


def _collect(value, key: str, nums: set[float], times: set[str]) -> None:
    """Walk tool results and collect every number and time they contain."""
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        nums.add(float(value))
        if "minute" in key:  # allow "about 13 hours" for 770 minutes
            nums.add(value / 60)
        return
    if isinstance(value, str):
        times.update(_times(value))
        nums.update(_numbers(value))
        return
    if isinstance(value, dict):
        for k, v in value.items():
            _collect(v, k, nums, times)
    elif isinstance(value, list):
        for v in value:
            _collect(v, key, nums, times)


def _matches(a: float, known: set[float]) -> bool:
    if a.is_integer():  # "19" may be a rounded 19.1; "13 hours" a rounded 12.8
        return any(abs(a - k) <= 0.5 for k in known)
    # A decimal like 38.3 or 3.99 must match a decimal in the data (3.99 is NOT "4").
    return any(abs(a - k) <= 0.05 for k in known if not float(k).is_integer())


def check_grounding(answer: str, tool_results: list[dict], question: str = "",
                    extra_known: list[float] | None = None) -> GroundingResult:
    nums: set[float] = set(extra_known or [])
    times: set[str] = set()
    for r in tool_results:
        _collect(r, "", nums, times)
    _collect(question, "", nums, times)
    today = date.today()
    date_parts = {float(today.year), float(today.month), float(today.day)}  # whole-number matches only

    ungrounded, checked = [], 0
    for h, m in _TIME.findall(answer):  # each clock time written in the answer
        checked += 1
        written = f"{int(h)}:{m}"
        if written not in times:  # tool times are stored in both 24h and 12h form
            ungrounded.append(written)
    for a in _numbers(answer):
        if a.is_integer() and 0 <= a <= SMALL_INT_MAX:
            continue
        checked += 1
        if not (_matches(a, nums) or a in date_parts):
            ungrounded.append(f"{a:g}")
    ungrounded = list(dict.fromkeys(ungrounded))
    return GroundingResult(ok=not ungrounded, ungrounded=ungrounded, checked=checked)
