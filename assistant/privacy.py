"""
Employee-name scrubbing.

Layer 1 (main defence): tools never SELECT name columns (driver_name, receiving_clerk).
Layer 2 (this file): scrub any known employee name that slips into free text
(delay reasons, policy text, notes) before it reaches the LLM or the logs.

Production: swap `scrub_text` for Microsoft Presidio (PERSON entity) + the HR name directory.
"""
import re
from functools import lru_cache

import duckdb

from .config import DB_PATH


@lru_cache(maxsize=1)
def _name_pattern() -> re.Pattern | None:
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        names = {r[0] for r in con.execute(
            "SELECT driver_name FROM deliveries UNION SELECT receiving_clerk FROM deliveries"
        ).fetchall() if r[0]}
    if not names:
        return None
    # Match full names, and also first or last name on its own.
    parts = set(names) | {p for n in names for p in n.split() if len(p) > 2}
    alternatives = sorted(parts, key=len, reverse=True)  # longest first so full names win
    return re.compile(r"\b(" + "|".join(map(re.escape, alternatives)) + r")\b")


def scrub_text(text: str) -> str:
    pattern = _name_pattern()
    return pattern.sub("[employee]", text) if pattern and text else text


def scrub(value):
    """Recursively scrub strings inside dicts/lists returned by tools."""
    if isinstance(value, str):
        return scrub_text(value)
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    return value
