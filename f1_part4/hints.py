"""Numeric pre-race hints in a chat message (used to pre-fill the prediction form): 'grid 3', 'P3', 'from pole',
'qualified 2nd', 'round 5', 'age 24'. Only what the message literally says; nothing is guessed."""
import re
from typing import Dict

_N = r"(\d{1,2})(?:st|nd|rd|th)?"
_PATTERNS = [
    ("quali_position", rf"\bqualif\w*\s*(?:in\s*|on\s*|at\s*|as\s*)?(?:p|pos|position\s*)?{_N}\b"),
    ("grid", rf"\bgrid\s*(?:position|slot|spot)?\s*(?:of\s*)?(?:p)?{_N}\b"),
    ("grid", rf"\bstart(?:ing|s|ed)?\s*(?:from\s*|on\s*|in\s*)?(?:the\s*)?(?:grid\s*)?(?:position\s*|slot\s*|spot\s*)?(?:p)?{_N}\b"),
    ("grid", rf"\b{_N}\s+on the grid\b"),
    ("grid", r"\b(?:from|on)\s+pole\b()"),
    ("grid", r"\bp(\d{1,2})\b"),
    ("round", r"\bround\s*(\d{1,2})\b"),
    ("driver_age", r"\bage\s*(?:of\s*)?(\d{2})\b"),
    ("driver_age", r"\b(\d{2})\s*(?:years?[- ]old|yo)\b"),
]


def numeric_hints(message: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key, pat in _PATTERNS:
        if key in out:
            continue
        m = re.search(pat, message, re.I)
        if m:
            out[key] = float(m.group(1)) if m.group(1) else 1.0
    return out
