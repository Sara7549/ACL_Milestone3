"""Session state: entity cache, follow-up merging, pending clarification, chat history, prefill.

Pure Python (no Streamlit import) so it can be unit-tested. The Streamlit app keeps one SessionState
in st.session_state and passes it to the pipeline.
"""
from __future__ import annotations

import copy
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from contracts import REPLACE_GROUPS, SLOTS, SLOT_LABELS


def slot_text(slot: str, value: Any) -> str:
    """Human-readable value of a slot (for clarification questions and the cache panel)."""
    if isinstance(value, dict):
        return str(value.get("name", value.get("id", value)))
    return str(value)


@dataclass
class MergeResult:
    entities: Dict[str, Any]
    replaced: List[str]      # slots the new message named (overwrote or filled)
    reused: List[str]        # slots that came from the cache


def merge_entities(cache: Dict[str, Any], new: Dict[str, Any], intent: Optional[str] = None) -> MergeResult:
    """Follow-up rule (brief 1.b): keep the cache, replace only the slots the new message names.

    * A new value for a slot of a replace-group clears the other slots of that group
      ("And in 2020?" replaces a cached year range; "What about Monza?" replaces a cached GP).
    * Head-to-head: when two drivers are cached and the message names ONE driver, the second driver
      is replaced and the first is kept ("Hamilton vs Bottas" -> "What about Norris?" = Hamilton vs Norris).
      A message naming two drivers replaces both.
    """
    merged = copy.deepcopy(cache)
    replaced: List[str] = []
    new = {k: v for k, v in new.items() if k in SLOTS and v not in (None, "", [])}

    if "driver" in new and "driver2" in new:
        pass  # both slots named: plain replacement below
    elif "driver" in new and merged.get("driver2") is not None:
        new = dict(new)
        new["driver2"] = new.pop("driver")  # one driver named, two cached: replace the second one

    for slot, value in new.items():
        for group in REPLACE_GROUPS:
            if slot in group:
                for other in group - {slot}:
                    if other not in new:
                        merged.pop(other, None)
        merged[slot] = value
        replaced.append(slot)
    reused = [s for s in merged if s not in replaced]
    return MergeResult(merged, replaced, reused)


# Words that signal "same question, different slot" when the classifier found no new intent.
FOLLOWUP_RE = re.compile(
    r"^\s*(and|what about|how about|so|then|ok(ay)?|what of)\b|\b(he|she|they|him|her|his|their|"
    r"that (driver|team|race|circuit)|same (driver|team|circuit|race)|in that|there)\b", re.I)
BARE_YEAR_RE = re.compile(r"^\s*(in\s+)?(19|20)\d{2}\s*\??\s*$", re.I)


def looks_like_followup(message: str, has_new_entities: bool) -> bool:
    return bool(has_new_entities or FOLLOWUP_RE.search(message) or BARE_YEAR_RE.match(message))


@dataclass
class Pending:
    """A clarification question waiting for the user's reply."""
    kind: str                              # "ambiguous" | "missing"
    slot: str
    intent: str
    question: str
    options: List[Any] = field(default_factory=list)   # candidate slot values (ambiguous)
    base_entities: Dict[str, Any] = field(default_factory=dict)  # merged entities so far
    original_message: str = ""
    attempts: int = 0
    queue: Dict[str, List[Any]] = field(default_factory=dict)   # further ambiguous slots still to ask (slot -> options)


@dataclass
class SessionState:
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    cache: Dict[str, Any] = field(default_factory=dict)
    last_intent: Optional[str] = None
    pending: Optional[Pending] = None
    history: List[Dict[str, Any]] = field(default_factory=list)   # chat thread (incl. clarifications)
    turn: int = 0
    last_trace: Optional[Dict[str, Any]] = None
    prefill: Optional[Dict[str, Any]] = None       # set when the chat routes to the prediction view
    goto_view: Optional[str] = None                # "Prediction" -> app switches view once

    def cache_view(self) -> List[Dict[str, str]]:
        """Rows for the 'entity cache' panel, in slot order."""
        return [{"slot": SLOT_LABELS[s], "value": slot_text(s, self.cache[s])} for s in SLOTS if s in self.cache]

    def update_cache(self, entities: Dict[str, Any], intent: Optional[str]) -> None:
        """Called only after an in-domain turn succeeded (out-of-domain turns never touch the cache)."""
        self.cache = copy.deepcopy(entities)
        if intent:
            self.last_intent = intent

    def reset(self) -> None:
        self.__init__()  # type: ignore[misc]
