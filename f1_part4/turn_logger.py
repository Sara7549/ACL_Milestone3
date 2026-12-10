"""One JSON line per turn (brief 3.b): user message, intent, entities, template, Cypher, results,
prompt, answer, model, latency and token counts. Prediction events are logged the same way."""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict

LOG_PATH = os.environ.get("F1_TURN_LOG", os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "turns.jsonl"))
MAX_ROWS_LOGGED = 100
_lock = threading.Lock()


def _jsonable(o: Any) -> Any:
    try:
        json.dumps(o)
        return o
    except TypeError:
        return str(o)


def log_turn(record: Dict[str, Any], path: str = LOG_PATH) -> Dict[str, Any]:
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **record}
    res = rec.get("results")
    if isinstance(res, list) and len(res) > MAX_ROWS_LOGGED:
        rec["results"] = res[:MAX_ROWS_LOGGED]
        rec["results_truncated_from"] = len(res)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _lock, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=_jsonable) + "\n")
    return rec
