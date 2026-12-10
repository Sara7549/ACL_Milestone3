#!/usr/bin/env python
"""
capture_payloads.py - saves the prediction-explanation payloads that explanation_cases.py sends to the LLM layer,
so llm_eval.py can re-score the SAME cases with every model and prompt.

It wraps llm_layer.explain_prediction (records the payload, then calls the real function), then runs
explanation_cases.py unchanged. Note: that re-runs explanation_cases.py, so its own output files are rewritten
with fresh results (same cases, same model).

Run from f1_part4/ :  python capture_payloads.py
Output: explanation_payloads.json  ([{"case": "...", "payload": {...}}, ...])
"""
import json
import os
import runpy
import sys

import llm_layer as L

HERE = os.path.dirname(os.path.abspath(__file__))
captured = {}
_orig = L.explain_prediction


def _spy(model_id, payload):
    need = ("features", "probability", "label", "top_positive", "top_negative")
    if all(k in payload for k in need):
        ctx = payload.get("context") or {}
        drv = (ctx.get("driver") or {}).get("name", "?")
        key = f"{drv} | {ctx.get('year', '')} {ctx.get('gp', '')} | {payload['label']}".strip()
        captured.setdefault(key, payload)
    return _orig(model_id, payload)


L.explain_prediction = _spy
sys.path.insert(0, HERE)
runpy.run_path(os.path.join(HERE, "explanation_cases.py"), run_name="__main__")

if not captured:
    sys.exit("Nothing captured: explanation_cases.py does not call llm_layer.explain_prediction(model, payload). "
             "Run:  Select-String -Path explanation_cases.py -Pattern 'explain_prediction|run_prediction|json'  and send me the lines.")
out = [{"case": k, "payload": v} for k, v in captured.items()]
json.dump(out, open(os.path.join(HERE, "explanation_payloads.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print(f"saved {len(out)} explanation cases -> explanation_payloads.json")