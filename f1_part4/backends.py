"""Pick the real Part 1-3 modules when they exist, the DEMO placeholders otherwise."""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import demo_backend as demo


def _try(name: str):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name == name:
            return None
        raise


@dataclass
class Backends:
    classify: Callable[..., Any]
    extract: Callable[..., Any]
    required_slots: Dict[str, List[str]]
    retrieve: Callable[..., Any]
    models: List[str]
    answer: Callable[..., Any]
    explain_prediction: Callable[..., Any]
    predictor: Any
    actual_finish: Callable[..., Any]
    prerace_facts: Callable[..., Any]
    direct_reading: Callable[..., str]
    intent_approach: str = "rule"
    demo_parts: List[str] = field(default_factory=list)   # which parts are still placeholders


def load_backends(intent_approach: str = "rule") -> Backends:
    ic, ee, rt, ll, pr = (_try(n) for n in ("intent_classifier", "entity_extractor", "retrieval", "llm_layer", "prediction"))
    demo_parts = [n for n, m in (("Part 1 intent_classifier", ic), ("Part 1 entity_extractor", ee), ("Part 2 retrieval", rt),
                                  ("Part 3 llm_layer", ll), ("Part 2 prediction", pr)) if m is None]
    g = lambda mod, attr, fb: getattr(mod, attr) if mod is not None and hasattr(mod, attr) else fb
    return Backends(
        classify=g(ic, "classify", demo.classify),
        extract=g(ee, "extract", demo.extract),
        required_slots=g(rt, "REQUIRED_SLOTS", demo.REQUIRED_SLOTS),
        retrieve=g(rt, "retrieve", demo.retrieve),
        models=list(g(ll, "MODELS", demo.MODELS)),
        answer=g(ll, "answer", demo.answer),
        explain_prediction=g(ll, "explain_prediction", demo.explain_prediction),
        predictor=(pr.load_predictor() if pr is not None and hasattr(pr, "load_predictor") else demo.DemoPredictor()),
        actual_finish=g(rt, "actual_finish", demo.actual_finish),
        prerace_facts=g(rt, "prerace_facts", demo.prerace_facts),
        direct_reading=g(ll, "direct_reading", demo.direct_reading),
        intent_approach=intent_approach,
        demo_parts=demo_parts,
    )
