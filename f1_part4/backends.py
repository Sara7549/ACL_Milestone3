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
    intent_approaches: List[str] = field(default_factory=lambda: ["rule"])
    missing_check: Optional[Callable[..., Optional[str]]] = None   # Part 1's "what is missing" question, or None
    demo_parts: List[str] = field(default_factory=list)   # which parts are still placeholders


def _load_nlu():
    """Part 1 through nlu_adapter; any import problem (missing src/nlu, missing pandas/sklearn, CSVs not found) -> demo."""
    try:
        import nlu_adapter
        nlu_adapter.data_dir()          # fail early if the CSVs are not there
        return nlu_adapter, None
    except Exception as e:              # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


def load_backends(intent_approach: str = "rule") -> Backends:
    nlu, nlu_err = _load_nlu()
    rt, ll, pr = (_try(n) for n in ("retrieval", "llm_layer", "prediction"))
    demo_parts = [n for n, m in (("Part 2 retrieval", rt), ("Part 3 llm_layer", ll), ("Part 2 prediction", pr)) if m is None]
    if nlu is None:
        demo_parts.insert(0, f"Part 1 NLU ({nlu_err})")
    g = lambda mod, attr, fb: getattr(mod, attr) if mod is not None and hasattr(mod, attr) else fb
    return Backends(
        classify=g(nlu, "classify", demo.classify),
        extract=g(nlu, "extract", demo.extract),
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
        intent_approaches=list(g(nlu, "APPROACHES", ["rule"])),
        missing_check=g(nlu, "missing_check", None),
        demo_parts=demo_parts,
    )
