"""
The integration layer (Part 4): one user message -> one TurnResult.

    message -> [pending clarification?] -> extract + classify -> follow-up / cache merge
            -> refusal | prediction redirect | clarification | retrieval -> LLM x2 -> log

Nothing here knows how Parts 1-3 work; it only uses the contracts in contracts.py.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import turn_logger
from backends import Backends
from contracts import (API_ERROR_TEXT, NO_DATA_TEXT, OUT_OF_SCOPE, OUT_OF_SCOPE_TEXT, PODIUM_PREDICTION, SLOT_LABELS,
                       NO_TEMPLATE_TEXT,
                       IntentResult, LLMResult, RetrievalResult)
from feature_spec import prefill_from_chat, to_model_row, validate
from global_shap_findings import GLOBAL_SHAP_FINDINGS
from session_state import Pending, SessionState, looks_like_followup, merge_entities, slot_text


# ---------------------------------------------------------------------------------------------
@dataclass
class ModelAnswer:
    model: str
    text: str                      # what the user sees (LLM text, or the direct reading on failure)
    api_error: bool = False        # True -> UI shows only "API connection error" + the fallback wording
    prompt: str = ""
    latency_s: float = 0.0
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None


@dataclass
class TurnResult:
    kind: str                      # answer | no_data | refusal | clarification | prediction_redirect | error
    text: str                      # assistant message for the thread (shared text; per-model answers are separate)
    answers: List[ModelAnswer] = field(default_factory=list)
    trace: Optional[Dict[str, Any]] = None     # None for refusals / clarifications: "no retrieval trace"


# ---------------------------------------------------------------------------------------------
def _alt_ok(alt: str, ents: Dict[str, Any]) -> bool:
    if alt == "year_range":
        return "year_from" in ents and "year_to" in ents
    if alt == "year_any":                       # a single year OR any range bound
        return any(k in ents for k in ("year", "year_from", "year_to"))
    return all(_alt_ok(a, ents) if a in ("year_range", "year_any") else a in ents for a in alt.split("+"))


def _slot_ok(req: str, ents: Dict[str, Any]) -> bool:
    """A requirement is a slot name, alternatives 'a|b', or a combination 'a+b' (all needed).
    Examples: 'driver', 'gp+year|circuit+year', 'year_any'. 'year_range' = year_from AND year_to."""
    return any(_alt_ok(alt, ents) for alt in req.split("|"))


def missing_slots(intent: str, required: Dict[str, List[str]], ents: Dict[str, Any]) -> List[str]:
    return [r for r in required.get(intent, []) if not _slot_ok(r, ents)]


def ask_for(req: str) -> Tuple[str, str]:
    """(slot to fill, question text) for a missing requirement."""
    first = req.split("|")[0].split("+")[0]
    if first in ("year", "year_range", "year_from", "year_any"):
        return "year", "Which season (year) do you mean?"
    if first == "gp":
        return "gp", "Which Grand Prix do you mean (for example, the German Grand Prix)?"
    return first, f"Which {SLOT_LABELS.get(first, first).lower()} do you mean?"


def _ambiguity_question(slot: str, options: List[Any]) -> str:
    opts = "\n".join(f"{i}. {slot_text(slot, o)}" for i, o in enumerate(options, 1))
    return (f"Your message matches more than one {SLOT_LABELS.get(slot, slot).lower()}:\n\n{opts}\n\n"
            f"Which one do you mean? (reply with the number or the full name)")


def _pick_option(reply: str, options: List[Any]) -> Optional[Any]:
    r = reply.strip().lower()
    m = re.fullmatch(r"#?\s*(\d+)\s*[.)]?", r)
    if m and 1 <= int(m.group(1)) <= len(options):
        return options[int(m.group(1)) - 1]
    toks = [t for t in re.findall(r"[a-z0-9]+", r) if t not in ("the", "i", "mean", "one", "of")]
    if not toks:
        return None
    hits = [o for o in options if all(t in re.findall(r"[a-z0-9]+", slot_text("", o).lower()) for t in toks)]
    return hits[0] if len(hits) == 1 else None


def _direct_reading(be: Backends, rows: List[Dict[str, Any]], scope: str = "") -> str:
    try:
        return be.direct_reading(rows, scope=scope)
    except TypeError:                       # a direct_reading(rows) without the scope argument
        return be.direct_reading(rows)


def _call_models(be: Backends, models: List[str], question: str, intent: str, ents: Dict[str, Any],
                 ret: RetrievalResult) -> List[ModelAnswer]:
    def one(m: str) -> ModelAnswer:
        t0 = time.time()
        try:
            r: LLMResult = be.answer(m, question, intent, ents, ret)
        except Exception as e:  # any provider / key / network failure
            r = LLMResult(m, error=f"{type(e).__name__}: {e}", latency_s=time.time() - t0)
        if r.error or not (r.text or "").strip():
            return ModelAnswer(m, _direct_reading(be, ret.rows, ret.scope_note), True, r.prompt, r.latency_s or (time.time() - t0),
                               r.input_tokens, r.output_tokens)
        return ModelAnswer(m, r.text.strip(), False, r.prompt, r.latency_s, r.input_tokens, r.output_tokens)

    with ThreadPoolExecutor(max_workers=max(1, len(models))) as ex:
        return list(ex.map(one, models))


# ---------------------------------------------------------------------------------------------
def handle(message: str, state: SessionState, be: Backends, models: List[str]) -> TurnResult:
    """Process ONE chat message. Mutates `state` (history, cache, pending, prefill)."""
    t0 = time.time()
    state.turn += 1
    state.history.append({"role": "user", "content": message})
    cache_before = dict(state.cache)

    res, log = _handle(message, state, be, models, cache_before)
    state.history.append({"role": "assistant", "kind": res.kind, "content": res.text,
                          "answers": [a.__dict__ for a in res.answers], "trace": res.trace})
    state.last_trace = res.trace if res.trace else state.last_trace
    turn_logger.log_turn({"session_id": state.session_id, "turn": state.turn, "user_message": message,
                          "kind": res.kind, "cache_before": cache_before, "cache_after": dict(state.cache),
                          "turn_latency_s": round(time.time() - t0, 3), **log})
    return res


def _handle(message: str, state: SessionState, be: Backends, models: List[str],
            cache_before: Dict[str, Any]) -> Tuple[TurnResult, Dict[str, Any]]:
    base_log: Dict[str, Any] = {"intent": None, "entities": None, "template": None, "cypher": None, "params": None,
                                "results": None, "models": []}
    source = "classifier"
    intent: Optional[str] = None
    new_ents: Dict[str, Any] = {}
    numeric: Dict[str, float] = {}
    merged: Dict[str, Any] = {}
    score, approach = None, be.intent_approach

    # ---- 1. a clarification is waiting for this reply ------------------------------------
    p = state.pending
    if p:
        ex_reply = be.extract(message)
        numeric = ex_reply.numeric
        choice = None
        if p.kind == "ambiguous":
            choice = _pick_option(message, p.options) or ex_reply.entities.get(p.slot)
            if choice is not None:
                intent, source = p.intent, "clarification"
                merged = merge_entities(p.base_entities, {p.slot: choice}).entities
                new_ents = {p.slot: choice}
        else:  # missing: any entity in the reply resumes the question (it is re-checked for further gaps)
            named = dict(ex_reply.entities)
            if named and not ex_reply.ambiguous:
                merged = merge_entities(p.base_entities, named).entities
                new_ents, intent, source = named, p.intent, "clarification"
            # a reply naming nothing (or an ambiguous name) falls through to normal handling
        if intent is None:
            p.attempts += 1
            if p.attempts < 2 and p.kind == "ambiguous":
                msg = "I could not tell which one you mean. " + p.question
                return TurnResult("clarification", msg), {**base_log, "intent": p.intent, "note": "re-asked"}
            state.pending = None           # give up on the pending question: treat the reply as a new message
        else:
            state.pending = None
            if p.queue:                      # another unclear name in the same message: ask it next
                slot2 = next(iter(p.queue))
                q2 = _ambiguity_question(slot2, p.queue[slot2])
                rest = {k: v for k, v in p.queue.items() if k != slot2}
                state.pending = Pending("ambiguous", slot2, p.intent, q2, p.queue[slot2], merged, p.original_message, 0, rest)
                return TurnResult("clarification", q2), {**base_log, "intent": p.intent, "entities": merged, "note": f"ambiguous {slot2}"}
            return _execute(message, state, be, models, intent, merged, new_ents, source, base_log, cache_before,
                            numeric, score, approach)

    # ---- 2. a fresh message: extract + classify ------------------------------------------
    ex = be.extract(message)
    numeric = ex.numeric
    # Follow-up shape ("And in 2020?", "What about Norris?", "2021?", "...did he...?"): the message adds entities
    # or a pronoun but no content words of its own -> keep the cached intent WITHOUT classifying (a bare entity
    # would otherwise be pulled toward some default intent by the classifier's entity hints).
    followup_form = bool(state.last_intent and state.cache and ex.n_content == 0
                         and (ex.entities or ex.ambiguous or ex.pronoun))
    if followup_form:
        ir = IntentResult(state.last_intent, True, None, approach, "follow-up: cached intent kept")
        source = "cache"
    else:
        ir = be.classify(message, approach)
    score, approach = ir.score, ir.approach or approach
    base_log.update(intent_approach=approach, intent_score=score, intent_note=ir.note, new_entities=ex.entities)

    if ir.confident and ir.label == OUT_OF_SCOPE:
        # refusal: no retrieval, no trace, and the cache is NOT cleared or changed
        return TurnResult("refusal", OUT_OF_SCOPE_TEXT), {**base_log, "intent": OUT_OF_SCOPE, "entities": dict(state.cache)}

    if ir.confident and ir.label:
        intent = ir.label
        if followup_form:
            source = "cache"
    elif state.last_intent and state.cache and (
            (ex.n_content is not None and ex.n_content <= 3 and (ex.entities or ex.ambiguous or ex.pronoun))
            or looks_like_followup(message, bool(ex.entities or ex.ambiguous))):
        intent, source = state.last_intent, "cache"          # follow-up keeps the cached intent
    else:
        txt = ("I'm not sure what you want to know. Could you rephrase the question? For example: "
               "\"How many points did Hamilton score in 2019?\" or \"Who won the 2019 German Grand Prix?\"")
        return TurnResult("clarification", txt), {**base_log, "intent": None, "entities": dict(state.cache),
                                                  "note": "rephrase requested (low confidence)"}

    # ---- 3. ambiguous entity (e.g. "Schumacher") -> ask, never guess -------------------------
    unresolved = list(ex.ambiguous)      # an unclear name is always asked, even if another driver was clear
    named = dict(ex.entities)
    if unresolved:
        slot = unresolved[0]
        base = merge_entities(state.cache, named, intent).entities
        base.pop(slot, None)
        q = _ambiguity_question(slot, ex.ambiguous[slot])
        queue = {k: ex.ambiguous[k] for k in unresolved[1:]}
        for k in queue:
            base.pop(k, None)
        state.pending = Pending("ambiguous", slot, intent, q, ex.ambiguous[slot], base, message, 0, queue)
        return TurnResult("clarification", q), {**base_log, "intent": intent, "entities": base, "note": f"ambiguous {slot}"}

    merged = merge_entities(state.cache, named, intent).entities
    return _execute(message, state, be, models, intent, merged, named, source, base_log, cache_before, numeric, score, approach)


def _execute(message, state: SessionState, be: Backends, models, intent, merged, new_ents, source, base_log,
             cache_before, numeric, score, approach) -> Tuple[TurnResult, Dict[str, Any]]:
    replaced = [s for s in merged if merged.get(s) != cache_before.get(s)]   # slots this turn changed or filled
    reused = [s for s in merged if s not in replaced]                        # slots that came from the cache
    log = {**base_log, "intent": intent, "entities": merged, "new_entities": new_ents, "intent_source": source}

    # ---- required entities: Part 1's own rules/wording (hook) + the structural REQUIRED_SLOTS ----------
    q = be.missing_check(intent, merged) if getattr(be, "missing_check", None) else None
    required = {**be.required_slots, PODIUM_PREDICTION: ["driver"]}
    miss = missing_slots(intent, required, merged)
    if q or miss:
        slot, structural_q = ask_for(miss[0]) if miss else ("", "")
        state.pending = Pending("missing", slot, intent, q or structural_q, [], merged, message)
        return TurnResult("clarification", q or structural_q), {**log, "note": f"missing {miss or q}"}

    # ---- podium-prediction path -----------------------------------------------------------
    if intent == PODIUM_PREDICTION:
        state.update_cache(merged, intent)
        state.prefill = prefill_from_chat(merged, numeric)
        state.goto_view = "Prediction"
        who = slot_text("driver", merged["driver"])
        sup = state.prefill["supplied"]
        extra = (f" I filled {len(sup)} field(s) from your message; the rest are defaults shown in gray."
                 if sup else " Nothing numeric was in your message, so all other fields are defaults shown in gray.")
        return TurnResult("prediction_redirect", f"Opening the prediction view for {who}.{extra}"), log

    # ---- retrieval ------------------------------------------------------------------------
    try:
        ret: RetrievalResult = be.retrieve(intent, merged)
    except NotImplementedError as e:
        return TurnResult("error", f"I recognised this as '{intent}', but there is no retrieval template for it yet ({e})."), {
            **log, "error": f"NotImplementedError: {e}"}
    except Exception as e:
        return TurnResult("error", f"The knowledge graph could not be queried ({type(e).__name__}). Please try again."), {
            **log, "error": f"{type(e).__name__}: {e}"}
    graphical = bool(ret.graph and (ret.graph.nodes or ret.graph.edges))
    trace = {"intent": intent, "intent_source": source, "approach": approach, "score": score,
             "entities": merged, "new": replaced, "reused": reused, "cache_before": cache_before,
             "template": ret.template, "cypher": ret.cypher, "params": ret.params, "rows": ret.rows,
             "graph": ret.graph if graphical else None, "scope_note": ret.scope_note}
    log.update(template=ret.template, cypher=ret.cypher, params=ret.params, results=ret.rows)

    if ret.template.endswith(":no_template"):   # nothing was queried, so do not claim the graph has no data
        return TurnResult("clarification", NO_TEMPLATE_TEXT, [], None), log

    if not ret.rows:       # empty result: say so, never let the LLM fill the gap
        state.update_cache(merged, intent)
        return TurnResult("no_data", NO_DATA_TEXT, [], trace), log

    answers = _call_models(be, models, message, intent, merged, ret)
    log["models"] = [{"model": a.model, "prompt": a.prompt, "answer": a.text, "api_error": a.api_error,
                      "latency_s": round(a.latency_s, 3), "input_tokens": a.input_tokens,
                      "output_tokens": a.output_tokens} for a in answers]
    state.update_cache(merged, intent)
    return TurnResult("answer", "", answers, trace), log


# ---------------------------------------------------------------------------------------------
# Prediction path (manual or pre-filled form)
# ---------------------------------------------------------------------------------------------
def run_prediction(values: Dict[str, Any], context: Dict[str, Any], be: Backends, llm_model: str,
                   session_id: str = "") -> Dict[str, Any]:
    """Validate -> score -> actual finish -> pre-race graph facts -> LLM explanation -> log.
    Invalid input returns errors and NO probability."""
    clean, errors = validate(values)
    if errors:
        turn_logger.log_turn({"session_id": session_id, "kind": "prediction_refused", "errors": errors, "values": values})
        return {"ok": False, "errors": errors}

    row = to_model_row(clean)
    pred = be.predictor.predict(row)
    contrib = sorted(pred.contributions.items(), key=lambda kv: kv[1], reverse=True)
    pos = [(f, round(v, 4)) for f, v in contrib if v > 0][:3]
    neg = [(f, round(v, 4)) for f, v in reversed(contrib) if v < 0][:3]

    actual = None
    facts: List[str] = []
    try:
        actual = be.actual_finish(context)
    except Exception:
        pass
    try:
        # Part 2 returns dicts {name, text, cypher, params, rows}; the UI and the LLM only need the sentence
        facts = [f["text"] if isinstance(f, dict) else f for f in be.prerace_facts(context)]
    except Exception:
        pass

    payload = {"features": row, "probability": pred.probability, "label": pred.label, "threshold": pred.threshold,
               "top_positive": pos, "top_negative": neg, "global_findings": GLOBAL_SHAP_FINDINGS,
               "graph_facts": facts, "context": context}
    t0 = time.time()
    try:
        r = be.explain_prediction(llm_model, payload)
    except Exception as e:
        r = LLMResult(llm_model, error=str(e))
    explanation = None if (r.error or not (r.text or "").strip()) else r.text.strip()
    fallback = _fallback_explanation(pred.probability, pred.label, pred.threshold, pos, neg)

    out = {"ok": True, "probability": pred.probability, "label": pred.label, "threshold": pred.threshold,
           "contributions": pred.contributions, "base_value": pred.base_value, "explainer": pred.explainer,
           "figure": pred.figure, "notes": pred.notes, "actual": actual, "graph_facts": facts,
           "top_positive": pos, "top_negative": neg, "row": row,
           "explanation": explanation, "explanation_error": explanation is None, "fallback": fallback,
           "model": llm_model}
    turn_logger.log_turn({"session_id": session_id, "kind": "prediction", "context": context, "features": row,
                          "probability": pred.probability, "label": pred.label, "top_positive": pos, "top_negative": neg,
                          "graph_facts": facts, "actual": actual, "model": llm_model, "prompt": r.prompt,
                          "answer": explanation, "api_error": explanation is None,
                          "latency_s": round(r.latency_s or (time.time() - t0), 3),
                          "input_tokens": r.input_tokens, "output_tokens": r.output_tokens})
    return out


def _fallback_explanation(p, label, thr, pos, neg) -> str:
    """Plain reading of the SHAP numbers, shown when the LLM call fails (no invented facts)."""
    up = ", ".join(f"{f} (+{v:.3f})" for f, v in pos) or "none"
    dn = ", ".join(f"{f} ({v:.3f})" for f, v in neg) or "none"
    return (f"Model output: {p:.1%} podium probability, class '{label}' (threshold {thr:.2f}). "
            f"Features that raised it: {up}. Features that lowered it: {dn}. "
            f"These show what the model relies on; they do not show what causes a podium.")
