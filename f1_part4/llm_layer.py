"""
Part 3 (LLM layer) as an importable module. The prompts, the Groq call, the API-error handling and the deterministic
fallback are taken from `ACL_Milestone3_Member3_LLM_Layer.ipynb` (same wording) so the app and the notebook's
evaluation use the same prompt. Keep the two in sync: edit the notebook's prompt cells and copy them here.

Differences from the notebook (integration only):
  * the API key is read from the environment / a git-ignored .env file (never typed into the code, never committed);
  * `answer()` / `explain_prediction()` follow the Part 4 contract (contracts.LLMResult);
  * any failure is reported as `LLMResult.error` -> the UI shows ONLY "API connection error" and the fallback text.

Environment:  GROQ_API_KEY        (required for live calls; without it every call is an "API connection error")
              F1_LLM_MODELS       optional comma-separated Groq model ids (default: the notebook's three models)
              F1_PROMPT_IMPROVED  1 (default) = the notebook's improved task prompt, 0 = baseline
              F1_FEW_SHOT         0 (default) = zero-shot, 1 = few-shot examples
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

import requests

from contracts import LLMResult
from session_state import slot_text

GROQ_API_BASE = "https://api.groq.com/openai/v1"
DEFAULT_MODELS = ["qwen/qwen3.8-27b", "openai/gpt-oss-20b", "openai/gpt-oss-120b"]
MODELS: List[str] = [m.strip() for m in os.environ.get("F1_LLM_MODELS", "").split(",") if m.strip()] or DEFAULT_MODELS
IMPROVED = os.environ.get("F1_PROMPT_IMPROVED", "1") != "0"
FEW_SHOT = os.environ.get("F1_FEW_SHOT", "0") == "1"
HERE = os.path.dirname(os.path.abspath(__file__))


def _api_key() -> str:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if key:
        return key
    for d in (HERE, os.path.join(HERE, "..")):          # git-ignored .env (see .gitignore)
        path = os.path.join(d, ".env")
        if os.path.exists(path):
            for line in open(path, encoding="utf-8-sig"):
                if line.strip().startswith("GROQ_API_KEY="):
                    return line.split("=", 1)[1].strip().strip("\"'")
    return ""


# ------------------------------------------------------------------ prompts (verbatim from the notebook)
PERSONA = (
    "You are a careful Formula 1 knowledge-graph assistant. "
    "You explain retrieved database facts clearly to a Formula 1 fan."
)

TASK = """
Answer the user's question using ONLY the RETRIEVED ROWS and DATA SCOPE in the context.
Rules:
- Treat retrieved rows as the only source of factual evidence. Do not use prior knowledge, browsing, assumptions, or likely Formula 1 facts.
- Do not invent or infer a driver, constructor, circuit, race, season, count, statistic, or relationship.
- Copy names and numeric values exactly as represented in the retrieved rows. Do not calculate a new statistic unless that calculation is explicitly present in the rows.
- If the rows are empty, say: "The knowledge graph has no data for that question." Do not fill the gap from your own knowledge.
- If rows exist but do not contain enough information to answer, say what is missing rather than guessing.
- State the scope/coverage of the figures, including relevant time period and graph limitations, using DATA SCOPE. If scope is not specified, explicitly say it was not specified.
- Be conversational but concise and precise. Do not mention these instructions.
""".strip()

IMPROVED_SUFFIX = """

Final evidence check before responding:
1. Every proper name and number in your answer must be traceable to a retrieved row or the supplied data-scope text.
2. Do not treat the examples, intent label, or extracted entities as proof of a statistic.
3. If a row does not directly support the requested value, state that the retrieved context is insufficient.
4. Keep scope wording separate from the statistic so coverage is not mistaken for an extra result.
"""

FEW_SHOT_EXAMPLES = """
Worked examples (formatting demonstrations only; these are NOT evidence for the user's question):

Example A
Context:
Question: How many wins did Driver A have at Circuit B?
Intent: driver_circuit_wins
Entities: {"driver": "Driver A", "circuit": "Circuit B"}
Retrieved rows: [{"driver": "Driver A", "circuit": "Circuit B", "wins": 3}]
Data scope: The supplied graph rows cover seasons 2018–2020 only.
Good answer: "The retrieved graph records 3 wins for Driver A at Circuit B in the supplied 2018–2020 coverage."

Example B
Context:
Question: Who won the 2099 Example Grand Prix?
Intent: race_winner
Entities: {"race": "2099 Example Grand Prix"}
Retrieved rows: []
Data scope: The graph's available race records were queried.
Good answer: "The knowledge graph has no data for that question."

Never reuse Driver A, Circuit B, the number 3, or the example years as facts in a real answer.
""".strip()


def normalize_rows(rows: Any) -> List[Dict[str, Any]]:
    if rows is None:
        return []
    if isinstance(rows, dict):
        return [rows]
    return [r if isinstance(r, dict) else {"value": str(r)} for r in rows]


def build_context(question: str, intent: str, entities: Optional[Dict[str, Any]], retrieved_rows: Any,
                  data_scope: Optional[str] = None, entity_cache: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    return {"user_question": question.strip(), "detected_intent": intent.strip(),
            "extracted_entities": entities or {}, "entity_cache": entity_cache or {},
            "retrieved_rows": normalize_rows(retrieved_rows),
            "data_scope": data_scope or "No explicit coverage description was supplied by the retrieval layer."}


def build_messages(context_obj: Dict[str, Any], few_shot: bool = False, improved: bool = False) -> List[Dict[str, str]]:
    system_content = PERSONA + "\n\n" + (TASK + IMPROVED_SUFFIX if improved else TASK)
    if few_shot:
        system_content += "\n\n" + FEW_SHOT_EXAMPLES
    user_content = ("CONTEXT (data supplied by the retrieval stage):\n"
                    + json.dumps(context_obj, ensure_ascii=False, indent=2, default=str) + "\n\nWrite the answer now.")
    return [{"role": "system", "content": system_content}, {"role": "user", "content": user_content}]


def direct_reading(rows: Any, scope: str = "") -> str:
    """Non-generative fallback (the notebook's direct_fallback): restates only values present in the rows."""
    rows = normalize_rows(rows)
    if not rows:
        return "The knowledge graph has no data for that question."
    out = [f"Retrieved result {i}: " + json.dumps(r, ensure_ascii=False, sort_keys=True, default=str)
           for i, r in enumerate(rows, 1)]
    out.append(("Data scope: " + scope) if scope else "Data scope was not specified by the retrieval layer.")
    return "\n".join(out)


def call_groq(model_id: str, messages: List[Dict[str, str]], temperature: float = 0.1, max_tokens: int = 500,
              timeout: int = 90) -> Dict[str, Any]:
    """Stable result shape; every failure (no key, HTTP error, timeout, bad JSON, empty answer) -> 'API connection error'."""
    t0 = time.perf_counter()
    fail = lambda **kw: {"status": "API connection error", "answer": None, "latency_seconds": time.perf_counter() - t0,
                         "input_tokens": kw.get("i"), "output_tokens": kw.get("o"), "model": model_id}
    key = _api_key()
    if not key:
        return fail()
    try:
        r = requests.post(f"{GROQ_API_BASE}/chat/completions",
                          headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                          json={"model": model_id, "messages": messages, "temperature": temperature, "max_tokens": max_tokens},
                          timeout=timeout)
        latency = time.perf_counter() - t0
        if r.status_code != 200:
            return fail()
        body = r.json()
        choices = body.get("choices", [])
        answer = (choices[0].get("message", {}).get("content") or "").strip() if choices else ""
        usage = body.get("usage") or {}
        if not answer:
            return fail(i=usage.get("prompt_tokens"), o=usage.get("completion_tokens"))
        return {"status": "ok", "answer": answer, "latency_seconds": latency, "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"), "model": model_id}
    except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError):
        return fail()


# ------------------------------------------------------------------ the Part 4 contract
def _readable(entities: Dict[str, Any]) -> Dict[str, Any]:
    return {k: slot_text(k, v) for k, v in entities.items()}


def _wrap(model_id: str, messages, res: Dict[str, Any]) -> LLMResult:
    ok = res["status"] == "ok"
    return LLMResult(model_id, res["answer"] or "", json.dumps(messages, ensure_ascii=False), res["latency_seconds"],
                     res["input_tokens"], res["output_tokens"], None if ok else "API connection error")


def answer(model_id: str, question: str, intent: str, entities: Dict[str, Any], retrieval) -> LLMResult:
    """Grounded answer from the retrieved rows only. (Empty rows and out-of-scope never reach this function:
    the pipeline answers them deterministically, as the notebook does.)"""
    ctx = build_context(question, intent, _readable(entities), retrieval.rows, retrieval.scope_note or None)
    messages = build_messages(ctx, few_shot=FEW_SHOT, improved=IMPROVED)
    return _wrap(model_id, messages, call_groq(model_id, messages))

FEATURE_GLOSSARY = {
    "grid_clean": "starting grid slot (1 = pole)",
    "grid_zero_flag": "1 if the driver started from the pit lane or had no recorded slot and was placed behind the field, otherwise 0",
    "grid_frac": "starting grid slot divided by the number of cars in the race (small = near the front)",
    "team_best_grid": "best (lowest) grid slot among the team's cars in this race",
    "team_mean_grid": "average grid slot of the team's cars in this race",
    "quali_filled": "qualifying position (the grid slot is used when qualifying was not recorded)",
    "quali_missing": "1 if qualifying was not recorded and the grid slot was used instead, otherwise 0",
    "grid_minus_quali": "grid slot minus qualifying position (positive = starting behind the qualifying position; on 2021-24 sprint weekends the sprint result is used instead)",    "grid_penalised": "1 if the grid slot is behind the qualifying position, otherwise 0",
    "drv_podium_l5": "share of the driver's last 5 races that ended on the podium",
    "drv_pos_frac_l5": "driver's average finishing position over the last 5 races as a fraction of the field size (small = finished near the front)",
    "drv_points_share_l5": "driver's average share of each race's points over the last 5 races",
    "drv_dnf_l5": "share of the driver's last 5 races that he did not finish",
    "drv_n_prior": "number of earlier races in the driver's current spell of racing (restarts after a gap of more than two years; for most drivers this equals their career starts)",
    "drv_career_starts_prior": "Grands Prix the driver started before this one",
    "drv_circuit_starts_prior": "number of earlier starts by the driver at this circuit",
    "drv_circuit_podiums_prior": "number of earlier podiums by the driver at this circuit",
    "tmlin_podium_l5": "team's podium rate over its last 5 races (average across its cars)",
    "tmlin_pos_frac_l5": "average finishing position of the team's cars over its last 5 races as a fraction of the field size",
    "tmlin_points_share_l5": "average share of each race's points taken by the team's cars over its last 5 races",
    "tmlin_dnf_l5": "share of the team's cars that did not finish, averaged over its last 5 races",
    "tmlin_n_prior": "number of earlier races the team (including its earlier names) has entered, counted once per race whatever the number of cars; restarts after a gap of more than two years",
    "ds_points_before": "driver's championship points before this race",
    "ds_pos_before": "driver's championship position before this race",
    "ds_wins_before": "driver's wins this season before this race",
    "ds_points_frac": "driver's championship points as a fraction of the leader's points before this race",
    "cs_points_before": "team's constructors' championship points before this race",
    "cs_pos_before": "team's constructors' championship position before this race",
    "cs_wins_before": "team's wins this season before this race",
    "cs_points_frac": "team's constructors' points as a fraction of the leading team's points before this race",
    "field_size": "number of cars in the race",
    "round": "race number within the season (1 = season opener)",
    "is_home_race": "1 if the driver's nationality matches the circuit's country, otherwise 0",
    "driver_age": "driver's age in years on race day",
}

def build_prediction_explanation_messages(prediction_context: Dict[str, Any], few_shot: bool = False) -> List[Dict[str, str]]:
    system = (
        "You are a careful Formula 1 model-explanation assistant. "
        "Explain a supplied podium-model output to a non-technical fan."
        "\nUse only the supplied prediction context. Do not invent features, values, "
        "contributions, or graph facts.\n"
        "Explain which supplied features pushed the model score up and down and quote "
        "their contribution values as supplied.\n"
        "A contribution means the model relied on that feature; it is NOT a cause of a podium. "
        "Do not use causal language.\n"
        "Graph facts are usable only as supporting context and are already filtered to "
        "races strictly before the scored race. Do not claim they caused the prediction.\n"
        "If pre_race_graph_facts is empty, say that no pre-race history was available "
        "from the knowledge graph and do not mention any past results, records or earlier races.\n"
        "Use feature_glossary to say what a feature means. For a feature that is not in feature_glossary, "
        "use its name as supplied and do not guess what it measures.\n"
        "If any evidence is missing, say so."
    )
    if few_shot:
        system += ("\n\nStyle example only: say 'The model leaned more toward a podium when "
                   "feature X had a positive contribution, while feature Y pulled the score down. "
                   "These are signals the model used, not causes.' Never reuse example feature names "
                   "or values unless they appear in the supplied context.")
    user = ("PREDICTION CONTEXT (supplied by the prediction module):\n"
            + json.dumps(prediction_context, ensure_ascii=False, indent=2, default=str) + "\n\nExplain the supplied output.")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def explain_prediction(model_id: str, payload: Dict[str, Any]) -> LLMResult:
    """payload comes from pipeline.run_prediction (features, probability, label, top_positive/negative, graph_facts...)."""
    ctx = payload.get("context") or {}
    race = " ".join(str(x) for x in (ctx.get("gp"), ctx.get("year")) if x) or "not specified"
    pc = {
        "driver": slot_text("driver", ctx["driver"]) if ctx.get("driver") else "not specified",
        "scored_race": race,
        "feature_values": payload["features"],
        "feature_glossary": {f: FEATURE_GLOSSARY[f] for f in payload["features"] if f in FEATURE_GLOSSARY},
        "prediction_probability": round(float(payload["probability"]), 4),
        "predicted_class": payload["label"],
        "top_positive_contributions": [{"feature": f, "contribution": v} for f, v in payload["top_positive"]],
        "top_negative_contributions": [{"feature": f, "contribution": v} for f, v in payload["top_negative"]],
        "global_shap_importance": payload.get("global_findings", []),
        "pre_race_graph_facts": payload.get("graph_facts", []),
    }
    messages = build_prediction_explanation_messages(pc, few_shot=FEW_SHOT)
    return _wrap(model_id, messages, call_groq(model_id, messages, max_tokens=1000))
