"""Part 1 adapter and Part 3 llm_layer, offline (requests.post is stubbed)."""
import os, sys, json, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["F1_TURN_LOG"] = os.path.join(tempfile.mkdtemp(), "turns.jsonl")
import pytest

import nlu_adapter as na
import llm_layer as ll
from contracts import RetrievalResult
from hints import numeric_hints


# ---------------------------------------------------------------- Part 1 adapter
def test_extract_maps_entities_to_slots_with_graph_ids():
    r = na.extract("Who won the 2019 German Grand Prix?")
    assert r.entities == {"gp": "German Grand Prix", "year": 2019} and r.n_content > 0
    r = na.extract("How many wins did Lewis Hamilton have at Silverstone before 2020?")
    assert r.entities["driver"] == {"id": 1, "name": "Lewis Hamilton"}
    assert r.entities["circuit"]["name"] == "Silverstone Circuit" and r.entities["year_to"] == 2019
    assert "year" not in r.entities


def test_followup_shapes_have_no_content_words():
    assert na.extract("And in 2020?").n_content == 0
    assert na.extract("What about Norris?").n_content == 0
    assert na.extract("How many points did he score in 2019?").pronoun is True


def test_ambiguous_driver_candidates():
    r = na.extract("Schumacher")
    assert "driver" in r.ambiguous and len(r.ambiguous["driver"]) >= 2 and "driver" not in r.entities


def test_classify_returns_contract_object():
    r = na.classify("Predict Norris at the 2024 Miami Grand Prix")
    assert r.label == "podium_prediction" and r.confident and r.approach == "rule"
    assert na.classify("What is the weather in Cairo?").label == "out_of_scope"
    u = na.classify("tell me something about the season")
    assert u.label is None and not u.confident


def test_embedding_unavailable_falls_back_to_rule_visibly(monkeypatch):
    monkeypatch.setattr(na, "_classifier", lambda a: (_ for _ in ()).throw(RuntimeError("no model")) if a == "embedding" else na._classifiers["rule"])
    r = na.classify("How many podiums did Leclerc get in 2022?", "embedding")
    assert r.approach == "rule" and "embedding model unavailable" in r.note


def test_missing_check_uses_part1_rules():
    slots = {"gp": "German Grand Prix"}
    assert "Which year" in na.missing_check("race_circuit_facts", slots)
    assert na.missing_check("race_circuit_facts", {**slots, "year": 2019}) is None
    assert na.missing_check("head_to_head", {"driver": {"id": 1, "name": "Lewis Hamilton"}}) is not None


@pytest.mark.parametrize("msg,exp", [("Predict Norris from grid 3", {"grid": 3}), ("starting P5 and qualified 2nd", {"grid": 5, "quali_position": 2}),
                                     ("Predict Leclerc from pole", {"grid": 1}), ("round 12, age 24", {"round": 12, "driver_age": 24}),
                                     ("Predict Norris at the 2024 Miami Grand Prix", {})])
def test_numeric_hints(msg, exp):
    got = numeric_hints(msg)
    assert {k: got[k] for k in exp} == exp
    if not exp:
        assert got == {}          # the year 2024 must not be read as a grid slot


# ---------------------------------------------------------------- Part 3 llm_layer
class FakeResp:
    def __init__(self, status=200, body=None): self.status_code, self._b = status, body
    def json(self): return self._b


RET = RetrievalResult("t", "MATCH ...", {}, [{"driver": "Lewis Hamilton", "wins": 7}], None, "Races before 2020 in the graph.")
ENT = {"driver": {"id": 1, "name": "Lewis Hamilton"}, "year_to": 2019}


def test_answer_uses_notebook_prompt_and_returns_tokens(monkeypatch):
    seen = {}
    def post(url, headers, json, timeout):
        seen.update(json=json, auth=headers["Authorization"]); return FakeResp(200, {"choices": [{"message": {"content": "He won 7."}}], "usage": {"prompt_tokens": 11, "completion_tokens": 3}})
    monkeypatch.setattr(ll.requests, "post", post); monkeypatch.setenv("GROQ_API_KEY", "k")
    r = ll.answer("llama-3.3-70b-versatile", "How many wins?", "driver_circuit_record", ENT, RET)
    assert r.error is None and r.text == "He won 7." and (r.input_tokens, r.output_tokens) == (11, 3)
    user = seen["json"]["messages"][1]["content"]
    assert '"wins": 7' in user and "Lewis Hamilton" in user and "Races before 2020" in user and "Final evidence check" in seen["json"]["messages"][0]["content"]
    assert seen["auth"] == "Bearer k"


@pytest.mark.parametrize("resp", [FakeResp(500, {}), FakeResp(200, {"choices": []}), FakeResp(200, {"choices": [{"message": {"content": " "}}]})])
def test_any_bad_response_is_api_connection_error(monkeypatch, resp):
    monkeypatch.setattr(ll.requests, "post", lambda *a, **k: resp); monkeypatch.setenv("GROQ_API_KEY", "k")
    assert ll.answer("m", "q", "i", ENT, RET).error == "API connection error"


def test_network_exception_and_missing_key(monkeypatch):
    def boom(*a, **k): raise ll.requests.ConnectionError("x")
    monkeypatch.setattr(ll.requests, "post", boom); monkeypatch.setenv("GROQ_API_KEY", "k")
    assert ll.answer("m", "q", "i", ENT, RET).error == "API connection error"
    monkeypatch.delenv("GROQ_API_KEY", raising=False); monkeypatch.setattr(ll, "_api_key", lambda: "")
    monkeypatch.setattr(ll.requests, "post", lambda *a, **k: pytest.fail("must not call the network without a key"))
    assert ll.answer("m", "q", "i", ENT, RET).error == "API connection error"


def test_direct_reading_restates_only_row_values():
    t = ll.direct_reading([{"driver": "Lewis Hamilton", "wins": 7}], "scope text")
    assert "Lewis Hamilton" in t and '"wins": 7' in t and "scope text" in t and ll.direct_reading([]) == "The knowledge graph has no data for that question."


def test_explain_prediction_payload_matches_notebook_schema(monkeypatch):
    seen = {}
    def post(url, headers, json, timeout):
        seen["msgs"] = json["messages"]; return FakeResp(200, {"choices": [{"message": {"content": "ok"}}], "usage": {}})
    monkeypatch.setattr(ll.requests, "post", post); monkeypatch.setenv("GROQ_API_KEY", "k")
    payload = {"features": {"grid_clean": 3.0}, "probability": 0.7213, "label": "podium", "threshold": 0.39,
               "top_positive": [("grid_clean", 0.12)], "top_negative": [("drv_dnf_l5", -0.02)],
               "global_findings": ["grid matters most"], "graph_facts": ["fact"], "context": {"driver": {"id": 846, "name": "Lando Norris"}, "gp": "Miami Grand Prix", "year": 2024}}
    assert ll.explain_prediction("m", payload).text == "ok"
    ctx = json.loads(seen["msgs"][1]["content"].split("PREDICTION CONTEXT (supplied by the prediction module):\n")[1].split("\n\nExplain")[0])
    for k in ("driver", "scored_race", "feature_values", "prediction_probability", "predicted_class", "top_positive_contributions",
              "top_negative_contributions", "global_shap_importance", "pre_race_graph_facts"):
        assert k in ctx
    assert ctx["driver"] == "Lando Norris" and ctx["scored_race"] == "Miami Grand Prix 2024"
    assert ctx["top_positive_contributions"] == [{"feature": "grid_clean", "contribution": 0.12}]
