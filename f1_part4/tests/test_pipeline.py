"""Integration tests for Part 4 using the DEMO backend (pandas on the M2 CSVs). Run: pytest -q"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["F1_TURN_LOG"] = os.path.join(tempfile.mkdtemp(), "turns.jsonl")
import json
import pytest
import turn_logger
turn_logger.LOG_PATH = os.environ["F1_TURN_LOG"]

import demo_backend
from backends import load_backends
from contracts import OUT_OF_SCOPE_TEXT, NO_DATA_TEXT
from pipeline import handle, run_prediction
from session_state import SessionState, merge_entities
import feature_spec as fs

MODELS = ["demo-model-a", "demo-model-b"]
DRV = lambda i, n: {"id": i, "name": n}


@pytest.fixture(scope="module")
def be():
    """Real Part 1 NLU (src/nlu) + demo retrieval/predictor; the LLM is stubbed so tests never touch the network."""
    b = load_backends()
    assert not any("Part 1" in p for p in b.demo_parts), b.demo_parts
    b.answer, b.models, b.explain_prediction, b.direct_reading = (
        demo_backend.answer, demo_backend.MODELS, demo_backend.explain_prediction, demo_backend.direct_reading)
    return b


@pytest.fixture
def st():
    return SessionState()


def say(msg, st, be, models=MODELS):
    return handle(msg, st, be, models)


# ----------------------------------------------------------------- merge rules (brief 1.b)
def test_merge_replaces_only_named_slot():
    cache = {"driver": DRV(1, "Lewis Hamilton"), "year": 2019}
    m = merge_entities(cache, {"year": 2020})
    assert m.entities["driver"]["id"] == 1 and m.entities["year"] == 2020
    m = merge_entities(cache, {"driver": DRV(846, "Lando Norris")})
    assert m.entities["driver"]["id"] == 846 and m.entities["year"] == 2019


def test_new_year_clears_cached_range_and_new_circuit_clears_gp():
    m = merge_entities({"driver": DRV(1, "x"), "year_from": 2014, "year_to": 2021}, {"year": 2020})
    assert "year_from" not in m.entities and m.entities["year"] == 2020
    m = merge_entities({"gp": "Italian Grand Prix"}, {"circuit": {"id": 9, "name": "Silverstone"}})
    assert "gp" not in m.entities


def test_head_to_head_single_driver_replaces_second():
    cache = {"driver": DRV(1, "Hamilton"), "driver2": DRV(822, "Bottas")}
    m = merge_entities(cache, {"driver": DRV(846, "Norris")})
    assert m.entities["driver"]["id"] == 1 and m.entities["driver2"]["id"] == 846


# ----------------------------------------------------------------- conversation flow
def test_followup_keeps_driver_replaces_season(st, be):
    r = say("How many points did Hamilton score in 2019?", st, be)
    assert r.kind == "answer" and r.trace["entities"]["year"] == 2019
    r = say("And in 2020?", st, be)                       # no new intent -> cached intent
    assert r.kind == "answer"
    assert r.trace["intent"] == "driver_season_career" and r.trace["intent_source"] == "cache"
    assert r.trace["entities"]["driver"]["name"] == "Lewis Hamilton" and r.trace["entities"]["year"] == 2020
    assert r.trace["reused"] == ["driver"] and r.trace["new"] == ["year"]


def test_followup_replaces_driver_keeps_season(st, be):
    say("How many points did Hamilton score in 2019?", st, be)
    r = say("What about Norris?", st, be)
    assert r.trace["entities"]["driver"]["name"] == "Lando Norris" and r.trace["entities"]["year"] == 2019


def test_bare_year_and_pronoun_reuse_driver(st, be):
    say("How many points did Hamilton score in 2019?", st, be)
    assert say("2021?", st, be).trace["entities"]["driver"]["name"] == "Lewis Hamilton"
    r = say("How many points did he score in 2018?", st, be)
    assert r.trace["entities"]["driver"]["name"] == "Lewis Hamilton" and r.trace["entities"]["year"] == 2018


def test_out_of_scope_refused_without_trace_and_cache_kept(st, be):
    say("How many points did Hamilton score in 2019?", st, be)
    before = dict(st.cache)
    r = say("What is the weather in Cairo?", st, be)
    assert r.kind == "refusal" and r.text == OUT_OF_SCOPE_TEXT and r.trace is None
    assert st.cache == before                              # out-of-domain does not clear the cache
    assert say("And in 2020?", st, be).trace["entities"]["driver"]["name"] == "Lewis Hamilton"


def test_ambiguous_driver_is_asked_then_resolved(st, be):
    r = say("How many points did Schumacher score in 2004?", st, be)
    assert r.kind == "clarification" and "1." in r.text and st.pending is not None
    assert st.cache == {}                                  # nothing guessed
    r = say("1", st, be)
    assert r.kind == "answer" and "Schumacher" in r.trace["entities"]["driver"]["name"]
    assert st.pending is None and r.trace["entities"]["year"] == 2004


def test_ambiguous_resolved_by_name(st, be):
    say("How many points did Schumacher score in 2004?", st, be)
    r = say("Michael", st, be)
    assert r.kind == "answer" and r.trace["entities"]["driver"]["name"] == "Michael Schumacher"


def test_missing_entity_is_asked_and_answer_fills_slot(st, be):
    r = say("Who won the German Grand Prix?", st, be)                  # Part 1's own question wording
    assert r.kind == "clarification" and "year" in r.text.lower() and st.pending is not None
    r = say("2019", st, be)
    assert r.kind == "answer" and r.trace["entities"]["year"] == 2019 and r.trace["entities"]["gp"] == "German Grand Prix"
    assert st.pending is None


def test_unclear_message_asks_to_rephrase(st, be):
    r = say("tell me something about the season", st, be)
    assert r.kind == "clarification" and "rephrase" in r.text.lower() and r.trace is None


def test_empty_result_says_no_data_and_skips_llm(st, be):
    r = say("How many points did Lewis Hamilton score in 1955?", st, be)
    assert r.kind == "no_data" and r.text == NO_DATA_TEXT and r.answers == []
    assert r.trace["rows"] == []


def test_api_failure_shows_error_flag_and_fallback_reading(st, be):
    r = say("How many points did Hamilton score in 2019?", st, be, ["demo-model-a", "demo-fail"])
    ok, bad = r.answers
    assert not ok.api_error and bad.api_error
    assert "points" in bad.text and "Lewis Hamilton" in bad.text     # direct reading of the rows
    assert bad.model == "demo-fail"


def test_follow_up_shape_keeps_cached_intent_even_if_entity_hints_disagree(st, be):
    say("Who won the 2019 German Grand Prix?", st, be)
    r = say("What about 2018?", st, be)
    assert r.trace["intent"] == "race_circuit_facts" and r.trace["intent_source"] == "cache"
    assert r.trace["entities"]["gp"] == "German Grand Prix" and r.trace["entities"]["year"] == 2018


def test_second_driver_ambiguity_is_never_dropped(st, be):
    r = say("Compare Lewis Hamilton and Schumacher", st, be)
    assert r.kind == "clarification" and "Schumacher" in r.text and st.pending.slot == "driver2"


def test_two_ambiguous_names_are_asked_one_after_the_other(st, be):
    r = say("Compare Hamilton and Schumacher", st, be)              # both names unclear (and not refused as out-of-scope)
    assert r.kind == "clarification" and "Hamilton" in r.text and st.pending.queue
    r = say("Lewis Hamilton", st, be)
    assert r.kind == "clarification" and "Schumacher" in r.text
    r = say("Michael", st, be)
    assert st.pending is None
    assert r.kind == "error" and "head_to_head" in r.text            # no demo template for it: Part 2 will provide one
    ents = [json.loads(l) for l in open(turn_logger.LOG_PATH)][-1]["entities"]
    assert ents["driver"]["name"] == "Lewis Hamilton" and ents["driver2"]["name"] == "Michael Schumacher"


def test_graphical_result_carries_subgraph(st, be):
    r = say("Who won the 2019 German Grand Prix?", st, be)
    assert r.trace["graph"] is not None and len(r.trace["graph"].nodes) == 7 and len(r.trace["graph"].edges) == 6
    r2 = say("How many points did Hamilton score in 2019?", st, be)
    assert r2.trace["graph"] is None                       # a number: just the value


def test_prediction_intent_prefills_and_switches_view(st, be):
    r = say("Predict Norris at the 2024 Miami Grand Prix starting from grid 3", st, be)
    assert r.kind == "prediction_redirect" and st.goto_view == "Prediction"
    assert st.prefill["context"]["driver"]["name"] == "Lando Norris" and st.prefill["values"]["grid_clean"] == 3
    assert "grid_clean" in st.prefill["supplied"] and "drv_podium_l5" not in st.prefill["supplied"]


def test_prediction_needs_a_driver(st, be):
    r = say("Predict a podium for the 2024 Miami Grand Prix", st, be)
    assert r.kind == "clarification" and "driver" in r.text.lower()


def test_every_turn_is_logged_with_required_fields(st, be):
    say("How many points did Hamilton score in 2019?", st, be)
    last = [json.loads(l) for l in open(turn_logger.LOG_PATH)][-1]
    for k in ("user_message", "intent", "entities", "template", "cypher", "params", "results", "models"):
        assert k in last
    m = last["models"][0]
    for k in ("model", "prompt", "answer", "latency_s", "input_tokens", "output_tokens"):
        assert k in m


# ----------------------------------------------------------------- manual input validation (brief 4.a.2)
def good():
    return dict(fs.DEFAULTS)


def test_defaults_are_valid_and_expand_to_the_34_model_features():
    clean, errs = fs.validate(good())
    assert errs == []
    row = fs.to_model_row(clean)
    assert list(row) == fs.MODEL_FEATURES and len(row) == 34
    assert row["grid_frac"] == row["grid_clean"] / row["field_size"] and row["quali_missing"] == 0


@pytest.mark.parametrize("name,val", [("grid_clean", 99), ("round", 0), ("round", 30), ("driver_age", 12), ("drv_dnf_l5", 1.5),
                                      ("ds_points_before", -1), ("field_size", 3), ("drv_n_prior", 6)])
def test_out_of_range_refused(name, val):
    v = good(); v[name] = val
    clean, errs = fs.validate(v)
    assert errs and any("outside the valid range" in e for e in errs)


@pytest.mark.parametrize("name", ["grid_clean", "driver_age", "cs_pos_before"])
def test_missing_value_refused(name):
    for blank in (None, "", float("nan"), "abc"):
        v = good(); v[name] = blank
        assert fs.validate(v)[1]


def test_whole_number_and_consistency_rules():
    v = good(); v["grid_clean"] = 3.5
    assert any("whole number" in e for e in fs.validate(v)[1])
    v = good(); v["drv_circuit_podiums_prior"] = 5; v["drv_circuit_starts_prior"] = 2
    assert any("Podiums at this circuit" in e for e in fs.validate(v)[1])
    v = good(); v["round"] = 3; v["ds_wins_before"] = 5
    assert any("cannot exceed the races already run" in e for e in fs.validate(v)[1])
    v = good(); v["grid_clean"] = 22; v["field_size"] = 20
    assert any("larger than the cars on the grid" in e for e in fs.validate(v)[1])
    v = good(); v["grid_zero_flag"] = 1; v["grid_clean"] = 10; v["field_size"] = 20
    assert any("at the back" in e for e in fs.validate(v)[1])
    v = good(); v["ds_pos_before"] = 1; v["ds_points_before"] = 100; v["ds_points_frac"] = 0.5
    assert any("leader" in e for e in fs.validate(v)[1])


def test_invalid_form_returns_no_probability(be):
    v = good(); v["grid_clean"] = 99
    out = run_prediction(v, {}, be, "demo-model-a")
    assert out["ok"] is False and "probability" not in out and out["errors"]


def test_valid_form_returns_probability_class_and_explanation(be):
    ctx = {"driver": DRV(846, "Lando Norris"), "gp": "Australian Grand Prix", "year": 2019}
    out = run_prediction(good(), ctx, be, "demo-model-a")
    assert out["ok"] and 0 <= out["probability"] <= 1 and out["label"] in ("podium", "not podium")
    assert out["explanation"] and out["top_positive"] is not None
    bad = run_prediction(good(), ctx, be, "demo-fail")
    assert bad["explanation"] is None and bad["explanation_error"] and "do not show what causes" in bad["fallback"]


@pytest.mark.parametrize("grid", [1, 2, 8, 20])
def test_chat_prefill_is_never_refused_by_its_own_cross_checks(grid):
    pf = fs.prefill_from_chat({}, {"grid": grid})
    clean, errs = fs.validate(pf["values"])
    assert errs == [], errs
    assert pf["supplied"] == ["grid_clean"] and pf["values"]["quali_position"] == min(grid, pf["values"]["field_size"])
