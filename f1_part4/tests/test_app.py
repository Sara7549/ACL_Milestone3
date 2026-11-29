"""Streamlit AppTest smoke tests: the two views render and the chat -> prediction hand-off works."""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["F1_TURN_LOG"] = os.path.join(tempfile.mkdtemp(), "turns.jsonl")
from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


def new():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_chat_followup_and_cache_panel():
    at = new()
    at.chat_input[0].set_value("How many points did Hamilton score in 2019?").run()
    assert not at.exception, at.exception
    at.chat_input[0].set_value("And in 2020?").run()
    assert not at.exception, at.exception
    st_ = at.session_state["state"]
    assert st_.cache["year"] == 2020 and st_.cache["driver"]["name"] == "Lewis Hamilton"
    assert any("Lewis Hamilton" in str(df.value) for df in at.dataframe)


def test_chat_to_prediction_prefill_and_validation():
    at = new()
    at.chat_input[0].set_value("Predict Norris at the 2024 Miami Grand Prix starting from grid 3").run()
    assert not at.exception, at.exception
    assert at.radio(key="view").value == "Prediction"
    assert at.number_input(key="in_grid_clean").value == 3
    [b for b in at.button if b.label == "Predict"][0].click().run()
    assert not at.exception, at.exception
    assert any("%" in m.value for m in at.metric)
    at.number_input(key="in_grid_clean").set_value(99).run()
    [b for b in at.button if b.label == "Predict"][0].click().run()
    assert at.error and any("refused" in e.value for e in at.error)
    assert not any("%" in m.value for m in at.metric)       # no probability when refused
