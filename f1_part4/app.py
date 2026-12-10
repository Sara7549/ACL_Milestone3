"""
Formula 1 Graph-RAG assistant - Streamlit entry point (Part 4: session state + integration).
Run:  streamlit run app.py
Keys: environment variables or a git-ignored .env / config file read by llm_layer.py (never committed).
"""
import os

import streamlit as st

from backends import load_backends
from session_state import SessionState
from ui_chat import chat_view, render_cache_panel
from ui_prediction import prediction_view

st.set_page_config(page_title="F1 Graph-RAG Assistant", page_icon=":racing_car:", layout="wide")


@st.cache_resource
def get_backends(approach: str):
    return load_backends(approach)


if "state" not in st.session_state:
    st.session_state["state"] = SessionState()
state: SessionState = st.session_state["state"]

# A chat turn may ask for the prediction view; apply it BEFORE the radio widget is created.
if state.goto_view:
    st.session_state["view"] = state.goto_view
    state.goto_view = None

with st.sidebar:
    st.title("F1 Assistant")
    view = st.radio("View", ["Chat", "Prediction"], key="view", horizontal=True)
    _all = ["rule", "embedding"]
    approach = st.selectbox("Intent classifier", _all,
                            index=_all.index(os.environ.get("F1_INTENT_APPROACH", "rule")) if os.environ.get("F1_INTENT_APPROACH", "rule") in _all else 0,
                            help="The deployed approach is chosen in Part 1's evaluation. Both can be tried here; "
                                 "if the embedding model cannot be loaded the rule classifier is used and the trace says so.")
    be = get_backends(approach)
    models = be.models
    default_b = 1 if len(models) > 1 else 0
    st.markdown("**Compare two language models**")
    m1 = st.selectbox("Model A", models, index=0, key="model_a")
    m2 = st.selectbox("Model B", models, index=default_b, key="model_b")
    if m1 == m2:
        st.caption("Pick two different models to compare; the same model will be shown twice.")
    st.divider()
    render_cache_panel(state)
    if st.button("New conversation"):
        state.reset()
        for k in ("pred_result", "pred_supplied", "pred_context", "pred_baseline"):
            st.session_state.pop(k, None)
        st.rerun()
    if be.demo_parts:
        st.warning("Placeholder modules in use: " + ", ".join(be.demo_parts))

if view == "Chat":
    chat_view(state, be, [m1, m2])
else:
    prediction_view(state, be, models)
