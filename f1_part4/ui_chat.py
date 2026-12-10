"""Chat view (brief section 5, chat list items 1-5)."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

import graph_view
from contracts import API_ERROR_TEXT, SLOT_LABELS
from pipeline import handle
from session_state import SessionState, slot_text
from f1_loader import show_loader

def render_cache_panel(state: SessionState) -> None:
    """Entity cache: visible so a follow-up is traceable (brief 1.b / 5.5)."""
    st.markdown("**Entity cache**")
    rows = state.cache_view()
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.caption("Empty. Ask a question and the entities found are kept here for follow-ups.")
    st.caption(f"Cached intent: `{state.last_intent or '-'}`")
    if state.pending:
        st.info(f"Waiting for your answer: {state.pending.question.splitlines()[0]}")


def _entity_chips(trace) -> str:
    out = []
    for slot, val in trace["entities"].items():
        tag = "from cache" if slot in trace["reused"] else "from this message"
        out.append(f"- **{SLOT_LABELS.get(slot, slot)}**: {slot_text(slot, val)}  _({tag})_")
    return "\n".join(out) or "_none_"


def render_trace(trace, key: str) -> None:
    with st.expander("Retrieval trace", expanded=False):
        src = {"classifier": "classified from this message", "cache": "kept from the previous turn (follow-up)",
               "clarification": "resumed after your clarification"}.get(trace["intent_source"], trace["intent_source"])
        sc = f", score {trace['score']:.2f}" if trace.get("score") is not None else ""
        st.markdown(f"**Intent:** `{trace['intent']}` ({src}; approach: {trace['approach']}{sc})")
        st.markdown("**Entities**\n" + _entity_chips(trace))
        if trace.get("scope_note"):
            st.caption(f"Scope: {trace['scope_note']}")
        g = trace.get("graph")
        if g is not None:
            st.markdown("**Retrieved subgraph**")
            st.pyplot(graph_view.draw_subgraph(g), clear_figure=True)
            t1, t2, t3 = st.tabs(["Node table", "Edge table", "Relationship statements"])
            t1.dataframe(graph_view.node_table(g), hide_index=True, width="stretch")
            t2.dataframe(graph_view.edge_table(g), hide_index=True, width="stretch")
            t3.code("\n".join(graph_view.relationship_statements(g)), language="text")
        else:
            st.markdown("**Result (not graphical, value only)**")
        st.markdown(f"**Cypher template:** `{trace['template']}`")
        st.code(trace["cypher"], language="cypher")
        st.markdown("**Parameters**")
        st.json(trace["params"])
        st.markdown("**Raw results**")
        st.dataframe(pd.DataFrame(trace["rows"]), hide_index=True, width="stretch")
        with st.popover("Raw JSON"):
            st.code(json.dumps(trace["rows"], indent=2, default=str), language="json")


def render_answers(answers) -> None:
    cols = st.columns(len(answers)) if answers else []
    for col, a in zip(cols, answers):
        with col:
            st.markdown(f"**Model:** `{a.model}`")
            if a.api_error:
                st.error(API_ERROR_TEXT)
                st.caption("Direct reading of the retrieved results:")
            st.write(a.text)
            if not a.api_error and a.latency_s:
                tk = f" · {a.input_tokens} in / {a.output_tokens} out tokens" if a.input_tokens is not None else ""
                st.caption(f"{a.latency_s:.2f}s{tk}")


def render_history(state: SessionState) -> None:
    for i, m in enumerate(state.history):
        if m["role"] == "user":
            with st.chat_message("user"):
                st.write(m["content"])
            continue
        with st.chat_message("assistant"):
            kind = m["kind"]
            if kind == "clarification":
                st.markdown(":grey[Clarifying question]")
            if m["content"]:
                st.write(m["content"])
            if m["answers"]:
                from pipeline import ModelAnswer
                render_answers([ModelAnswer(**a) for a in m["answers"]])
            if m["trace"] is not None:          # refusals and clarifications have no trace
                render_trace(m["trace"], key=f"t{i}")


def chat_view(state: SessionState, be, models) -> None:
    st.subheader("Ask about Formula 1")
    st.caption("Answers come only from the Formula 1 knowledge graph. Ask a follow-up like “And in 2020?” or "
               "“What about Norris?” and watch the entity cache in the sidebar.")
    if not state.history:
        st.info("Try: “How many points did Hamilton score in 2019?”, “Who won the 2019 German Grand Prix?”, "
                "“Predict Norris at the 2024 Miami Grand Prix”.")
    render_history(state)
    # msg = st.chat_input("Ask a Formula 1 question")
    # if msg:
    #     loader = show_loader("Retrieving from the knowledge graph...")
    #     handle(msg, state, be, models)
    #     loader.empty()
    #     st.rerun()
    msg = st.chat_input("Ask a Formula 1 question")
    if msg:
        with st.chat_message("user"):
            st.write(msg)
        loader = show_loader("Retrieving from the knowledge graph...")
        handle(msg, state, be, models)
        loader.empty()
        st.rerun()
