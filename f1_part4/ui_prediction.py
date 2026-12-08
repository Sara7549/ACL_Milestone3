"""Prediction view (brief section 5, prediction list items 1-3 and section 4.a)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import feature_spec as fs
from contracts import API_ERROR_TEXT
from pipeline import run_prediction
from session_state import SessionState, slot_text

GRAY = "#9aa0a6"


def _key(name: str) -> str:
    return f"in_{name}"


def _cast(f: fs.Field, v):
    return bool(v) if f.kind == "bool" else (int(round(v)) if f.kind == "int" else float(v))


def apply_prefill(state: SessionState) -> None:
    """Chat -> form: runs once, before the widgets exist in this run."""
    if state.prefill is None:
        return
    pf = state.prefill
    for f in fs.FIELDS:
        st.session_state[_key(f.name)] = _cast(f, pf["values"][f.name])
    st.session_state["pred_supplied"] = set(pf["supplied"])
    st.session_state["pred_baseline"] = dict(pf["baseline"])
    st.session_state["pred_context"] = pf["context"]
    st.session_state.pop("pred_result", None)
    state.prefill = None


def reset_form() -> None:
    for f in fs.FIELDS:
        st.session_state[_key(f.name)] = _cast(f, f.default)
    st.session_state["pred_supplied"] = set()
    st.session_state["pred_baseline"] = dict(fs.DEFAULTS)
    st.session_state.pop("pred_result", None)


def _init_widgets() -> None:
    for f in fs.FIELDS:
        st.session_state.setdefault(_key(f.name), _cast(f, f.default))
    st.session_state.setdefault("pred_supplied", set())
    st.session_state.setdefault("pred_baseline", dict(fs.DEFAULTS))
    st.session_state.setdefault("pred_context", {})


def _is_default(f: fs.Field) -> bool:
    """Gray = still the default AND not supplied by the chat message."""
    v = st.session_state.get(_key(f.name))
    base = st.session_state["pred_baseline"].get(f.name, f.default)
    return f.name not in st.session_state["pred_supplied"] and v is not None and abs(float(v) - base) < 1e-9


def _field_widget(f: fs.Field) -> None:
    rng = f"Valid range: {f.lo:g} to {f.hi:g}" + (f" {f.unit}" if f.unit and f.unit != "0-1" else "")
    if f.kind == "bool":
        st.checkbox(f.label, key=_key(f.name), help=f.help)
    elif f.kind == "int":
        st.number_input(f.label, key=_key(f.name), step=1, format="%d", help=f"{f.help}\n\n{rng}", placeholder="required")
    else:
        st.number_input(f.label, key=_key(f.name), step=float(f.step), format="%.2f" if f.step < 1 else "%.1f",
                        help=f"{f.help}\n\n{rng}", placeholder="required")


def local_plot(pred: dict):
    """Fallback local-explanation bar plot when the predictor did not return its own SHAP/LIME figure."""
    items = sorted(pred["contributions"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:10][::-1]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.barh([k for k, _ in items], [v for _, v in items], color=["#d62728" if v < 0 else "#1f77b4" for _, v in items])
    ax.axvline(0, color="#444", lw=0.8)
    ax.set_xlabel("contribution to podium probability (SHAP, probability scale)")
    ax.set_title(f"{pred['explainer']}: base {pred['base_value']:.2f} → {pred['probability']:.2f}", fontsize=9)
    fig.tight_layout()
    return fig


def prediction_view(state: SessionState, be, models) -> None:
    apply_prefill(state)
    _init_widgets()
    st.subheader("Podium prediction")
    st.caption("Scores one driver in one race with the saved Milestone 1 model, using only what is known after qualifying and "
               "before the race. The explanation describes what the model relies on, not what causes a podium.")
    if be.demo_parts and any("prediction" in p for p in be.demo_parts):
        st.warning(f"Using the placeholder predictor ({be.predictor.name}). It is replaced by the saved Milestone 1 model once prediction.py exists.")

    ctx = st.session_state["pred_context"]
    with st.container(border=True):
        c1, c2 = st.columns([3, 2])
        txt = c1.text_input("Race context (optional): driver, Grand Prix and year", key="ctx_text",
                            placeholder="e.g. Norris 2024 Miami Grand Prix",
                            help="Used to look up the actual finish and pre-race facts from the graph. It does not change the features.")
        if txt:
            ex = be.extract(txt)
            ctx = {k: v for k, v in ex.entities.items() if k in ("driver", "constructor", "circuit", "gp", "year")}
            if ex.ambiguous:
                c1.warning("That name matches more than one " + ", ".join(ex.ambiguous) + "; please use the full name.")
            st.session_state["pred_context"] = ctx
        if ctx:
            c2.markdown("**Scoring context**  \n" + "  \n".join(f"{k}: {slot_text(k, v)}" for k, v in ctx.items()))
        else:
            c2.caption("No race context: no actual finish or graph facts will be shown.")

    if st.session_state["pred_supplied"]:
        st.success(f"{len(st.session_state['pred_supplied'])} field(s) were filled from your chat message. "
                   "Values in gray are defaults you did not supply: check or edit them, then press Predict.")
    else:
        st.info("Values in gray are defaults. Edit any value (it turns black), then press Predict.")

    css = "".join(f".st-key-{_key(f.name)} input{{color:{GRAY} !important;}}" for f in fs.FIELDS if f.kind != "bool" and _is_default(f))
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

    for group in fs.GROUPS:
        with st.expander(group, expanded=group in ("Grid & qualifying", "Race context")):
            fields = [f for f in fs.FIELDS if f.group == group]
            cols = st.columns(3)
            for i, f in enumerate(fields):
                with cols[i % 3]:
                    _field_widget(f)

    b1, b2, _ = st.columns([1, 1.5, 4])
    go = b1.button("Predict", type="primary")
    b2.button("Reset to defaults", on_click=reset_form, width="stretch")
    llm_model = st.selectbox("Language model for the explanation", models, index=0)

    if go:
        values = {f.name: st.session_state.get(_key(f.name)) for f in fs.FIELDS}
        with st.spinner("Scoring and explaining..."):
            out = run_prediction(values, st.session_state["pred_context"], be, llm_model, state.session_id)
        st.session_state["pred_result"] = out

    out = st.session_state.get("pred_result")
    if not out:
        return
    if not out["ok"]:
        st.error("The input was refused and no probability was returned:")
        for e in out["errors"]:
            st.markdown(f"- {e}")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Podium probability", f"{out['probability']:.1%}")
    m2.metric("Predicted class", out["label"].capitalize(), help=f"Threshold {out['threshold']:.2f} (selected in Milestone 1)")
    m3.metric("Threshold", f"{out['threshold']:.2f}")
    a = out["actual"]
    m4.metric("Actual finish", (f"P{a['finish_position']}" + (" (podium)" if a["podium"] else " (no podium)")) if a else "not known",
              help="Shown only when the race is in the knowledge graph. It is never a model input.")
    left, right = st.columns(2)
    with left:
        st.markdown(f"**Local explanation ({out['explainer']})**")
        st.pyplot(out["figure"] if out["figure"] is not None else local_plot(out), clear_figure=True)
        if out["top_positive"] or out["top_negative"]:
            st.caption("Up: " + (", ".join(f"{f} (+{v:.3f})" for f, v in out["top_positive"]) or "none")
                       + "  |  Down: " + (", ".join(f"{f} ({v:.3f})" for f, v in out["top_negative"]) or "none"))
    with right:
        st.markdown(f"**Explanation** (`{out['model']}`)")
        if out["explanation_error"]:
            st.error(API_ERROR_TEXT)
            st.caption("Direct reading of the model output:")
            st.write(out["fallback"])
        else:
            st.write(out["explanation"])
    with st.expander("Pre-race facts from the knowledge graph (before the race date)"):
        if out["graph_facts"]:
            for fct in out["graph_facts"]:
                st.markdown(f"- {fct}")
        else:
            st.caption("No graph facts: give a driver, Grand Prix and year above.")
    with st.expander("Feature row sent to the model (34 features)"):
        st.dataframe(pd.DataFrame({"value": out["row"]}), width="stretch")
    for n in out["notes"]:
        st.caption(n)
