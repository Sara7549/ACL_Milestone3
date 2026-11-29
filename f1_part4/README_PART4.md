# Part 4 – Session state and integration (Milestone 3)

Connects the four stages into one Streamlit app: session cache + follow-ups, clarification turns, refusal,
log + retrieval trace, chat view, prediction view, and validation of the manual feature input.

## Run
```
pip install -r requirements.txt
streamlit run app.py          # chat + prediction views
pytest -q tests               # 38 tests (pipeline, follow-ups, validation, UI smoke tests)
```
Keys never go in the repo: put them in environment variables or a git-ignored `.env` / `config.txt`
(append `.gitignore.part4` to your `.gitignore`). Neo4j credentials: `config.txt` as in Milestone 2.
Until teammates' modules exist the app uses `demo_backend.py` (pandas on the CSVs; set `F1_DATA_DIR` if the CSVs are elsewhere).
A sidebar warning lists which parts are still placeholders.

## Files (mine)
| File | Role |
|---|---|
| `session_state.py` | entity cache, follow-up merge rules, pending clarification, history, prefill |
| `pipeline.py` | `handle()` = one chat turn; `run_prediction()` = validate → score → facts → explain → log |
| `feature_spec.py` | manual input: 30 fields (type, range, unit, help), cross-field checks, derived features |
| `turn_logger.py` | one JSON line per turn → `logs/turns.jsonl` |
| `graph_view.py` | subgraph drawing, node table, edge table, relationship statements |
| `ui_chat.py`, `ui_prediction.py`, `app.py` | Streamlit views |
| `contracts.py`, `backends.py` | interfaces to Parts 1–3 + loader (real module if present, demo otherwise) |
| `global_shap_findings.py` | M1 global SHAP findings passed to the explanation prompt |

## What teammates must provide (the contract)
| Module | Names | Notes |
|---|---|---|
| `intent_classifier.py` (P1) | `classify(message, approach) -> IntentResult` | `confident=False`/`label=None` when below min score or margin, **never** OOS by similarity alone. Labels include `out_of_scope` and `podium_prediction`. |
| `entity_extractor.py` (P1) | `extract(message) -> ExtractionResult` | Entities **of this message only** (no cache). Slots: `driver, driver2, constructor, circuit, gp, year, year_from, year_to`; driver/constructor/circuit = `{"id","name"}`. More than one match → `ambiguous[slot] = [candidates]`. Optional `numeric` hints (`grid, quali_position, round, driver_age`). |
| `retrieval.py` (P2) | `REQUIRED_SLOTS`, `retrieve(intent, entities) -> RetrievalResult`, `actual_finish(context)`, `prerace_facts(context)` | `REQUIRED_SLOTS[intent]` e.g. `["driver","year|year_range"]`. `graph=None` for non-graphical results. `prerace_facts` must only use races strictly before the scored race. |
| `llm_layer.py` (P3) | `MODELS`, `answer(model_id, question, intent, entities, retrieval) -> LLMResult`, `explain_prediction(model_id, payload) -> LLMResult`, optional `direct_reading(rows)` | Set `LLMResult.error` on any failure; the UI then shows only “API connection error” plus the direct reading of the rows. |
| `prediction.py` (P2) | `load_predictor()` → object with `.predict(row: dict of 34 features) -> PredictionResult` | Loads the saved M1 model + preprocessing; computes SHAP/LIME live. `PredictionResult.figure` (matplotlib) is shown beside the LLM explanation. |

## Session behaviour (brief 1.b)
* Cache holds the last entities; a new message **replaces only the slots it names**.
  “And in 2020?” keeps driver/team and replaces the season; “What about Norris?” replaces the driver and keeps the season;
  “2021?” / “How many points did he score in 2019?” reuse the cached driver.
* A new single year clears a cached year range; a new circuit clears a cached GP (and vice versa).
* Head-to-head (two cached drivers) + one new driver → the **second** driver is replaced.
* Classifier unsure + follow-up shape (cached intent, entities found, “and/what about/he/she…”) → **cached intent is kept**.
  Unsure and not a follow-up → asks to rephrase.
* Out-of-scope → refusal, no retrieval trace, **cache untouched**.
* Ambiguous name (“Schumacher”) or missing required entity → clarification in the same thread; the next reply (number, name,
  or the missing value) resumes the original question. Nothing is guessed.
* Empty result → “The knowledge graph has no data for that question.” (no LLM call).
* Cache updates only after an in-domain turn.

## Manual features (brief 4.a.2)
30 raw inputs; the 5 derived features (`grid_frac, quali_filled, quali_missing, grid_minus_quali, grid_penalised`) are computed
with the Milestone 1 rules so they can never be inconsistent. Ranges are justified from the CSVs (docstring of `feature_spec.py`).
Missing, non-numeric, non-integer, out-of-range, or inconsistent values (e.g. podiums at a circuit > starts there) are refused with a
message and **no probability is returned**. Chat prefill fills only values named in the message; the rest are defaults shown in gray.

## Log fields (brief 3.b)
`user_message, intent, entities, template, cypher, params, results` and, per model, `prompt, answer, model, latency_s, input_tokens,
output_tokens`; plus cache before/after, intent source and approach. Prediction events are logged with features, probability,
top contributions, graph facts and the explanation.
