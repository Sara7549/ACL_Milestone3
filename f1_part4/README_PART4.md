# Part 4 – Session state and integration (Milestone 3)

Connects the four stages into one Streamlit app: session cache + follow-ups, clarification turns, refusal,
log + retrieval trace, chat view, prediction view, and validation of the manual feature input.

## Run
```
pip install -r f1_part4/requirements.txt
export F1_DATA_DIR=<folder with the Ergast CSVs>     # default: ./f1 (git-ignored) or next to the app
export GROQ_API_KEY=...                              # or a git-ignored .env file containing GROQ_API_KEY=...
streamlit run f1_part4/app.py                        # chat + prediction views
python -m pytest -q f1_part4/tests                   # 59 offline tests (LLM calls are stubbed)
```
Keys never go in the repo (`.env`, `config.txt`, `logs/turns.jsonl` are git-ignored). Without a key every model call is
reported as "API connection error" and the answer falls back to a direct reading of the retrieved rows.

## What is wired to what
| Part | Source | Status in the app |
|---|---|---|
| 1 Intent + entities | `src/nlu/` through `nlu_adapter.py` | **real** (rule classifier; embedding classifier if `sentence-transformers` can load the model, otherwise the trace says the rule classifier was used) |
| 3 LLM layer | `llm_layer.py`, taken from `ACL_Milestone3_Member3_LLM_Layer.ipynb` (same prompts / Groq call / fallback) | **real** (3 Groq models; `F1_PROMPT_IMPROVED`, `F1_FEW_SHOT`, `F1_LLM_MODELS` switch the prompt variant / models). If the notebook prompts change, copy them into `llm_layer.py`. |
| 2 Retrieval | `retrieval.py` (not in the repo yet) | **placeholder** `demo_backend.py`: pandas implementations of 3 intents (`driver_season_career`, `driver_circuit_record`, `race_circuit_facts` with a Race/Result/Driver subgraph). Other intents answer "no retrieval template yet". |
| 2 Prediction | `prediction.py` (not in the repo yet) | **placeholder** heuristic predictor, clearly labelled in the UI |
A sidebar warning lists whatever is still a placeholder.

## Files (mine)
| File | Role |
|---|---|
| `session_state.py` | entity cache, follow-up merge rules, pending clarification (with a queue for several unclear names), history, prefill |
| `pipeline.py` | `handle()` = one chat turn; `run_prediction()` = validate -> score -> facts -> explain -> log |
| `nlu_adapter.py`, `hints.py` | Part 1 -> Part 4 contract (Entities <-> slots, Part 1's own "what is missing" questions); numeric hints for the prediction form |
| `feature_spec.py` | manual input: 30 fields (type, range, unit, help), cross-field checks, derived features |
| `turn_logger.py` | one JSON line per turn -> `logs/turns.jsonl` |
| `graph_view.py` | subgraph drawing, node table, edge table, relationship statements |
| `ui_chat.py`, `ui_prediction.py`, `app.py` | Streamlit views |
| `contracts.py`, `backends.py` | interfaces + loader (real module if present, demo otherwise) |
| `global_shap_findings.py` | M1 global SHAP findings passed to the explanation prompt |

## What Part 2 still has to provide
| Module | Names | Notes |
|---|---|---|
| `retrieval.py` | `retrieve(intent, entities) -> RetrievalResult`, `actual_finish(context)`, `prerace_facts(context)`, optional `REQUIRED_SLOTS` | `entities` is the slot dict below (Ergast ids = graph ids). `graph=None` for non-graphical results. `prerace_facts` must use only races strictly before the scored race. Intent names are Part 1's (`src/nlu/intents.py`). |
| `prediction.py` | `load_predictor()` -> object with `.predict(row: dict of the 34 features) -> PredictionResult` | Loads the saved M1 model + preprocessing and computes SHAP/LIME live; `PredictionResult.figure` is shown beside the LLM explanation. The M1 notebook does not save the model to a file yet. |

Slot dict passed to retrieval: `driver`, `driver2`, `constructor`, `circuit` = `{"id": <Ergast id>, "name": str}`;
`gp` = Grand Prix name; `year`, `year_from`, `year_to` = ints ("before 2020" -> `year_to = 2019`).

## Known Part 1 issue worked around in the adapter
A message whose only entities are ambiguous names ("Compare Hamilton and Schumacher") is refused as out-of-scope by Part 1's
classifiers (`Entities.has_entity()` ignores `ambiguous`). The adapter counts ambiguous names as entities for the intent decision only.
Suggested upstream fix: make `has_entity()` return True when `ambiguous` is non-empty.

## Session behaviour (brief 1.b)
* Cache holds the last entities; a new message **replaces only the slots it names**.
  “And in 2020?” keeps driver/team and replaces the season; “What about Norris?” replaces the driver and keeps the season;
  “2021?” / “How many points did he score in 2019?” reuse the cached driver.
* A new single year clears a cached year range; a new circuit clears a cached GP (and vice versa).
* Head-to-head (two cached drivers) + one new driver → the **second** driver is replaced.
* Follow-up shape = a cached intent exists and the message has no content words of its own (`n_content == 0`, from Part 1's
  extractor) but names an entity or uses a pronoun -> the **cached intent is kept without classifying**. If the classifier is
  merely unsure and the message is short with an entity/pronoun, the cached intent is kept too; otherwise it asks to rephrase.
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
