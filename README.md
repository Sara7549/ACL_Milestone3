# ACL_Milestone3
# Formula 1 Assistant – Milestone 3
A Streamlit chat app that answers Formula 1 questions from a Neo4j knowledge graph and predicts podium finishes with the saved Milestone 1 model.
The graph and the podium model supply the facts. The language model only turns those facts into sentences.

```
user message
  -> Part 1  intent classification + entity extraction      (no LLM required)
  -> Part 4  session cache, follow-ups, clarification, refusal
  -> Part 2  fixed Cypher template -> graph rows            (the LLM never writes Cypher)
  -> Part 3  LLM writes the answer from the retrieved rows  (skipped if the graph has no data)

prediction request (chat prefill or manual features)
  -> Part 4  validate the 30 inputs
  -> Part 2  saved M1 model -> probability + live SHAP, plus pre-race graph facts
  -> Part 3  LLM explains the result from those facts only
```

## 1. Quick start

```bash
pip install -r requirements.txt
pip install pandas scikit-learn matplotlib sentence-transformers pytest   # Part 1 extras, if not already in requirements

export F1_DATA_DIR=<folder with the Ergast CSVs>     # default: ./f1 (git-ignored) or next to the app
export GROQ_API_KEY=...                              # or a git-ignored .env file containing GROQ_API_KEY=...
# Neo4j: config.txt with URI / USERNAME / PASSWORD (optional DATABASE), or env NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD / NEO4J_DATABASE
# Models: unzip m3_models.zip into ./models, or set F1_MODEL_DIR

streamlit run f1_part4/app.py                        # chat + prediction views
python -m pytest -q f1_part4/tests                   # 59 offline tests (LLM calls are stubbed)
python -m pytest tests                               # Part 1: 5 smoke tests on a tiny fake dataset
```

API keys never go in the repo: keep them in an environment variable or a git-ignored `.env` file. `config.txt` holds the local Neo4j connection settings.
Without an API key every model call is reported as "API connection error" and the answer falls back to a direct reading of the retrieved rows.
A sidebar warning lists any part that is still running as a placeholder (`demo_backend.py`).

### Environment variables

| Variable | Used by | Meaning |
|---|---|---|
| `F1_DATA_DIR` | Part 1 (`nlu_adapter.data_dir()`) | Folder with the Ergast CSVs used for entity matching |
| `GROQ_API_KEY` | Part 3 | Groq key for the LLM calls |
| `F1_LLM_MODELS`, `F1_PROMPT_IMPROVED`, `F1_FEW_SHOT` | Part 3 | Switch the models / prompt variant |
| `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`, `F1_CONFIG` | Part 2 retrieval | Graph connection (or `config.txt`) |
| `F1_MODEL_DIR` | Part 2 prediction | Folder with the saved model files |

## 2. How the parts fit together

| Part | Source | Role |
|---|---|---|
| 1 Intent + entities | `src/nlu/` via `nlu_adapter.py` | Real. Rule classifier; embedding classifier if `sentence-transformers` can load its model, otherwise the trace says the rule classifier was used |
| 2 Retrieval | `retrieval.py` | Real. 14 fixed Cypher templates over the Milestone 2 graph |
| 2 Prediction | `prediction.py` | Real. Loads the saved M1 model, live SHAP |
| 3 LLM layer | `llm_layer.py` (from `ACL_Milestone3_Member3_LLM_Layer.ipynb`) | Real. 3 Groq models. If the notebook prompts change, copy them into `llm_layer.py` |
| 4 Integration | `f1_part4/` | Session state, logging, Streamlit views, input validation |

`backends.py` loads the real module for each part when it exists and the `demo_backend.py` placeholder otherwise.

### Files

| File | Role |
|---|---|
| `src/nlu/intents.py` | The 10 intents, descriptions and example phrasings (shared with retrieval) |
| `src/nlu/rule_intent.py` | Rule-based classifier (weighted patterns + entity hints) and the shared lexical out-of-scope guard |
| `src/nlu/embed_intent.py` | Embedding-similarity classifier (min score + margin; abstains -> "rephrase") |
| `src/nlu/entities.py` | Gazetteer extractor, year ranges, ambiguity detection, `merge()` for the entity cache |
| `src/nlu/preprocess.py` | `Preprocessor.process(msg, Session)`: classify -> extract -> follow-up -> clarify |
| `data/intent_eval_set.json` | 62 labelled questions (6 per domain intent, 8 out-of-scope), worded differently from the examples |
| `nlu_adapter.py`, `hints.py` | Part 1 -> Part 4 contract (entities <-> slots, Part 1's "what is missing" questions); numeric hints for the prediction form |
| `retrieval.py` | Cypher templates, `retrieve()`, `actual_finish()`, `prerace_facts()` |
| `prediction.py` | `load_predictor()` -> `.predict(row)` with live SHAP |
| `llm_layer.py` | `answer()`, `explain_prediction()`, `direct_reading()`, `MODELS` |
| `session_state.py` | Entity cache, follow-up merge rules, pending clarification (with a queue for several unclear names), history, prefill |
| `pipeline.py` | `handle()` = one chat turn; `run_prediction()` = validate -> score -> facts -> explain -> log |
| `feature_spec.py` | Manual input: 30 fields (type, range, unit, help), cross-field checks, derived features |
| `turn_logger.py` | One JSON line per turn -> `logs/turns.jsonl` |
| `graph_view.py` | Subgraph drawing, node table, edge table, relationship statements |
| `ui_chat.py`, `ui_prediction.py`, `app.py` | Streamlit views |
| `contracts.py`, `backends.py`, `demo_backend.py` | Interfaces, loader, and placeholders |
| `global_shap_findings.py` | M1 global SHAP findings passed to the explanation prompt |

## 3. Part 1 – Intent classification and entity extraction

Two classifiers are built and compared on the labelled set; the better one is deployed.

```bash
python scripts/eval_intents.py --data-dir <folder with the Ergast CSVs> [--tune]
```

Outputs: `reports/intent_eval/confusion_{rule,embedding}.{png,csv}` and `predictions.csv` (for error analysis); accuracy is printed.

**Integration contract.** `process()` returns:
- `status`: `ok | clarify | rephrase | out_of_scope`
- `reply`: text to show for any non-ok status
- `intent`
- `entities`: merged and cached, with `.params()` for Cypher parameters and `.summary()` for the cache panel

Ids are Ergast ids and equal the Milestone 2 node ids.

**Slot dict passed to retrieval**

| Slot | Value |
|---|---|
| `driver`, `driver2`, `constructor`, `circuit` | `{"id": <Ergast id>, "name": str}` |
| `gp` | Grand Prix name (matched case-insensitively against `Race.name`) |
| `year`, `year_from`, `year_to` | ints ("before 2020" -> `year_to = 2019`) |

**Known Part 1 issue worked around in the adapter.** A message whose only entities are ambiguous names ("Compare Hamilton and Schumacher") is refused as out-of-scope, because `Entities.has_entity()` ignores `ambiguous`. The adapter counts ambiguous names as entities for the intent decision only. Suggested upstream fix: make `has_entity()` return True when `ambiguous` is non-empty.

## 4. Part 2 – Graph retrieval (`retrieval.py`)

Fixed, parameterised Cypher over the Milestone 2 schema, unchanged:

```
Result / Qualifying / PitStop -[:FOR_RACE]->   Race
Result / Qualifying / PitStop -[:BY_DRIVER]->  Driver
Result -[:FOR_CONSTRUCTOR]-> Constructor
Result -[:HAS_STATUS]->      Status
Race   -[:AT_CIRCUIT]->      Circuit
Race   -[:IN_SEASON]->       Season
```

Rules that apply to every template:
- The LLM never writes or chooses Cypher. The intent plus the entity slots select exactly one template, and every user value is a `$parameter`. No user text is concatenated into a query.
- Points are Grand Prix points only (no sprints). Finishing order uses `positionOrder` (`position` is missing for DNFs).
- `count()` and `sum()` return 0 instead of no rows, so templates with a `nonzero` column drop zero-only results. An empty `rows` list means "the graph has no data", and the app answers with a fixed message without calling the LLM.
- Each result carries its Cypher, parameters, a scope note for the prompt, and (for graph-shaped results) a subgraph for the UI.

### Intents and templates

| Intent (Part 1 name) | Template chosen | Needs | Hops / entities |
|---|---|---|---|
| `driver_season_career` | `driver_season_career` | driver | Result -> Driver, Race |
| `driver_circuit_record` | `driver_circuit_record` | driver + (circuit or gp) | multi-hop, multi-entity |
| `constructor_performance` | `constructor_performance` | constructor | Result -> Constructor, Race, Status |
| `head_to_head` | `head_to_head` | driver + driver2 | multi-hop, multi-entity (same-constructor shared races) |
| `race_circuit_facts` | `race_podium` (year given) / `race_list` | circuit or gp | Race -> Circuit |
| `qualifying_grid` | `race_grid_vs_finish` (race + year) / `driver_quali_summary` (driver only) | see left | Qualifying, Result |
| `pit_stops` | `pit_race` / `pit_driver` / `pit_team` | race + year, driver, or neither | PitStop -> Race, Driver |
| `season_history` | `season_table` (one year) / `season_team_drivers` (constructor + year) / `season_team_changes` (year range) | year or range | Result aggregates |

The other Part 1 intents (podium prediction and out-of-scope) do not go through `retrieve()`. If no template fits the entities supplied, `retrieve()` returns an empty result with the scope note "No retrieval template covers this combination of entities."

Notes on specific templates:
- Starts exclude the statuses "Did not qualify", "Did not prequalify" and "Withdrew".
- Reliability = classified entries / entries, where classified means status `Finished` or starting with `+` (lapped). The graph cannot separate breakdowns from crashes.
- There is no standings table: the season leader is the driver with the most summed Grand Prix points, which can differ from the official champion.
- Qualifying data exists from about 1994 onward and pit-stop data from about 2011 onward; the scope notes say so.
- Small deterministic summaries computed in Python (`_post_grid`, `_post_pit_race`, `_post_season_table`, `_post_changes`) are appended to the scope note so the LLM does not do arithmetic.

### Public interface

| Function | Returns |
|---|---|
| `retrieve(intent, entities)` | `RetrievalResult(template, cypher, params, rows, graph, scope_note)`; `graph=None` for non-graphical results |
| `actual_finish(context)` | The driver's real result in that race (grid, finish, points, status, constructor, `podium`), or `None` if the race is not in the graph or the driver did not race |
| `prerace_facts(context)` | List of `{name, text, cypher, params, rows}` built only from races strictly before the scored race (`r.date < $race_date`) |
| `REQUIRED_SLOTS` | Minimal fallback; Part 1's own missing-slot questions drive clarifications |
| `set_driver(driver)` | Inject a Neo4j driver (tests or shared connection) |

`prerace_facts` produces up to three facts: the driver's record at that circuit, the driver's last 5 races, and the constructor's classified-finish rate earlier that season (only with at least 4 entries). It returns an empty list when the driver or race cannot be located (manual mode, rookies, unknown race). The explanation then uses SHAP only, and the prompt must state that no graph history is available.

Smoke test every template against your database: `python retrieval.py`

## 5. Part 2 – Podium prediction (`prediction.py`)

Loads the saved Milestone 1 model and preprocessing from files (no retraining), scores one row of 34 features, and computes live local SHAP.
Interface: `load_predictor()` -> object with `.predict(row: dict) -> PredictionResult`.
`PredictionResult` holds the probability, label (`podium` / `not podium`), the tuned threshold, contributions sorted by absolute value, the base value, the explainer name, a figure (SHAP waterfall, bar-chart fallback) and notes.

### Model files

Created by the save cell at the end of the Milestone 1 notebook, then unzipped from `m3_models.zip`:

```
model_meta.json                features, thresholds, ranges, medians, versions, SHAP setup
shap_background.csv            200 training rows (same background as M1 Part 8)
podium_prep.py                 the Prep class; must be importable before joblib.load
rf_pipeline.joblib             Pipeline: Prep -> RandomForest
nn_model.keras + nn_prep.joblib   Keras network + its fitted Prep
feature_table.csv.gz           pre-computed feature rows (used by the smoke test and for lookups)
train_X_for_lime.csv.gz        training rows for LIME
```

Folder lookup order: `F1_MODEL_DIR`, then `./models` and `./m3_models` (next to the file, one level up, or in the working directory).
Keep library versions equal to `model_meta.json -> versions` (especially scikit-learn and TensorFlow). A version mismatch is reported in the result notes.

### Explainers

- RF: exact `shap.TreeExplainer` on the forest, probability scale.
- NN: `shap.Explainer(algorithm="permutation")` on P(podium) with an Independent masker over the saved background (identical to M1 Part 8).
- Each result checks SHAP additivity; an error above 0.02 is added to the notes.

The app always serves the saved random forest.

Smoke test on a real row of `feature_table.csv.gz`: `python prediction.py` (writes `smoke_shap.png`).

## 6. Part 3 – LLM layer (`llm_layer.py`)

The prompts, the Groq call, the API-error handling and the deterministic fallback come verbatim from `ACL_Milestone3_Member3_LLM_Layer.ipynb`, so the app and the notebook's evaluation use the same wording. **Keep the two in sync:** edit the notebook's prompt cells, then copy them into `llm_layer.py`. The module needs `requests`.

### Functions (Part 4 contract)

| Function | Role |
|---|---|
| `answer(model_id, question, intent, entities, retrieval)` | Grounded answer from the retrieved rows and the scope note only. Returns `contracts.LLMResult`. |
| `explain_prediction(model_id, payload)` | Explanation of a podium prediction. `payload` comes from `pipeline.run_prediction`. |
| `direct_reading(rows, scope)` | Non-generative fallback: restates only the values present in the rows, plus the data scope. |
| `MODELS` | Groq model ids offered in the UI. |

Empty results and out-of-scope questions never reach `answer()`. The pipeline answers them with fixed messages ("The knowledge graph has no data for that question."; the refusal).

### Prompts

**Answer prompt.** A persona plus a task block with these rules:
- Use only the retrieved rows and the data scope as evidence, with no prior knowledge.
- Copy names and numbers exactly, and do not compute new statistics.
- If the rows are empty or insufficient, say so instead of guessing.
- State the scope and coverage of the figures.

Two optional additions:
- `F1_PROMPT_IMPROVED` (default on) appends a final evidence check: every name and number must be traceable to a row or the scope text, and scope wording must stay separate from the statistic.
- `F1_FEW_SHOT` (default off) adds two formatting-only worked examples (a normal answer and an empty result) with a warning never to reuse their names or numbers.

**Explanation prompt.** The model receives a JSON context with the driver, the scored race, the feature values, the probability and predicted class, the top positive and negative SHAP contributions, the global SHAP importance from Milestone 1, and the pre-race graph facts. The rules:
- Do not invent features, values, contributions or graph facts.
- Quote the contribution values as supplied.
- A contribution means the model relied on that feature. It is not a cause of a podium, so use no causal language.
- Graph facts are supporting context only (already restricted to races strictly before the scored race) and are never presented as causes.
- If any evidence is missing, say so.

With `F1_FEW_SHOT=1` a style-only example sentence is added.

### Calls and error handling

`call_groq()` posts to the Groq OpenAI-compatible endpoint with temperature 0.1, a 90 s timeout and `max_tokens` 500 for answers and 1000 for explanations. Every failure (no key, non-200 response, timeout, bad JSON, empty answer) becomes the same result: `LLMResult.error = "API connection error"`. The UI then shows only that message plus the `direct_reading()` fallback (QA) or the probability and SHAP plot without text (prediction). Latency and input/output token counts are returned with every call and written to the turn log.

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | none | Required for live calls. Read from the environment, else from a git-ignored `.env` in the module folder or one level up. Never type it into code. |
| `F1_LLM_MODELS` | `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`, `openai/gpt-oss-120b` | Comma-separated Groq model ids |
| `F1_PROMPT_IMPROVED` | `1` | `1` = improved task prompt, `0` = baseline |
| `F1_FEW_SHOT` | `0` | `1` = add few-shot examples |

## 7. Part 4 – Session behaviour (brief 1.b)

- The cache holds the last entities. A new message **replaces only the slots it names**.
  - "And in 2020?" keeps driver/team and replaces the season.
  - "What about Norris?" replaces the driver and keeps the season.
  - "2021?" or "How many points did he score in 2019?" reuse the cached driver.
- A new single year clears a cached year range. A new circuit clears a cached GP, and vice versa.
- Head-to-head (two cached drivers) plus one new driver: the **second** driver is replaced.
- Follow-up shape: a cached intent exists, the message has no content words of its own (`n_content == 0` from Part 1's extractor) but names an entity or uses a pronoun. The **cached intent is kept without classifying**. If the classifier is merely unsure and the message is short with an entity or pronoun, the cached intent is kept too; otherwise the app asks the user to rephrase.
- Out of scope: a refusal, no retrieval trace, **cache untouched**.
- Ambiguous name ("Schumacher") or missing required entity: a clarification in the same thread. The next reply (number, name, or the missing value) resumes the original question. Nothing is guessed.
- Empty result: "The knowledge graph has no data for that question." No LLM call.
- The cache updates only after an in-domain turn.

## 8. Manual features (brief 4.a.2)

- 30 raw inputs; the 5 derived features (`grid_frac`, `quali_filled`, `quali_missing`, `grid_minus_quali`, `grid_penalised`) are computed with the Milestone 1 rules so they can never be inconsistent. Ranges are justified from the CSVs (docstring of `feature_spec.py`).
- Missing, non-numeric, non-integer, out-of-range or inconsistent values (for example podiums at a circuit greater than starts there) are refused with a message, and **no probability is returned**.
- Chat prefill fills only the values named in the message; the rest are defaults shown in gray.

### How the pre-race features are computed

Chat prefill takes the numbers named in the message. All other fields are fixed defaults (shown in gray) that the user should check; they are not looked up for the chosen race. Five features are derived from the inputs with the Milestone 1 rules.

## Graph schema and refused questions

The Milestone 2 graph schema is unchanged: no label or relationship was added, renamed or removed.

The assistant refuses questions unrelated to Formula 1, and Formula 1 questions the graph cannot answer, such as weather, tyres, salaries, personal lives and opinions ("who is the greatest"). A refusal shows no retrieval trace and leaves the entity cache untouched.

## 9. Logging (brief 3.b)

One JSON line per turn in `logs/turns.jsonl`:
`user_message, intent, entities, template, cypher, params, results` and, per model, `prompt, answer, model, latency_s, input_tokens, output_tokens`; plus cache before/after, intent source and approach.
Prediction events are logged with the features, probability, top contributions, graph facts and the explanation.

## 10. When each component is used

| Situation | Graph | Podium model | LLM | Result |
|---|---|---|---|---|
| Normal question | yes | no | yes | Answer written from the graph rows |
| Prediction with graph history | yes | yes | yes | Probability, SHAP plot, explanation with past results |
| Prediction with no graph history (rookie, manual mode) | no | yes | yes | Explanation from SHAP only; the prompt says no history is available |
| LLM call fails | yes (QA) | yes (prediction) | no | "API connection error" plus direct reading / probability and plot without text |
| Graph returns no rows | empty | no | no | Fixed "no data" message |
| Out of scope | no | no | no | Fixed refusal |
| Ambiguous or missing entity | no | no | no | Clarifying question |
| Invalid manual input | no | no | no | Validation error, no probability |

## 11. Saving the model from the Milestone 1 notebook

The models exist only inside the notebook session. To produce `m3_models.zip`:
1. Add the save cell at the very bottom of the notebook (including the feature-table lines between the explainer-data step and the Prep-class step).
2. Run the notebook top to bottom. After a kernel restart this means **Run All**, or **Save Version -> Save & Run All** to run it in the background.
3. Download `m3_models.zip` from the cell's link or the notebook's **Output** tab, and unzip it into `models/`.