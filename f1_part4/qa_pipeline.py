"""Member 2 - QA set, part 2: the whole chat pipeline (follow-ups, ambiguity, refusals, empty results, prediction redirect).

Run from f1_part4/ :   python qa_pipeline.py
Needs: Neo4j running, the Ergast CSVs found by Part 1, and an LLM (otherwise answers show the direct reading).
Each turn is also written to logs/turns.jsonl by the app's own logger (used for the error analysis).
Output: qa_pipeline.csv
"""
import csv

import pipeline
from backends import load_backends
from session_state import SessionState

be = load_backends()
print("placeholders still in use:", be.demo_parts)
models = [be.models[0]]

# scenario -> [(message, set of acceptable result kinds)]
ANSWERISH = {"answer", "no_data"}
scenarios = {
    "plain question": [("How many points did Hamilton score in 2019?", {"answer"})],
    "follow-up: new year": [("How many points did Hamilton score in 2019?", {"answer"}), ("And in 2020?", {"answer"})],
    "follow-up: new driver": [("How many wins did Hamilton have in 2019?", {"answer"}), ("What about Norris?", {"answer"})],
    "follow-up: ambiguous new driver": [("How many wins did Hamilton have in 2019?", {"answer"}), ("What about Verstappen?", {"clarification"})],   
    "follow-up: bare year": [("How many podiums did Vettel have in 2013?", {"answer"}), ("2012?", {"answer"})],
    "head to head + new driver": [("Lewis Hamilton vs Valtteri Bottas?", {"answer"}), ("What about Nico Rosberg?", {"answer"})],
    "head to head, ambiguous surname": [("Hamilton vs Bottas?", {"clarification"})],    "ambiguous name": [("How many wins did Schumacher have in 2004?", {"clarification"}), ("1", ANSWERISH)],
    "ambiguous in comparison": [("Compare Hamilton and Schumacher", {"clarification"})],
    "missing entity": [("Compare Hamilton", {"clarification"})],
    "missing entity, then reply": [("Compare Vettel", {"clarification"}), ("Bottas", {"answer"})],
    "out of scope 1": [("Who won the 2022 World Cup?", {"refusal"})],
    "out of scope 2": [("Tell me a joke", {"refusal"})],
    "out of scope 3": [("What is the weather like at Monaco?", {"refusal"})],
    "cache kept after refusal": [("How many points did Hamilton score in 2019?", {"answer"}), ("Tell me a joke", {"refusal"}), ("And in 2020?", {"answer"})],
    "empty result": [("How many wins did Vettel have in 1960?", {"no_data"})],
    "prediction redirect": [("Predict Norris at the 2024 Miami Grand Prix", {"prediction_redirect", "clarification"})],
}

rows, bad = [], 0
for name, turns in scenarios.items():
    print("\n==", name)
    st = SessionState()
    for n, (msg, expected) in enumerate(turns, 1):
        r = pipeline.handle(msg, st, be, models)
        ok = r.kind in expected
        bad += not ok
        shown = r.text or (r.answers[0].text if r.answers else "")
        api_err = bool(r.answers and r.answers[0].api_error)
        intent = (r.trace or {}).get("intent", "")
        print(f"  {'PASS' if ok else 'FAIL'} [{r.kind:20s}] {msg!r}  -> {shown[:110]!r}")
        rows.append({"scenario": name, "turn": n, "message": msg, "kind": r.kind, "expected": "|".join(sorted(expected)),
                     "pass": ok, "intent": intent, "llm_api_error": api_err, "reply": shown.replace("\n", " ")[:300],
                     "cache_after": dict(st.cache)})

with open("qa_pipeline.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print(f"\nPipeline: {len(rows)} turns, {bad} unexpected. Saved qa_pipeline.csv")
