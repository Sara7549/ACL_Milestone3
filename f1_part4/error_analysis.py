"""Member 2 - error analysis helper: groups what went wrong by stage and writes error_analysis_draft.md.

Run from f1_part4/ after qa_retrieval.py, qa_pipeline.py and some app use:   python error_analysis.py
Reads (whatever exists): qa_retrieval.csv, qa_nlu.csv, qa_pipeline.csv, explanation_cases.json, logs/turns.jsonl
Stages: intent | entity | query (template/rows) | pipeline (session behaviour) | LLM (API error) |
        misread/hallucination (numbers in the answer that are not in the retrieved rows: a HEURISTIC, review by hand).
"""
import csv
import json
import os
import re
from collections import Counter

out = ["# Error analysis (draft: review every item by hand)\n"]


def rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8"))) if os.path.exists(path) else None


def section(title):
    out.append(f"\n## {title}\n")


def add(line):
    out.append(line)


# ---- query stage
q = rows("qa_retrieval.csv")
section("Query / template stage (qa_retrieval.csv)")
if q is None:
    add("not run")
else:
    fails = [r for r in q if r["pass"] != "True"]
    add(f"{len(q)} cases, {len(fails)} failed.")
    for r in fails:
        add(f"- {r['question']!r}: template {r['template']} (expected {r['expected_template']}), rows={r['rows']} (expect_empty={r['expect_empty']})")

# ---- Part 1
n = rows("qa_nlu.csv")
section("Intent and entity stage (qa_nlu.csv)")
if n is None:
    add("not run")
else:
    for ap in sorted({r["asked_approach"] for r in n}):
        sub = [r for r in n if r["asked_approach"] == ap]
        bad_i = [r for r in sub if r["intent_ok"] != "True"]
        bad_e = [r for r in sub if r["wrong_or_missing_entities"]]
        add(f"**{ap}**: {len(sub)} questions, intent errors {len(bad_i)}, entity errors {len(bad_e)}")
        for r in bad_i:
            add(f"- INTENT {r['question']!r}: got {r['got_intent']}, expected {r['expected_intent']}")
        for r in bad_e:
            add(f"- ENTITY {r['question']!r}: wrong/missing {r['wrong_or_missing_entities']}")

# ---- pipeline
p = rows("qa_pipeline.csv")
section("Pipeline / session stage (qa_pipeline.csv)")
if p is None:
    add("not run")
else:
    fails = [r for r in p if r["pass"] != "True"]
    add(f"{len(p)} turns, {len(fails)} unexpected.")
    for r in fails:
        add(f"- [{r['scenario']}] {r['message']!r}: got {r['kind']} (expected {r['expected']}): {r['reply'][:100]!r}")
    add(f"LLM API errors during these turns: {sum(1 for r in p if r['llm_api_error'] == 'True')}")

# ---- log
section("Turn log (logs/turns.jsonl)")
log = next((x for x in ("logs/turns.jsonl", "../logs/turns.jsonl") if os.path.exists(x)), None)
if log is None:
    add("log not found")
else:
    turns = [json.loads(line) for line in open(log, encoding="utf-8") if line.strip()]
    add(f"{len(turns)} logged events. By kind: {dict(Counter(t.get('kind') for t in turns))}")
    api = [(t, m) for t in turns for m in (t.get("models") or []) if m.get("api_error")]
    add(f"LLM answers that fell back to the direct reading (API connection error): {len(api)}")
    pred_err = [t for t in turns if t.get("kind") == "prediction" and t.get("api_error")]
    add(f"Prediction explanations without text (API error): {len(pred_err)}")

    def nums(text):
        text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
        return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]

    sus = []
    for t in turns:
        if t.get("kind") != "answer":
            continue
        hay = nums(json.dumps([t.get("results"), t.get("params"), t.get("entities")], default=str))
        exact, ints = {round(h, 1) for h in hay}, {round(h) for h in hay}
        for m in t.get("models") or []:
            if m.get("api_error"):
                continue
            odd = [x for x in nums(m.get("answer", "")) if round(x, 1) not in exact and not (x == int(x) and int(x) in ints)]
            if odd:
                sus.append((t.get("user_message"), m.get("model"), odd))
    add(f"Answers containing numbers that are not in the retrieved rows (possible misread/hallucination; dates and percentages also show up here): {len(sus)}")
    for msg, mod, odd in sus[:25]:
        add(f"- {msg!r} [{mod}]: {odd}")

# ---- explanations
e = os.path.exists("explanation_cases.json") and json.load(open("explanation_cases.json", encoding="utf-8"))
section("Explanation cases (explanation_cases.json)")
if not e:
    add("not run")
else:
    for c in e:
        add(f"- {c['case']}: P={c['probability']} -> {c['label']}, graph facts {c['graph_facts']}, flags {c['flags']}")

open("error_analysis_draft.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
print("\nSaved error_analysis_draft.md")
