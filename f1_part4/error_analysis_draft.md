# Error analysis (draft: review every item by hand)


## Query / template stage (qa_retrieval.csv)

37 cases, 0 failed.

## Intent and entity stage (qa_nlu.csv)

**embedding**: 37 questions, intent errors 8, entity errors 12
- INTENT "What is Alonso's career record?": got , expected driver_season_career
- INTENT 'Verstappen vs Pérez in 2022?': got , expected head_to_head
- INTENT 'Alonso vs Hamilton in 2007?': got , expected head_to_head
- INTENT 'Who was on the podium at Monaco in 2019?': got driver_circuit_record, expected race_circuit_facts
- INTENT 'Who won at Silverstone in 2008?': got driver_circuit_record, expected race_circuit_facts
- INTENT 'Who drove for Ferrari in 2004?': got , expected season_history
- INTENT 'Monaco podium in 1900?': got driver_circuit_record, expected race_circuit_facts
- INTENT 'Hamilton in 1900?': got , expected driver_season_career
- ENTITY 'How many wins did Hamilton have at Monaco before 2020?': wrong/missing driver
- ENTITY 'Hamilton vs Bottas?': wrong/missing driver,driver2
- ENTITY 'Hamilton vs Rosberg?': wrong/missing driver,driver2
- ENTITY 'How many poles did Hamilton get?': wrong/missing driver
- ENTITY "Verstappen's poles and Q3 appearances?": wrong/missing driver
- ENTITY 'How many pit stops did Hamilton make?': wrong/missing driver
- ENTITY "Verstappen's pit stops?": wrong/missing driver
- ENTITY 'Hamilton at Monaco in 1900?': wrong/missing driver,year
- ENTITY 'McLaren in 1900?': wrong/missing year
- ENTITY 'Monaco podium in 1900?': wrong/missing year
- ENTITY 'Hamilton in 1900?': wrong/missing driver,year
- ENTITY 'Hamilton head to head?': wrong/missing driver
**rule**: 37 questions, intent errors 2, entity errors 12
- INTENT 'Grid vs finish at Monaco 2019?': got head_to_head, expected qualifying_grid
- INTENT "Vettel's grid vs finish at Monza 2018?": got driver_circuit_record, expected qualifying_grid
- ENTITY 'How many wins did Hamilton have at Monaco before 2020?': wrong/missing driver
- ENTITY 'Hamilton vs Bottas?': wrong/missing driver,driver2
- ENTITY 'Hamilton vs Rosberg?': wrong/missing driver,driver2
- ENTITY 'How many poles did Hamilton get?': wrong/missing driver
- ENTITY "Verstappen's poles and Q3 appearances?": wrong/missing driver
- ENTITY 'How many pit stops did Hamilton make?': wrong/missing driver
- ENTITY "Verstappen's pit stops?": wrong/missing driver
- ENTITY 'Hamilton at Monaco in 1900?': wrong/missing driver,year
- ENTITY 'McLaren in 1900?': wrong/missing year
- ENTITY 'Monaco podium in 1900?': wrong/missing year
- ENTITY 'Hamilton in 1900?': wrong/missing driver,year
- ENTITY 'Hamilton head to head?': wrong/missing driver

## Pipeline / session stage (qa_pipeline.csv)

26 turns, 2 unexpected.
- [missing entity, then reply] 'Bottas': got clarification (expected answer): 'Compare Valtteri Bottas with which other driver?'
- [out of scope 1] 'Who won the 2022 World Cup?': got clarification (expected refusal): 'Which Grand Prix (and year) or circuit do you mean?'
LLM API errors during these turns: 3

## Turn log (logs/turns.jsonl)

52 logged events. By kind: {'answer': 26, 'clarification': 16, 'refusal': 6, 'no_data': 2, 'prediction_redirect': 2}
LLM answers that fell back to the direct reading (API connection error): 3
Prediction explanations without text (API error): 0
Answers containing numbers that are not in the retrieved rows (possible misread/hallucination; dates and percentages also show up here): 3
- 'What about Norris?' [qwen/qwen3.8-27b]: [1.0]
- 'What about Norris?' [qwen/qwen3.8-27b]: [1.0]
- '2012?' [qwen/qwen3.8-27b]: [1.0]

## Explanation cases (explanation_cases.json)

- predicted_podium: P=0.8294 -> podium, graph facts 3, flags {'causal_words': ['caused']}
- predicted_non_podium: P=0.0001 -> not podium, graph facts 2, flags {'causal_words': ['caused']}
- borderline: P=0.3489 -> podium, graph facts 3, flags {'causal_words': ['resulted in']}
- no_graph_history: P=0.0003 -> not podium, graph facts 0, flags {'causal_words': ['because', 'caused'], 'history_words_to_check': ['past ', 'earlier', 'history', 'record']}
- random_1: P=0.2164 -> not podium, graph facts 2, flags {'causal_words': ['caused']}
- random_2: P=0.157 -> not podium, graph facts 2, flags {'causal_words': []}
- random_3: P=0.0867 -> not podium, graph facts 3, flags {'causal_words': ['caused']}
