# Milestone 3 – Part 1: intent classification + entity extraction

```
pip install pandas scikit-learn matplotlib sentence-transformers pytest
python -m pytest tests                                   # 5 smoke tests on a tiny fake dataset
python scripts/eval_intents.py --data-dir <folder with the Ergast CSVs> [--tune]
```
Outputs: `reports/intent_eval/confusion_{rule,embedding}.{png,csv}`, `predictions.csv` (for error analysis), accuracy printed.

| File | Content |
|---|---|
| `src/nlu/intents.py` | the 10 intents + descriptions + building examples (share with the retrieval owner) |
| `src/nlu/rule_intent.py` | rule-based classifier (weighted patterns + entity hints) and the shared lexical OOS guard |
| `src/nlu/embed_intent.py` | embedding-similarity classifier (min score + margin, abstain -> "rephrase") |
| `src/nlu/entities.py` | gazetteer extractor, year ranges, ambiguity, `merge()` for the entity cache |
| `src/nlu/preprocess.py` | `Preprocessor.process(msg, Session)`: classify -> extract -> follow-up -> clarify |
| `data/intent_eval_set.json` | 62 labelled questions (6 per domain intent, 8 OOS), worded differently from the examples |

Integration contract: `process()` returns `status` in `ok | clarify | rephrase | out_of_scope`, `reply` (text to show for non-ok),
`intent`, `entities` (merged, cached) with `.params()` for Cypher parameters and `.summary()` for the cache panel.
Ids are Ergast ids; map them to the Milestone 2 node properties.
