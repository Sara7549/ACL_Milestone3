"""Member 2 - QA set, part 1: retrieval (37 cases) + the Part 1 (intent/entity) check.

Run from f1_part4/ :   python qa_retrieval.py
Needs: Neo4j running + config.txt. The Part 1 check also needs the Ergast CSVs (F1_DATA_DIR or ./f1).
Outputs: qa_retrieval.csv (template/rows per case), qa_gold.json (gold rows from the correct template),
         qa_nlu.csv (does Part 1 return the expected intent and ids?).
Ids are looked up in YOUR graph by name, so nothing is hard-coded. Gold answers = what retrieve() returns.
"""
import csv
import json

import retrieval as R


def one(cypher, p):
    r = R._run(cypher, p)
    return {"id": r[0]["id"], "name": r[0]["name"]} if r else None


def D(surname):      # the driver with the most race results for that surname (avoids Jos vs Max Verstappen)
    return one("""MATCH (d:Driver)<-[:BY_DRIVER]-(r:Result) WHERE toLower(d.surname) = toLower($s)
                  RETURN d.driverId AS id, d.forename + ' ' + d.surname AS name, count(r) AS n
                  ORDER BY n DESC LIMIT 1""", {"s": surname})


def C(part):
    return one("""MATCH (c:Circuit) WHERE toLower(c.circuit_name) CONTAINS toLower($s)
                  RETURN c.circuitId AS id, c.circuit_name AS name ORDER BY c.circuitId LIMIT 1""", {"s": part})


def K(name):
    return one("""MATCH (k:Constructor) WHERE toLower(k.constructor_name) = toLower($s)
                  RETURN k.constructorId AS id, k.constructor_name AS name LIMIT 1""", {"s": name})


# (intent, question, entities, expected_template, expect_empty)
cases = [
 ("driver_season_career", "How many points did Hamilton score in 2019?", {"driver": D("Hamilton"), "year": 2019}, "driver_season_career", False),
 ("driver_season_career", "How many wins did Verstappen have in 2021?", {"driver": D("Verstappen"), "year": 2021}, "driver_season_career", False),
 ("driver_season_career", "How many podiums did Vettel have from 2010 to 2013?", {"driver": D("Vettel"), "year_from": 2010, "year_to": 2013}, "driver_season_career", False),
 ("driver_season_career", "What is Alonso's career record?", {"driver": D("Alonso")}, "driver_season_career", False),
 ("driver_circuit_record", "How many wins did Hamilton have at Monaco before 2020?", {"driver": D("Hamilton"), "circuit": C("Monaco"), "year_to": 2019}, "driver_circuit_record", False),
 ("driver_circuit_record", "What is Vettel's record at Monza?", {"driver": D("Vettel"), "circuit": C("Monza")}, "driver_circuit_record", False),
 ("driver_circuit_record", "How did Verstappen do at Spa-Francorchamps since 2018?", {"driver": D("Verstappen"), "circuit": C("Spa-Francorchamps"), "year_from": 2018}, "driver_circuit_record", False),
 ("driver_circuit_record", "Alonso's results at Silverstone until 2010?", {"driver": D("Alonso"), "circuit": C("Silverstone"), "year_to": 2010}, "driver_circuit_record", False),
 ("constructor_performance", "How did McLaren do from 2014 to 2021?", {"constructor": K("McLaren"), "year_from": 2014, "year_to": 2021}, "constructor_performance", False),
 ("constructor_performance", "How reliable was Ferrari in 2004?", {"constructor": K("Ferrari"), "year": 2004}, "constructor_performance", False),
 ("constructor_performance", "Red Bull's record from 2010 to 2013?", {"constructor": K("Red Bull"), "year_from": 2010, "year_to": 2013}, "constructor_performance", False),
 ("constructor_performance", "How many wins did Williams have up to 1990?", {"constructor": K("Williams"), "year_to": 1990}, "constructor_performance", False),
 ("head_to_head", "Hamilton vs Bottas?", {"driver": D("Hamilton"), "driver2": D("Bottas")}, "head_to_head", False),
 ("head_to_head", "Hamilton vs Rosberg?", {"driver": D("Hamilton"), "driver2": D("Rosberg")}, "head_to_head", False),
 ("head_to_head", "Verstappen vs Pérez in 2022?", {"driver": D("Verstappen"), "driver2": D("Pérez"), "year": 2022}, "head_to_head", False),
 ("head_to_head", "Alonso vs Hamilton in 2007?", {"driver": D("Alonso"), "driver2": D("Hamilton"), "year": 2007}, "head_to_head", False),
 ("race_circuit_facts", "Who was on the podium at Monaco in 2019?", {"circuit": C("Monaco"), "year": 2019}, "race_podium", False),
 ("race_circuit_facts", "List the German Grand Prix races.", {"gp": "German Grand Prix"}, "race_list", False),
 ("race_circuit_facts", "Who won at Silverstone in 2008?", {"circuit": C("Silverstone"), "year": 2008}, "race_podium", False),
 ("race_circuit_facts", "Italian Grand Prix 2018 podium?", {"gp": "Italian Grand Prix", "year": 2018}, "race_podium", False),
 ("qualifying_grid", "How many poles did Hamilton get?", {"driver": D("Hamilton")}, "driver_quali_summary", False),
 ("qualifying_grid", "Verstappen's poles and Q3 appearances?", {"driver": D("Verstappen")}, "driver_quali_summary", False),
 ("qualifying_grid", "Grid vs finish at Monaco 2019?", {"circuit": C("Monaco"), "year": 2019}, "race_grid_vs_finish", False),
 ("qualifying_grid", "Vettel's grid vs finish at Monza 2018?", {"driver": D("Vettel"), "circuit": C("Monza"), "year": 2018}, "race_grid_vs_finish", False),
 ("pit_stops", "Pit stops at Monaco 2019?", {"circuit": C("Monaco"), "year": 2019}, "pit_race", False),
 ("pit_stops", "Which team had the fastest pit stops in 2019?", {"year": 2019}, "pit_team", False),
 ("pit_stops", "How many pit stops did Hamilton make?", {"driver": D("Hamilton")}, "pit_driver", False),
 ("pit_stops", "Verstappen's pit stops?", {"driver": D("Verstappen")}, "pit_driver", False),
 ("season_history", "Who led the 2019 season?", {"year": 2019}, "season_table", False),
 ("season_history", "Who led the 2008 season?", {"year": 2008}, "season_table", False),
 ("season_history", "Who changed team between 2020 and 2021?", {"year_from": 2020, "year_to": 2021}, "season_team_changes", False),
 ("season_history", "Who drove for Ferrari in 2004?", {"constructor": K("Ferrari"), "year": 2004}, "season_team_drivers", False),
 # empty results: the graph has no data -> the app must skip the LLM
 ("driver_circuit_record", "Hamilton at Monaco in 1900?", {"driver": D("Hamilton"), "circuit": C("Monaco"), "year": 1900}, "driver_circuit_record", True),
 ("constructor_performance", "McLaren in 1900?", {"constructor": K("McLaren"), "year": 1900}, "constructor_performance", True),
 ("race_circuit_facts", "Monaco podium in 1900?", {"circuit": C("Monaco"), "year": 1900}, "race_podium", True),
 ("driver_season_career", "Hamilton in 1900?", {"driver": D("Hamilton"), "year": 1900}, "driver_season_career", True),
 # no template fits these entities
 ("head_to_head", "Hamilton head to head?", {"driver": D("Hamilton")}, "head_to_head:no_template", True),
]


def names(ent):
    return {k: v["name"] for k, v in ent.items() if isinstance(v, dict)}


def retrieval_check():
    out, gold, bad = [], [], 0
    for i, (intent, q, ent, exp_t, exp_empty) in enumerate(cases, 1):
        missing = [k for k, v in ent.items() if v is None]
        if missing:
            print(f"[{i:2d}] SKIPPED, not found in the graph: {missing}  ({q})")
            continue
        res = R.retrieve(intent, ent)
        ok = res.template == exp_t and (len(res.rows) == 0) == exp_empty
        bad += not ok
        out.append({"id": i, "intent": intent, "question": q, "expected_template": exp_t, "template": res.template,
                    "rows": len(res.rows), "expect_empty": exp_empty, "pass": ok,
                    "first_row": json.dumps(res.rows[:1], default=str, ensure_ascii=False)})
        gold.append({"id": i, "intent": intent, "question": q, "entities": ent, "template": res.template,
                     "scope_note": res.scope_note, "rows": res.rows[:5]})
        print(f"[{i:2d}] {'PASS' if ok else 'FAIL'}  {res.template:26s} rows={len(res.rows):3d}  {q}  {names(ent)}")
    with open("qa_retrieval.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)
    json.dump(gold, open("qa_gold.json", "w", encoding="utf-8"), indent=1, default=str, ensure_ascii=False)
    print(f"\nRetrieval: {len(out)} cases run, {bad} failed. Saved qa_retrieval.csv and qa_gold.json")


def same(want, got):
    return (got or {}).get("id") == want["id"] if isinstance(want, dict) else got == want


def part1_check():
    try:
        import nlu_adapter
        nlu_adapter.data_dir()
    except Exception as e:                                      # noqa: BLE001
        print(f"\nPart 1 check skipped ({type(e).__name__}: {e})")
        return
    rows = []
    for approach in ("rule", "embedding"):
        bad = 0
        for intent, q, ent, _t, _e in cases:
            if any(v is None for v in ent.values()):
                continue
            ir, ex = nlu_adapter.classify(q, approach), nlu_adapter.extract(q)
            wrong = [k for k, v in ent.items() if not same(v, ex.entities.get(k))]
            ok = ir.label == intent and not wrong
            bad += not ok
            rows.append({"approach": ir.approach, "asked_approach": approach, "question": q, "expected_intent": intent,
                         "got_intent": ir.label, "intent_ok": ir.label == intent, "wrong_or_missing_entities": ",".join(wrong),
                         "got_entities": json.dumps(ex.entities, default=str, ensure_ascii=False), "note": ir.note})
            if not ok:
                print(f"PART1 MISMATCH [{approach}] {q!r}\n    intent {ir.label} (expected {intent}); wrong/missing: {wrong}; got {ex.entities}")
        print(f"Part 1 [{approach}]: {bad} mismatches")
    with open("qa_nlu.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("Saved qa_nlu.csv")


if __name__ == "__main__":
    retrieval_check()
    part1_check()
