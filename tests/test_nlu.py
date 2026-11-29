"""Smoke tests on a tiny fake Ergast dataset: python -m pytest tests"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd, pytest
from nlu import EntityExtractor, RuleIntentClassifier, Preprocessor, Session

@pytest.fixture(scope="module")
def px(tmp_path_factory):
    d = tmp_path_factory.mktemp("csv")
    pd.DataFrame({"driverId": range(1, 9), "forename": ["Lewis", "Michael", "Mick", "Ralf", "Lando", "Daniel", "Max", "Jos"],
                  "surname": ["Hamilton", "Schumacher", "Schumacher", "Schumacher", "Norris", "Ricciardo", "Verstappen", "Verstappen"]}).to_csv(d / "drivers.csv", index=False)
    pd.DataFrame({"constructorId": [1, 2, 3, 4], "constructorRef": ["red_bull", "mercedes", "mclaren", "williams"],
                  "name": ["Red Bull", "Mercedes", "McLaren", "Williams"]}).to_csv(d / "constructors.csv", index=False)
    pd.DataFrame({"circuitId": [1, 2, 3], "circuitRef": ["silverstone", "monza", "miami"], "name": ["Silverstone Circuit", "Autodromo Nazionale di Monza", "Miami International Autodrome"],
                  "location": ["Silverstone", "Monza", "Miami"]}).to_csv(d / "circuits.csv", index=False)
    pd.DataFrame({"raceId": [1, 2, 3, 4], "year": [2019, 2021, 2024, 2020], "circuitId": [1, 2, 3, 1], "name": ["British Grand Prix", "Italian Grand Prix", "Miami Grand Prix", "British Grand Prix"]}).to_csv(d / "races.csv", index=False)
    rows = [(1, 1, 2), (1, 5, 3), (2, 3, 4), (2, 5, 3), (3, 5, 3), (4, 2, 2), (4, 4, 4)]  # raceId, driverId, constructorId
    pd.DataFrame(rows, columns=["raceId", "driverId", "constructorId"]).assign(
        driverId=[1, 5, 3, 5, 5, 2, 4]).to_csv(d / "results.csv", index=False)
    x = EntityExtractor(d); return x, Preprocessor(x, RuleIntentClassifier())

def test_extract_basic(px):
    e = px[0].extract("How many wins did Hamilton have at Silverstone before 2020?")
    assert e.drivers[0]["name"] == "Lewis Hamilton" and e.circuits[0]["circuitId"] == 1 and e.year_to == 2019 and e.season is None

def test_race_and_alias(px):
    e = px[0].extract("Predict Norris at the 2024 Miami Grand Prix")
    assert e.race == {"name": "Miami Grand Prix", "year": 2024, "raceId": 3} and not e.circuits
    assert px[0].extract("redbull points 2014-2021").constructors[0]["name"] == "Red Bull"
    assert px[0].extract("redbull points 2014-2021").year_from == 2014 and px[0].extract("redbull 2014-2021").year_to == 2021

def test_ambiguous_then_year_resolves(px):
    assert len(px[0].extract("How many wins did Schumacher have?").ambiguous) == 1
    assert px[0].extract("Schumacher in 2021").drivers[0]["name"] == "Mick Schumacher"

def test_followups_and_cache(px):
    _, p = px; s = Session()
    r = p.process("How many points did Hamilton score in 2019?", s); assert r["status"] == "ok" and r["intent"] == "driver_season_career"
    r = p.process("And in 2020?", s); assert r["intent_source"] == "cache" and r["entities"].season == 2020 and r["entities"].drivers[0]["name"] == "Lewis Hamilton"
    r = p.process("What about Norris?", s); assert r["entities"].season == 2020 and r["entities"].drivers[0]["name"] == "Lando Norris"
    c = s.cache; r = p.process("What is the weather at Monza?", s); assert r["status"] == "out_of_scope" and s.cache is c
    r = p.process("How many points did he score in 2019?", s); assert r["status"] == "ok" and r["entities"].drivers[0]["name"] == "Lando Norris"

def test_missing_and_pending(px):
    _, p = px; s = Session()
    r = p.process("Who won the Italian Grand Prix?", s); assert r["status"] == "clarify" and "year" in r["reply"]
    r = p.process("2021", s); assert r["status"] == "ok" and r["entities"].race["raceId"] == 2
    s = Session(); r = p.process("How many podiums did Schumacher get?", s); assert r["status"] == "clarify" and s.pending
    r = p.process("Michael", s); assert r["status"] == "ok" and r["entities"].drivers[0]["name"] == "Michael Schumacher"
