"""
DEMO placeholders for Parts 1-3 so the Part 4 app runs end to end before the teammates' modules exist.
They read the Milestone 2 CSVs with pandas (no Neo4j, no API key). They are intentionally tiny and are
replaced automatically by intent_classifier.py / entity_extractor.py / retrieval.py / llm_layer.py /
prediction.py as soon as those files exist (see backends.py).
"""
from __future__ import annotations

import math
import os
import re
import time
from functools import lru_cache
from typing import Any, Dict, List, Optional

import pandas as pd

from contracts import (OUT_OF_SCOPE, PODIUM_PREDICTION, ExtractionResult, GraphPayload, IntentResult,
                       LLMResult, PredictionResult, RetrievalResult)

HERE = os.path.dirname(os.path.abspath(__file__))


def _data_dir() -> str:
    for d in (os.environ.get("F1_DATA_DIR"), HERE, os.path.join(HERE, "f1_dataset"), os.path.join(HERE, "formula1_dataset"), os.path.join(HERE, "..", "f1"), os.path.join(HERE, "..")):
        if d and os.path.exists(os.path.join(d, "drivers.csv")):
            return d
    raise FileNotFoundError("drivers.csv not found: put the Milestone 2 CSVs next to the app or set F1_DATA_DIR")


@lru_cache(maxsize=1)
def tables() -> Dict[str, pd.DataFrame]:
    d = _data_dir()
    rd = lambda f: pd.read_csv(os.path.join(d, f), na_values="\\N", encoding="utf-8-sig")
    t = {k: rd(f"{k}.csv") for k in ("drivers", "constructors", "circuits", "races", "results")}
    t["results"] = t["results"].merge(t["races"][["raceId", "year", "name", "circuitId", "date"]], on="raceId")
    return t


# ------------------------------------------------------------------ intents (DEMO rules; labels = Part 1's)
OOS_RE = re.compile(r"\b(weather|football|recipe|capital|president|stock|bitcoin|movie|song)\b", re.I)
PRED_RE = re.compile(r"\b(predict|prediction|chance of a podium|will .* (podium|finish on the podium))\b", re.I)


def classify(message: str, approach: str = "rule") -> IntentResult:
    m = message.lower()
    if PRED_RE.search(m):
        return IntentResult(PODIUM_PREDICTION, True, 1.0, "demo-rule")
    if OOS_RE.search(m):
        return IntentResult(OUT_OF_SCOPE, True, 1.0, "demo-rule")
    if re.search(r"\b(who won|winner|podium)\b", m):
        return IntentResult("race_circuit_facts", True, 1.0, "demo-rule")
    if re.search(r"\b(wins?|won|podiums?)\b", m) and re.search(r"\b(at|in)\b", m) and re.search(r"(circuit|silverstone|monza|spa|monaco|suzuka|hungaroring|interlagos)", m):
        return IntentResult("driver_circuit_record", True, 0.9, "demo-rule")
    if re.search(r"\b(points|wins|scored|podiums)\b", m):
        return IntentResult("driver_season_career", True, 0.9, "demo-rule")
    return IntentResult(None, False, 0.0, "demo-rule", "no keyword matched")


# ------------------------------------------------------------------ entities (DEMO)
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower())


def extract(message: str) -> ExtractionResult:
    t = tables()
    m = _norm(message)
    out, amb = {}, {}
    # drivers: full name first, then surname (ambiguity among drivers who raced since 2010 if possible)
    drv = t["drivers"].copy()
    drv["full"] = (drv.forename + " " + drv.surname).map(_norm)
    drv["sur"] = drv.surname.map(_norm)
    found = []
    for _, r in drv.iterrows():
        if r.full in m:
            found.append([r])
    if not found:
        recent_ids = set(t["results"].loc[t["results"].year >= 2010, "driverId"])
        for sur in sorted(set(drv.sur), key=len, reverse=True):
            if len(sur) > 2 and re.search(rf"\b{re.escape(sur)}\b", m):
                c = drv[drv.sur == sur]
                cr = c[c.driverId.isin(recent_ids)]
                cand = cr if len(cr) else c
                found.append([r for _, r in cand.iterrows()])
    cand_lists = []
    for grp in found:
        cand_lists.append([{"id": int(r.driverId), "name": f"{r.forename} {r.surname}"} for r in grp])
    taken = []
    for cands in cand_lists:
        if cands in taken:
            continue
        taken.append(cands)
    singles = [c[0] for c in taken if len(c) == 1]
    multis = [c for c in taken if len(c) > 1]
    if singles:
        out["driver"] = singles[0]
        if len(singles) > 1:
            out["driver2"] = singles[1]
    if multis and "driver" not in out:
        amb["driver"] = multis[0]
    # constructors (compact alias: "redbull", "mercedes amg")
    cons = t["constructors"]
    mc = m.replace(" ", "")
    for _, r in cons.iterrows():
        nm = _norm(r["name"]).replace(" ", "")
        if len(nm) >= 4 and nm in mc:
            out["constructor"] = {"id": int(r.constructorId), "name": r["name"]}
            break
    # GP name / circuit
    races = t["races"]
    for gp in sorted(set(races.name), key=len, reverse=True):
        base = _norm(gp).replace(" grand prix", "")
        if re.search(rf"\b{re.escape(base)}\s+(grand prix|gp)\b", m):
            out["gp"] = gp
            break
    if "gp" not in out:
        circ = t["circuits"]
        for _, r in circ.iterrows():
            for key in (r.circuitRef, r["name"], r.location):
                k = _norm(str(key)).replace("_", " ")
                if len(k) >= 5 and re.search(rf"\b{re.escape(k)}\b", m):
                    out["circuit"] = {"id": int(r.circuitId), "name": r["name"]}
                    break
            if "circuit" in out:
                break
    # years
    yrs = [int(y) for y in re.findall(r"\b(19[5-9]\d|20[0-2]\d)\b", message)]
    if len(yrs) == 1:
        out["year"] = yrs[0]
    elif len(yrs) >= 2:
        out["year_from"], out["year_to"] = min(yrs), max(yrs)
    from hints import numeric_hints
    num = numeric_hints(message)
    return ExtractionResult(out, amb, num)


# ------------------------------------------------------------------ retrieval (DEMO)
REQUIRED_SLOTS: Dict[str, List[str]] = {}   # Part 1's missing_check already covers the required entities


def _period(e: Dict[str, Any]):
    if "year" in e:
        return int(e["year"]), int(e["year"]), f"the {int(e['year'])} season"
    lo, hi = e.get("year_from"), e.get("year_to")
    if lo is not None or hi is not None:
        lo, hi = int(lo) if lo is not None else 1950, int(hi) if hi is not None else 2024
        return lo, hi, f"{lo}-{hi}"
    return 1950, 2024, "all seasons in the graph (1950-2024)"


_C1 = """// DEMO equivalent of the template (executed with pandas in the demo backend)
MATCH (res:Result)-[:FOR_RACE]->(r:Race)
WHERE r.year >= $yearFrom AND r.year <= $yearTo
MATCH (res)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
RETURN d.forename + ' ' + d.surname AS driver, count(res) AS starts, sum(res.points) AS points,
       sum(CASE WHEN res.positionOrder = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums LIMIT 1"""
_C2 = """// DEMO equivalent of the template (executed with pandas in the demo backend)
MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId})
WHERE r.year >= $yearFrom AND r.year <= $yearTo
MATCH (res)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
RETURN d.forename + ' ' + d.surname AS driver, c.circuit_name AS circuit, count(res) AS starts,
       sum(CASE WHEN res.positionOrder = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums, avg(res.positionOrder) AS avg_finish LIMIT 1"""
_C3 = """// DEMO equivalent of the template (executed with pandas in the demo backend)
MATCH (res:Result)-[:FOR_RACE]->(r:Race {name: $gp, year: $year})
MATCH (res)-[:BY_DRIVER]->(d:Driver)
WHERE res.positionOrder <= 3
RETURN res.positionOrder AS position, d.forename + ' ' + d.surname AS driver
ORDER BY position LIMIT 3"""


def retrieve(intent: str, e: Dict[str, Any]) -> RetrievalResult:
    t = tables()
    res = t["results"]
    if intent == "driver_season_career":
        d = e["driver"]; lo, hi, label = _period(e)
        s = res[(res.driverId == d["id"]) & (res.year >= lo) & (res.year <= hi)]
        rows = [] if s.empty else [{"driver": d["name"], "period": label, "starts": int(len(s)), "points": float(s.points.sum()),
                                    "wins": int((s.positionOrder == 1).sum()), "podiums": int((s.positionOrder <= 3).sum())}]
        return RetrievalResult("driver_season_career", _C1, {"driverId": d["id"], "yearFrom": lo, "yearTo": hi}, rows, None,
                               f"Results stored in the graph for {label}; sprint points are included as stored.")
    if intent == "driver_circuit_record":
        d = e["driver"]; lo, hi, label = _period(e)
        if "circuit" in e:
            c = e["circuit"]
        else:   # a Grand Prix name was given: use the circuit of its races
            rr = t["races"][t["races"].name == e["gp"]]
            cid = int(rr.circuitId.mode().iloc[0]); c = {"id": cid, "name": t["circuits"].set_index("circuitId").loc[cid, "name"]}
        s = res[(res.driverId == d["id"]) & (res.circuitId == c["id"]) & (res.year >= lo) & (res.year <= hi)]
        rows = [] if s.empty else [{"driver": d["name"], "circuit": c["name"], "period": label, "starts": int(len(s)),
                                    "wins": int((s.positionOrder == 1).sum()), "podiums": int((s.positionOrder <= 3).sum()),
                                    "avg_finish": round(float(s.positionOrder.mean()), 2)}]
        return RetrievalResult("driver_circuit_record", _C2, {"driverId": d["id"], "circuitId": c["id"], "yearFrom": lo, "yearTo": hi}, rows, None,
                               f"Races at this circuit stored in the graph for {label}.")
    if intent == "race_circuit_facts" and "gp" in e and "year" in e:
        gp, y = e["gp"], int(e["year"])
        s = res[(res.name == gp) & (res.year == y) & (res.positionOrder <= 3)].sort_values("positionOrder")
        drv = t["drivers"].set_index("driverId")
        rows, nodes, edges = [], [], []
        if len(s):
            rid = int(s.raceId.iloc[0])
            nodes.append({"id": f"Race:{rid}", "label": "Race", "caption": f"{gp} {y}", "props": {"raceId": rid, "year": y, "name": gp}})
        for _, r in s.iterrows():
            nm = f"{drv.loc[r.driverId].forename} {drv.loc[r.driverId].surname}"
            rows.append({"position": int(r.positionOrder), "driver": nm})
            nodes += [{"id": f"Result:{int(r.resultId)}", "label": "Result", "caption": f"P{int(r.positionOrder)}", "props": {"resultId": int(r.resultId), "positionOrder": int(r.positionOrder)}},
                      {"id": f"Driver:{int(r.driverId)}", "label": "Driver", "caption": nm, "props": {"driverId": int(r.driverId)}}]
            edges += [{"source": f"Result:{int(r.resultId)}", "target": f"Race:{rid}", "type": "FOR_RACE"},
                      {"source": f"Result:{int(r.resultId)}", "target": f"Driver:{int(r.driverId)}", "type": "BY_DRIVER"}]
        return RetrievalResult("race_podium", _C3, {"gp": gp, "year": y}, rows, GraphPayload(nodes, edges) if rows else None,
                               "Top three classified positions of that race.")
    raise NotImplementedError(f"the demo backend has no template for '{intent}' (waiting for Part 2's retrieval.py)")


def actual_finish(context: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    d, gp, y = context.get("driver"), context.get("gp"), context.get("year")
    if not (d and gp and y):
        return None
    s = tables()["results"]
    s = s[(s.driverId == d["id"]) & (s.name == gp) & (s.year == int(y))]
    if s.empty:
        return None
    return {"finish_position": int(s.positionOrder.iloc[0]), "podium": bool(s.positionOrder.iloc[0] <= 3)}


def prerace_facts(context: Dict[str, Any]) -> List[str]:
    """Graph facts strictly before the scored race (DEMO: driver record at the circuit)."""
    d, c = context.get("driver"), context.get("circuit")
    gp, y = context.get("gp"), context.get("year")
    races = tables()["races"]
    race = races[(races.name == gp) & (races.year == int(y))] if gp and y else races.iloc[0:0]
    if not d or race.empty:
        return []
    before_date = str(race.date.iloc[0])
    if not c:
        c = {"id": int(race.circuitId.iloc[0]), "name": gp}
    s = tables()["results"]
    s = s[(s.driverId == d["id"]) & (s.circuitId == c["id"]) & (s.date < before_date)]
    return [f"{d['name']} had {int((s.positionOrder == 1).sum())} win(s) and {int((s.positionOrder <= 3).sum())} podium(s) in {len(s)} start(s) at {c['name']} before this race."] if len(s) else []


# ------------------------------------------------------------------ LLM (DEMO)
MODELS = ["demo-model-a", "demo-model-b", "demo-fail"]


def direct_reading(rows: List[Dict[str, Any]], limit: int = 5, scope: str = "") -> str:
    out = []
    for r in rows[:limit]:
        out.append(", ".join(f"{k}: {v}" for k, v in r.items()))
    more = f" (+{len(rows) - limit} more rows)" if len(rows) > limit else ""
    return "; ".join(out) + more


def answer(model_id: str, question: str, intent: str, entities: Dict[str, Any], retrieval: RetrievalResult) -> LLMResult:
    t0 = time.time()
    prompt = f"[persona] F1 analyst\n[context] question={question}; intent={intent}; rows={retrieval.rows}\n[task] answer only from the context"
    if model_id == "demo-fail":
        return LLMResult(model_id, prompt=prompt, latency_s=time.time() - t0, error="simulated failure")
    style = "According to the knowledge graph: " if model_id.endswith("a") else "From the retrieved data: "
    return LLMResult(model_id, style + direct_reading(retrieval.rows) + ".", prompt, time.time() - t0, len(prompt) // 4, 20)


def explain_prediction(model_id: str, payload: Dict[str, Any]) -> LLMResult:
    if model_id == "demo-fail":
        return LLMResult(model_id, error="simulated failure")
    up = [f for f, v in payload["top_positive"]]
    down = [f for f, v in payload["top_negative"]]
    txt = (f"The model gives {payload['probability']:.0%} for a podium ({payload['label']}). It leaned on "
           f"{', '.join(up) or 'nothing in particular'} (pushing the estimate up) and on {', '.join(down) or 'nothing in particular'} "
           f"(pushing it down). These show what the model relies on, not what causes a podium.")
    return LLMResult(model_id, txt, "demo prompt", 0.0, 0, 0)


# ------------------------------------------------------------------ predictor (DEMO, NOT the M1 model)
class DemoPredictor:
    """Heuristic stand-in with additive contributions so the prediction view can be developed.
    The real one (Part 2, prediction.py) loads the saved Milestone 1 model + preprocessing and SHAP."""
    name = "DEMO heuristic (not the Milestone 1 model)"
    threshold = 0.39

    def predict(self, row: Dict[str, float]) -> PredictionResult:
        base = 0.13
        contrib = {
            "grid_clean": 0.6 * (6 - row["grid_clean"]) / 20,
            "drv_podium_l5": 0.4 * (row["drv_podium_l5"] - 0.13),
            "cs_pos_before": 0.3 * (5 - row["cs_pos_before"]) / 10,
            "drv_dnf_l5": -0.3 * (row["drv_dnf_l5"] - 0.1),
            "drv_circuit_podiums_prior": 0.03 * row["drv_circuit_podiums_prior"],
            "ds_points_frac": 0.15 * (row["ds_points_frac"] - 0.3),
        }
        p = min(0.99, max(0.001, base + sum(contrib.values())))
        return PredictionResult(p, "podium" if p >= self.threshold else "not podium", self.threshold, contrib, base,
                                "SHAP (demo)", None, ["DEMO predictor: replace with prediction.py"])
