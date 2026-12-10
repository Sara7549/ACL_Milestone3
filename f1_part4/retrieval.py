"""
retrieval.py - Part 2 (graph retrieval), Milestone 3.

Fixed, parameterised Cypher templates over the Milestone 2 knowledge graph. The language model never writes or
chooses Cypher: the intent (Part 1) + the entity slots pick ONE template here, and every user value is a $parameter.

Public interface (contracts.py):
    retrieve(intent, entities)  -> RetrievalResult   (rows == [] means "the graph has no data": the app skips the LLM)
    actual_finish(context)      -> dict | None       (the real result of a race that already happened)
    prerace_facts(context)      -> list[dict]        (facts from races STRICTLY BEFORE the scored race)
    REQUIRED_SLOTS              -> optional, minimal fallback (Part 1 has its own)

Schema (Milestone 2, unchanged):  Result/Qualifying/PitStop -[:FOR_RACE]-> Race, -[:BY_DRIVER]-> Driver;
Result -[:FOR_CONSTRUCTOR]-> Constructor, -[:HAS_STATUS]-> Status; Race -[:AT_CIRCUIT]-> Circuit, -[:IN_SEASON]-> Season.
Points are Grand Prix points only (no sprints). Finishing order uses positionOrder (position is missing for DNFs).

Connection: config.txt (URI / USERNAME / PASSWORD / optional DATABASE, read by key) or env NEO4J_URI, NEO4J_USERNAME,
NEO4J_PASSWORD, NEO4J_DATABASE. Run `python retrieval.py` to smoke-test every template against your database.
"""
from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional

try:
    from contracts import GraphPayload, RetrievalResult
except ImportError:                                             # when imported as part of a package
    from f1_part4.contracts import GraphPayload, RetrievalResult

# ------------------------------------------------------------------------------------------------
# Connection
# ------------------------------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_DRIVER = None
_CFG: Dict[str, str] = {}


def _read_config() -> Dict[str, str]:
    cfg: Dict[str, str] = {}
    for p in (os.environ.get("F1_CONFIG"), "config.txt", os.path.join(_HERE, "config.txt"),
              os.path.join(_HERE, "..", "config.txt")):
        if p and os.path.isfile(p):
            for line in open(p, encoding="utf-8"):
                line = line.strip()
                if "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    cfg[k.strip().upper()] = v.strip()
            break
    for k in ("URI", "USERNAME", "PASSWORD", "DATABASE"):
        if os.environ.get("NEO4J_" + k):
            cfg[k] = os.environ["NEO4J_" + k]
    return cfg


def set_driver(driver) -> None:
    """Inject a driver (tests / a shared connection)."""
    global _DRIVER
    _DRIVER = driver


def _get_driver():
    global _DRIVER, _CFG
    if _DRIVER is None:
        from neo4j import GraphDatabase
        _CFG = _read_config()
        if not all(k in _CFG for k in ("URI", "USERNAME", "PASSWORD")):
            raise RuntimeError("Neo4j credentials missing: put URI / USERNAME / PASSWORD in config.txt "
                               "(or NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD).")
        _DRIVER = GraphDatabase.driver(_CFG["URI"], auth=(_CFG["USERNAME"], _CFG["PASSWORD"]))
    return _DRIVER


def _run(cypher: str, params: Dict[str, Any]):
    kw = {}
    if _CFG.get("DATABASE"):
        kw["database_"] = _CFG["DATABASE"]
    records, _, _ = _get_driver().execute_query(cypher, params, **kw)
    return records


def _clean(v: Any) -> Any:
    if hasattr(v, "iso_format"):                                # neo4j.time.Date
        return v.iso_format()
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


# ------------------------------------------------------------------------------------------------
# Entities -> parameters
# ------------------------------------------------------------------------------------------------
def _slot_id(e: Dict[str, Any], slot: str) -> Optional[int]:
    v = e.get(slot)
    if isinstance(v, dict) and v.get("id") is not None:
        return int(v["id"])
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return int(v)
    return None


def _params(e: Dict[str, Any]) -> Dict[str, Any]:
    yf, yt = e.get("year_from"), e.get("year_to")
    if e.get("year") is not None:
        yf = yt = e["year"]
    if yf is not None and yt is not None and int(yf) > int(yt):
        yf, yt = yt, yf
    return {
        "driver_id": _slot_id(e, "driver"), "driver2_id": _slot_id(e, "driver2"),
        "constructor_id": _slot_id(e, "constructor"), "circuit_id": _slot_id(e, "circuit"),
        "gp": (e.get("gp") or None),
        "year_from": int(yf) if yf is not None else 1950,
        "year_to": int(yt) if yt is not None else 9999,
    }


def _has_year(e: Dict[str, Any]) -> bool:
    return any(e.get(k) is not None for k in ("year", "year_from", "year_to"))


# Fixed fragments (no user text is ever concatenated into Cypher; user values are always $parameters).
_RACE = "($circuit_id IS NULL OR c.circuitId = $circuit_id) AND ($gp IS NULL OR toLower(r.name) = toLower($gp))"
_YEARS = "r.year >= $year_from AND r.year <= $year_to"
_NOT_START = "NOT s.status IN ['Did not qualify', 'Did not prequalify', 'Withdrew']"
_WIN = "CASE WHEN res.position = 1 THEN 1 ELSE 0 END"
_PODIUM = "CASE WHEN res.position IN [1, 2, 3] THEN 1 ELSE 0 END"


def _q(text: str) -> str:
    return (text.replace("@RACE@", _RACE).replace("@YEARS@", _YEARS).replace("@NOT_START@", _NOT_START)
                .replace("@WIN@", _WIN).replace("@PODIUM@", _PODIUM).strip())


# ------------------------------------------------------------------------------------------------
# Post-processing notes computed in Python from the retrieved rows (deterministic, goes into the prompt)
# ------------------------------------------------------------------------------------------------
def _ms(v) -> str:
    return f"{v / 1000:.3f} s" if isinstance(v, (int, float)) else "n/a"


def _post_grid(rows):
    out = []
    for key in sorted({(r["race"], r["year"]) for r in rows}, key=lambda k: (k[1], k[0])):
        rr = [r for r in rows if (r["race"], r["year"]) == key]
        pole = [r["driver"] for r in rr if r.get("grid") == 1]
        best = max(rr, key=lambda r: r["places_gained"])
        out.append(f"{key[1]} {key[0]}: pole (grid 1) = {', '.join(pole) or 'n/a'}; most places gained = "
                   f"{best['driver']} ({best['places_gained']:+d}).")
    return " ".join(out)


def _post_pit_race(rows):
    out = []
    for key in sorted({(r["race"], r["year"]) for r in rows}, key=lambda k: (k[1], k[0])):
        rr = [r for r in rows if (r["race"], r["year"]) == key]
        fastest = min(rr, key=lambda r: r["fastest_ms"])
        out.append(f"{key[1]} {key[0]}: fastest stop = {fastest['driver']} {_ms(fastest['fastest_ms'])}; "
                   f"{sum(r['stops'] for r in rr)} stops by {len(rr)} drivers = "
                   f"{sum(r['stops'] for r in rr) / len(rr):.2f} stops per driver on average.")
    return " ".join(out)


def _post_season_table(rows):
    return (f"{len(rows)} drivers have race results in this season; the driver with most Grand Prix points is "
            f"{rows[0]['driver']} ({rows[0]['points']} points).")


def _post_changes(rows):
    return f"{len(rows)} driver(s) changed primary constructor."


# ------------------------------------------------------------------------------------------------
# Templates.  Each: cypher (main), graph (optional subgraph query returning paths), nonzero (a count column that must be
# > 0, because count()/sum() return 0 instead of no row), note (scope text for the prompt), post (rows -> extra note).
# ------------------------------------------------------------------------------------------------
TEMPLATES: Dict[str, Dict[str, Any]] = {}


def _t(name, cypher, note, graph=None, nonzero=None, post: Optional[Callable] = None):
    TEMPLATES[name] = dict(cypher=_q(cypher), graph=_q(graph) if graph else None, nonzero=nonzero, note=note, post=post)


# ---- 1. driver_season_career ---------------------------------------------------------------------------------
_t("driver_season_career", """
MATCH (res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id}), (res)-[:FOR_RACE]->(r:Race)
WHERE @YEARS@
RETURN d.forename + ' ' + d.surname AS driver, min(r.year) AS first_season, max(r.year) AS last_season,
       count(DISTINCT r) AS races, sum(res.points) AS points, sum(@WIN@) AS wins, sum(@PODIUM@) AS podiums,
       sum(CASE WHEN res.grid = 1 THEN 1 ELSE 0 END) AS starts_from_pole
""", "Grand Prix results only (sprint points are not in the graph). Covers the requested seasons, or the whole career "
     "when no year was given. 'starts_from_pole' = races started from grid position 1.",
   graph="""
MATCH p1 = (res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id}), p2 = (res)-[:FOR_RACE]->(r:Race)
WHERE @YEARS@
RETURN p1, p2 ORDER BY r.date DESC LIMIT 10""", nonzero="races")

# ---- 2. driver_circuit_record (multi-hop + multi-entity) ----------------------------------------------------------
_t("driver_circuit_record", """
MATCH (res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id}),
      (res)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit), (res)-[:HAS_STATUS]->(s:Status)
WHERE @RACE@ AND @YEARS@ AND @NOT_START@
RETURN d.forename + ' ' + d.surname AS driver, c.circuit_name AS circuit, count(DISTINCT r) AS starts,
       avg(res.positionOrder) AS avg_finish, min(res.positionOrder) AS best_finish,
       sum(@WIN@) AS wins, sum(@PODIUM@) AS podiums
ORDER BY starts DESC LIMIT 10
""", "Starts exclude 'Did not qualify', 'Did not prequalify' and 'Withdrew'. Average finish uses the finishing order "
     "(positionOrder), so retirements count at their classified position. 'before year X' means seasons up to X-1.",
   graph="""
MATCH p1 = (res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id}), p2 = (res)-[:FOR_RACE]->(r:Race),
      p3 = (r)-[:AT_CIRCUIT]->(c:Circuit)
WHERE @RACE@ AND @YEARS@
RETURN p1, p2, p3 ORDER BY r.date DESC LIMIT 6""", nonzero="starts")

# ---- 3. constructor_performance -----------------------------------------------------------------------------------
_t("constructor_performance", """
MATCH (res:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor {constructorId: $constructor_id}),
      (res)-[:FOR_RACE]->(r:Race), (res)-[:HAS_STATUS]->(s:Status)
WHERE @YEARS@
WITH c, count(res) AS entries, count(DISTINCT r) AS races, sum(res.points) AS points, sum(@WIN@) AS wins,
     sum(CASE WHEN s.status = 'Finished' OR s.status STARTS WITH '+' THEN 1 ELSE 0 END) AS classified
RETURN c.constructor_name AS constructor, races, entries, classified, entries - classified AS not_classified,
       toFloat(classified) / entries AS reliability, points, wins
""", "An entry is classified when its status is 'Finished' or starts with '+' (lapped). 'not_classified' covers every "
     "other status (mechanical failures, accidents, disqualifications): the graph cannot separate breakdowns from "
     "crashes. Reliability is classified / entries (0 to 1). Grand Prix points only.",
   graph="""
MATCH p1 = (res:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor {constructorId: $constructor_id}),
      p2 = (res)-[:FOR_RACE]->(r:Race), p3 = (res)-[:HAS_STATUS]->(s:Status)
WHERE @YEARS@
RETURN p1, p2, p3 ORDER BY r.date DESC LIMIT 6""", nonzero="entries")

# ---- 4. head_to_head (multi-hop + multi-entity) ------------------------------------------------------------------
_t("head_to_head", """
MATCH (d1:Driver {driverId: $driver_id}), (d2:Driver {driverId: $driver2_id})
MATCH (a:Result)-[:BY_DRIVER]->(d1), (b:Result)-[:BY_DRIVER]->(d2),
      (a)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(b),
      (a)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(b)
WHERE d1 <> d2 AND @YEARS@
RETURN d1.forename + ' ' + d1.surname AS driver1, d2.forename + ' ' + d2.surname AS driver2,
       c.constructor_name AS constructor, count(DISTINCT r) AS shared_races,
       sum(CASE WHEN a.positionOrder < b.positionOrder THEN 1 ELSE 0 END) AS driver1_ahead,
       sum(CASE WHEN b.positionOrder < a.positionOrder THEN 1 ELSE 0 END) AS driver2_ahead,
       sum(a.points) AS driver1_points, sum(b.points) AS driver2_points
ORDER BY shared_races DESC
""", "Only races where both drivers drove for the SAME constructor. 'Ahead' compares the finishing order "
     "(positionOrder). Points are Grand Prix points in those shared races.",
   graph="""
MATCH (a:Result)-[:BY_DRIVER]->(d1:Driver {driverId: $driver_id}), (b:Result)-[:BY_DRIVER]->(d2:Driver {driverId: $driver2_id}),
      (a)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(b)
WHERE d1 <> d2 AND @YEARS@
MATCH p1 = (a)-[:BY_DRIVER]->(d1), p2 = (b)-[:BY_DRIVER]->(d2), p3 = (a)-[:FOR_RACE]->(r), p4 = (b)-[:FOR_RACE]->(r)
RETURN p1, p2, p3, p4 ORDER BY r.date DESC LIMIT 4""", nonzero="shared_races")

# ---- 5. race_circuit_facts ------------------------------------------------------------------------------------------
_t("race_podium", """
MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit),
      (res)-[:BY_DRIVER]->(d:Driver), (res)-[:FOR_CONSTRUCTOR]->(k:Constructor)
WHERE @RACE@ AND @YEARS@ AND res.positionOrder <= 3
RETURN r.name AS race, r.year AS year, toString(r.date) AS date, c.circuit_name AS circuit,
       c.circuit_loc AS location, c.circuit_country AS country, res.positionOrder AS position,
       d.forename + ' ' + d.surname AS driver, k.constructor_name AS constructor
ORDER BY date, position LIMIT 90
""", "Positions are the finishing order (positionOrder); position 1 is the winner.",
   graph="""
MATCH p1 = (res:Result)-[:FOR_RACE]->(r:Race), p2 = (r)-[:AT_CIRCUIT]->(c:Circuit), p3 = (res)-[:BY_DRIVER]->(d:Driver)
WHERE @RACE@ AND @YEARS@ AND res.positionOrder <= 3
RETURN p1, p2, p3 ORDER BY r.date DESC, res.positionOrder LIMIT 9""")

_t("race_list", """
MATCH (r:Race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE @RACE@ AND @YEARS@
OPTIONAL MATCH (w:Result {positionOrder: 1})-[:FOR_RACE]->(r), (w)-[:BY_DRIVER]->(d:Driver)
RETURN r.name AS race, r.year AS year, toString(r.date) AS date, c.circuit_name AS circuit,
       c.circuit_loc AS location, c.circuit_country AS country, collect(DISTINCT d.forename + ' ' + d.surname)[0] AS winner
ORDER BY date DESC LIMIT 80
""", "Races held at the circuit / under the Grand Prix name (newest first, at most 80), with location and winner.",
   graph="""
MATCH p = (r:Race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE @RACE@ AND @YEARS@
RETURN p ORDER BY r.date DESC LIMIT 8""")

# ---- 6. qualifying_grid -------------------------------------------------------------------------------------------
_t("driver_quali_summary", """
MATCH (res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id}), (res)-[:FOR_RACE]->(r:Race)
WHERE @YEARS@
OPTIONAL MATCH (q:Qualifying)-[:BY_DRIVER]->(d), (q)-[:FOR_RACE]->(r)
WITH d, r, max(CASE WHEN res.grid = 1 THEN 1 ELSE 0 END) AS from_pole,
     max(CASE WHEN q.position = 1 THEN 1 ELSE 0 END) AS pole, max(CASE WHEN q.q3 IS NOT NULL THEN 1 ELSE 0 END) AS q3
RETURN d.forename + ' ' + d.surname AS driver, count(r) AS races, sum(pole) AS poles_qualifying,
       sum(from_pole) AS starts_from_pole, sum(q3) AS q3_appearances
""", "Poles = qualifying position 1; 'starts_from_pole' = grid position 1 (can differ after penalties). Qualifying "
     "records exist only for seasons where the dataset has them (about 1994 onward), so older Q3 counts are 0.",
   nonzero="races")

_t("race_grid_vs_finish", """
MATCH (res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit), (res)-[:BY_DRIVER]->(d:Driver),
      (res)-[:FOR_CONSTRUCTOR]->(k:Constructor)
WHERE @RACE@ AND @YEARS@ AND ($driver_id IS NULL OR d.driverId = $driver_id) AND res.grid > 0
OPTIONAL MATCH (q:Qualifying)-[:BY_DRIVER]->(d), (q)-[:FOR_RACE]->(r)
RETURN r.name AS race, r.year AS year, d.forename + ' ' + d.surname AS driver, k.constructor_name AS constructor,
       res.grid AS grid, collect(q.position)[0] AS quali_position, res.positionOrder AS finish,
       res.grid - res.positionOrder AS places_gained
ORDER BY year, grid LIMIT 60
""", "grid = starting position (pit-lane starts, grid 0, are excluded); places_gained = grid - finishing order.",
   graph="""
MATCH p1 = (res:Result)-[:FOR_RACE]->(r:Race), p2 = (res)-[:BY_DRIVER]->(d:Driver), p3 = (r)-[:AT_CIRCUIT]->(c:Circuit)
WHERE @RACE@ AND @YEARS@ AND ($driver_id IS NULL OR d.driverId = $driver_id) AND res.grid > 0
RETURN p1, p2, p3 ORDER BY r.date DESC, res.grid LIMIT 6""", post=_post_grid)

# ---- 7. pit_stops ---------------------------------------------------------------------------------------------------
_PIT_NOTE = "Pit-stop data exists only for races where it was recorded (about 2011 onward). Durations in milliseconds."
_t("pit_race", """
MATCH (p:PitStop)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit), (p)-[:BY_DRIVER]->(d:Driver)
WHERE @RACE@ AND @YEARS@ AND ($driver_id IS NULL OR d.driverId = $driver_id)
RETURN r.name AS race, r.year AS year, d.forename + ' ' + d.surname AS driver, count(p) AS stops,
       min(p.milliseconds) AS fastest_ms, percentileCont(p.milliseconds, 0.5) AS median_ms
ORDER BY year, fastest_ms LIMIT 60
""", _PIT_NOTE, graph="""
MATCH p1 = (p:PitStop)-[:FOR_RACE]->(r:Race), p2 = (p)-[:BY_DRIVER]->(d:Driver), p3 = (r)-[:AT_CIRCUIT]->(c:Circuit)
WHERE @RACE@ AND @YEARS@ AND ($driver_id IS NULL OR d.driverId = $driver_id)
RETURN p1, p2, p3 ORDER BY p.milliseconds LIMIT 5""", post=_post_pit_race)

_t("pit_team", """
MATCH (p:PitStop)-[:FOR_RACE]->(r:Race), (p)-[:BY_DRIVER]->(d:Driver),
      (res:Result)-[:FOR_RACE]->(r), (res)-[:BY_DRIVER]->(d), (res)-[:FOR_CONSTRUCTOR]->(k:Constructor)
WHERE @YEARS@ AND ($constructor_id IS NULL OR k.constructorId = $constructor_id)
RETURN k.constructor_name AS constructor, count(DISTINCT p) AS stops, count(DISTINCT r) AS races,
       min(p.milliseconds) AS fastest_ms, percentileCont(p.milliseconds, 0.5) AS median_ms
ORDER BY fastest_ms LIMIT 15
""", _PIT_NOTE + " A stop is credited to the constructor the driver drove for in that race.")

_t("pit_driver", """
MATCH (p:PitStop)-[:FOR_RACE]->(r:Race), (p)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id})
WHERE @YEARS@
RETURN d.forename + ' ' + d.surname AS driver, count(p) AS stops, count(DISTINCT r) AS races,
       min(p.milliseconds) AS fastest_ms, percentileCont(p.milliseconds, 0.5) AS median_ms
""", _PIT_NOTE, nonzero="stops")

# ---- 8. season_history ----------------------------------------------------------------------------------------------
_t("season_table", """
MATCH (res:Result)-[:FOR_RACE]->(r:Race), (res)-[:BY_DRIVER]->(d:Driver)
WHERE @YEARS@
RETURN d.forename + ' ' + d.surname AS driver, sum(res.points) AS points, sum(@WIN@) AS wins,
       count(DISTINCT r) AS races
ORDER BY points DESC, wins DESC, driver LIMIT 100
""", "There is no standings table in the graph: the leader/champion is the driver with the most Grand Prix points "
     "summed from race results (no sprints). This can differ from the official champion in seasons with dropped "
     "scores or shared drives.", post=_post_season_table)

_t("season_team_drivers", """
MATCH (res:Result)-[:FOR_CONSTRUCTOR]->(k:Constructor {constructorId: $constructor_id}),
      (res)-[:FOR_RACE]->(r:Race), (res)-[:BY_DRIVER]->(d:Driver)
WHERE @YEARS@
RETURN k.constructor_name AS constructor, r.year AS year, d.forename + ' ' + d.surname AS driver,
       count(DISTINCT r) AS races, sum(res.points) AS points
ORDER BY year, races DESC LIMIT 100
""", "Drivers with at least one race entry for the constructor in the season; Grand Prix points only.")

_t("season_team_changes", """
MATCH (res:Result)-[:BY_DRIVER]->(d:Driver), (res)-[:FOR_RACE]->(r:Race), (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE r.year IN [$year_from, $year_to]
WITH d, r.year AS yr, c, count(res) AS n
ORDER BY d.driverId, yr, n DESC, c.constructorId
WITH d, yr, head(collect(c)) AS primary
WITH d, collect({yr: yr, c: primary}) AS ps
WITH d, [x IN ps WHERE x.yr = $year_from][0] AS a, [x IN ps WHERE x.yr = $year_to][0] AS b
WHERE a IS NOT NULL AND b IS NOT NULL AND a.c.constructorId <> b.c.constructorId
RETURN d.forename + ' ' + d.surname AS driver, a.c.constructor_name AS from_constructor,
       b.c.constructor_name AS to_constructor
ORDER BY driver LIMIT 60
""", "Primary constructor = the one with the most race entries for that driver in the season (ties: lower "
     "constructorId); constructors are compared by id, so a renamed team counts as a change. Only drivers with entries "
     "in both seasons are compared; only the two end seasons are compared.", post=_post_changes)


def _choose(intent: str, e: Dict[str, Any]) -> Optional[str]:
    race_sel = bool(e.get("gp") or e.get("circuit"))
    has_driver, has_con = bool(e.get("driver")), bool(e.get("constructor"))
    if intent == "driver_season_career":
        return "driver_season_career" if has_driver else None
    if intent == "driver_circuit_record":
        return "driver_circuit_record" if has_driver and race_sel else None
    if intent == "constructor_performance":
        return "constructor_performance" if has_con else None
    if intent == "head_to_head":
        return "head_to_head" if has_driver and e.get("driver2") else None
    if intent == "race_circuit_facts":
        if not race_sel:
            return None
        return "race_podium" if _has_year(e) else "race_list"
    if intent == "qualifying_grid":
        if race_sel and _has_year(e):
            return "race_grid_vs_finish"
        return "driver_quali_summary" if has_driver and not race_sel else None
    if intent == "pit_stops":
        if race_sel and _has_year(e):
            return "pit_race"
        if not race_sel:
            return "pit_driver" if has_driver else "pit_team"
        return None
    if intent == "season_history":
        if has_con and _has_year(e):
            return "season_team_drivers"
        if e.get("year") is not None and not has_con:
            return "season_table"
        if e.get("year_from") is not None and e.get("year_to") is not None and not has_con \
                and e["year_from"] != e["year_to"]:
            return "season_team_changes"
        return None
    return None


# Minimal fallback only (Part 1's REQUIRED_SLOTS / missing_question is the one that drives clarifications).
REQUIRED_SLOTS: Dict[str, List[str]] = {
    "driver_season_career": ["driver"], "driver_circuit_record": ["driver"], "constructor_performance": ["constructor"],
    "head_to_head": ["driver", "driver2"], "race_circuit_facts": [], "qualifying_grid": [], "pit_stops": [],
    "season_history": [],
}

# ------------------------------------------------------------------------------------------------
# Subgraph for the UI
# ------------------------------------------------------------------------------------------------
_KEYS = {"Driver": "driverId", "Constructor": "constructorId", "Circuit": "circuitId", "Season": "year",
         "Status": "statusId", "Race": "raceId", "Result": "resultId", "Qualifying": "qualifyId", "PitStop": "eventId"}


def _caption(label: str, p: Dict[str, Any]) -> str:
    g = p.get
    return {"Driver": f"{g('forename', '')} {g('surname', '')}".strip(), "Constructor": str(g("constructor_name", "")),
            "Circuit": str(g("circuit_name", "")), "Race": f"{g('year', '')} {g('name', '')}".strip(),
            "Result": f"result P{g('positionOrder', '?')}", "PitStop": f"stop {g('stop', '?')}",
            "Qualifying": f"quali P{g('position', '?')}", "Status": str(g("status", "")),
            "Season": str(g("year", ""))}.get(label, label)


def _payload(records) -> Optional[GraphPayload]:
    nodes: Dict[str, Dict[str, Any]] = {}
    edges: Dict[tuple, Dict[str, Any]] = {}

    def nid(n):
        label = next(iter(n.labels))
        return f"{label}:{n.get(_KEYS[label])}", label

    for rec in records:
        for val in rec.values():
            for p in (val if isinstance(val, list) else [val]):
                if not hasattr(p, "relationships"):
                    continue
                for n in p.nodes:
                    i, label = nid(n)
                    props = _clean(dict(n))
                    nodes.setdefault(i, {"id": i, "label": label, "caption": _caption(label, props), "props": props})
                for rel in p.relationships:
                    s, _ = nid(rel.start_node)
                    t, _ = nid(rel.end_node)
                    edges.setdefault((s, t, rel.type), {"source": s, "target": t, "type": rel.type})
    if not nodes:
        return None
    return GraphPayload(nodes=list(nodes.values()), edges=list(edges.values()))


# ------------------------------------------------------------------------------------------------
# retrieve
# ------------------------------------------------------------------------------------------------
def retrieve(intent: str, entities: Dict[str, Any]) -> RetrievalResult:
    e = entities or {}
    name = _choose(intent, e)
    if name is None:
        return RetrievalResult(template=f"{intent}:no_template", cypher="", params={}, rows=[],
                               scope_note="No retrieval template covers this combination of entities.")
    spec, params = TEMPLATES[name], _params(e)
    if name == "season_team_changes" and params["year_from"] == 1950 and e.get("year_from") is None:
        return RetrievalResult(template=name, cypher=spec["cypher"], params={}, rows=[], scope_note=spec["note"])
    rows = [_clean(r.data()) for r in _run(spec["cypher"], params)]
    if spec["nonzero"]:
        rows = [r for r in rows if r.get(spec["nonzero"])]
    note = spec["note"]
    if rows and spec["post"]:
        note = f"{note} {spec['post'](rows)}"
    graph, cypher = None, spec["cypher"]
    if rows and spec["graph"]:
        try:
            graph = _payload(_run(spec["graph"], params))
            cypher += "\n\n// subgraph shown in the UI\n" + spec["graph"]
        except Exception:                                       # the drawing is optional, never fail the answer
            graph = None
    return RetrievalResult(template=name, cypher=cypher, params={k: v for k, v in params.items() if v is not None},
                           rows=rows, graph=graph, scope_note=note)


# ------------------------------------------------------------------------------------------------
# Prediction support: the real result, and pre-race facts (strictly before the scored race)
# ------------------------------------------------------------------------------------------------
def _ctx(context: Any) -> Dict[str, Any]:
    """Accepts slot dicts ({'driver': {'id':..}, 'gp':..., 'year':...}) or flat keys (driver_id, race_id, race_date...)."""
    c = dict(context or {})
    return {"driver_id": c.get("driver_id") if c.get("driver_id") is not None else _slot_id(c, "driver"),
            "driver_name": (c.get("driver") or {}).get("name") if isinstance(c.get("driver"), dict) else None,
            "constructor_id": c.get("constructor_id") if c.get("constructor_id") is not None else _slot_id(c, "constructor"),
            "circuit_id": c.get("circuit_id") if c.get("circuit_id") is not None else _slot_id(c, "circuit"),
            "gp": c.get("gp") or None, "year": int(c["year"]) if c.get("year") is not None else None,
            "race_id": int(c["race_id"]) if c.get("race_id") is not None else None}


_RESOLVE = _q("""
MATCH (r:Race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE ($race_id IS NOT NULL AND r.raceId = $race_id)
   OR ($race_id IS NULL AND $year IS NOT NULL AND r.year = $year AND ($gp IS NOT NULL OR $circuit_id IS NOT NULL)
       AND ($gp IS NULL OR toLower(r.name) = toLower($gp)) AND ($circuit_id IS NULL OR c.circuitId = $circuit_id))
RETURN r.raceId AS race_id, r.name AS race, r.year AS year, toString(r.date) AS date, c.circuit_name AS circuit,
       c.circuitId AS circuit_id
ORDER BY r.date LIMIT 1""")


def _resolve_race(c: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    rows = _run(_RESOLVE, {k: c[k] for k in ("race_id", "year", "gp", "circuit_id")})
    return _clean(rows[0].data()) if rows else None


_ACTUAL = _q("""
MATCH (res:Result)-[:FOR_RACE]->(r:Race {raceId: $race_id}), (res)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id}),
      (res)-[:HAS_STATUS]->(s:Status), (res)-[:FOR_CONSTRUCTOR]->(k:Constructor)
RETURN res.grid AS grid, res.positionOrder AS finish_position, res.points AS points, s.status AS status,
       k.constructor_name AS constructor
ORDER BY res.positionOrder LIMIT 1""")


def actual_finish(context: Any) -> Optional[Dict[str, Any]]:
    """The driver's real result in that race, or None (race not in the graph / not run yet / no such driver)."""
    c = _ctx(context)
    if c["driver_id"] is None:
        return None
    race = _resolve_race(c)
    if not race:
        return None
    rows = _run(_ACTUAL, {"race_id": race["race_id"], "driver_id": c["driver_id"]})
    if not rows:
        return None
    out = _clean(rows[0].data())
    out.update(race=race["race"], year=race["year"], date=race["date"], podium=out["finish_position"] <= 3)
    return out


_F_CIRCUIT = _q("""
MATCH (res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id}),
      (res)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuit_id}), (res)-[:HAS_STATUS]->(s:Status)
WHERE r.date < date($race_date) AND @NOT_START@
RETURN d.forename + ' ' + d.surname AS driver, c.circuit_name AS circuit, count(DISTINCT r) AS starts,
       sum(@WIN@) AS wins, sum(@PODIUM@) AS podiums, min(res.positionOrder) AS best_finish,
       avg(res.positionOrder) AS avg_finish""")
_F_FORM = _q("""
MATCH (res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id}), (res)-[:FOR_RACE]->(r:Race),
      (res)-[:HAS_STATUS]->(s:Status)
WHERE r.date < date($race_date)
RETURN r.year AS year, r.name AS race, res.grid AS grid, res.positionOrder AS finish, s.status AS status
ORDER BY r.date DESC LIMIT 5""")
_F_TEAM_OF = _q("""
MATCH (res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driver_id}), (res)-[:FOR_RACE]->(r:Race),
      (res)-[:FOR_CONSTRUCTOR]->(k:Constructor)
WHERE r.date <= date($race_date)
RETURN k.constructorId AS constructor_id ORDER BY r.date DESC LIMIT 1""")
_F_RELIAB = _q("""
MATCH (res:Result)-[:FOR_CONSTRUCTOR]->(k:Constructor {constructorId: $constructor_id}),
      (res)-[:FOR_RACE]->(r:Race), (res)-[:HAS_STATUS]->(s:Status)
WHERE r.year = $year AND r.date < date($race_date)
RETURN k.constructor_name AS constructor, count(res) AS entries,
       sum(CASE WHEN s.status = 'Finished' OR s.status STARTS WITH '+' THEN 1 ELSE 0 END) AS classified""")


def prerace_facts(context: Any) -> List[Dict[str, Any]]:
    """Facts known BEFORE the race (every query has r.date < the scored race's date). Empty list when the race or driver
    cannot be located in the graph (manual mode, rookies, unknown race): the explanation then uses SHAP only.
    Each item: {name, text, cypher, params, rows}."""
    c = _ctx(context)
    if c["driver_id"] is None:
        return []
    race = _resolve_race(c)
    if not race:
        return []
    base = {"driver_id": c["driver_id"], "race_date": race["date"]}
    facts: List[Dict[str, Any]] = []

    def add(name, cypher, params, rows, text):
        if text:
            facts.append({"name": name, "text": text, "cypher": cypher, "params": params, "rows": rows})

    p = {**base, "circuit_id": race["circuit_id"]}
    rows = [_clean(r.data()) for r in _run(_F_CIRCUIT, p)]
    if rows and rows[0]["starts"]:
        r = rows[0]
        add("driver_at_circuit", _F_CIRCUIT, p, rows,
            f"Before this race, {r['driver']} had {r['starts']} start(s) at {r['circuit']}: {r['wins']} win(s), "
            f"{r['podiums']} podium(s), best finish {r['best_finish']}, average finish {r['avg_finish']:.1f}.")

    rows = [_clean(r.data()) for r in _run(_F_FORM, base)]
    if rows:
        seq = ", ".join(f"{r['year']} {r['race']}: P{r['finish']} (grid {r['grid']})" for r in rows)
        add("recent_form", _F_FORM, base, rows, f"Last {len(rows)} race(s) before this one, newest first: {seq}.")

    cid = c["constructor_id"]
    if cid is None:
        t = _run(_F_TEAM_OF, base)
        cid = t[0]["constructor_id"] if t else None
    if cid is not None:
        p = {"constructor_id": cid, "year": race["year"], "race_date": race["date"]}
        rows = [_clean(r.data()) for r in _run(_F_RELIAB, p)]
        if rows and rows[0].get("entries", 0) >= 4:
            r = rows[0]
            add("constructor_reliability", _F_RELIAB, p, rows,
                f"{r['constructor']} had {r['classified']} classified finishes in {r['entries']} race entries "
                f"earlier in {race['year']} ({r['classified'] / r['entries']:.0%}).")
    return facts


# ------------------------------------------------------------------------------------------------
# Smoke test against your real database:  python retrieval.py
# ------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    HAM, BOT = {"id": 1, "name": "Lewis Hamilton"}, {"id": 822, "name": "Valtteri Bottas"}
    MON, MCL = {"id": 6, "name": "Circuit de Monaco"}, {"id": 1, "name": "McLaren"}
    cases = [
        ("driver_season_career", {"driver": HAM, "year": 2021}), ("driver_season_career", {"driver": HAM}),
        ("driver_circuit_record", {"driver": HAM, "circuit": MON, "year_to": 2019}),
        ("constructor_performance", {"constructor": MCL, "year_from": 2014, "year_to": 2021}),
        ("head_to_head", {"driver": HAM, "driver2": BOT}),
        ("race_circuit_facts", {"circuit": MON, "year": 2019}), ("race_circuit_facts", {"gp": "German Grand Prix"}),
        ("qualifying_grid", {"driver": HAM}), ("qualifying_grid", {"circuit": MON, "year": 2019}),
        ("pit_stops", {"circuit": MON, "year": 2019}), ("pit_stops", {"year": 2019}), ("pit_stops", {"driver": HAM}),
        ("season_history", {"year": 2019}), ("season_history", {"year_from": 2020, "year_to": 2021}),
        ("season_history", {"constructor": MCL, "year": 2021}),
        ("driver_circuit_record", {"driver": {"id": 1, "name": "x"}, "circuit": {"id": 1, "name": "x"}, "year_to": 1900}),
    ]
    for intent, ent in cases:
        res = retrieve(intent, ent)
        print(f"\n== {intent} {ent}\n   template={res.template} rows={len(res.rows)} "
              f"graph={'yes' if res.graph else 'no'}\n   first row: {res.rows[:1]}\n   note: {res.scope_note[:140]}")
    ctx = {"driver": HAM, "circuit": MON, "year": 2019}
    print("\nactual_finish:", actual_finish(ctx))
    for f in prerace_facts(ctx):
        print("fact:", f["name"], "->", f["text"])
