"""
Adapter: Part 1 (src/nlu) -> Part 4 contracts.

Part 1 returns rich objects (Entities with lists, Ergast ids, its own Session/Preprocessor). Part 4 keeps ONE
slot-based session cache that also serves retrieval, the log and the UI, so this module only translates:

    Entities            -> {"driver","driver2","constructor","circuit","gp","year","year_from","year_to"}
    nlu Prediction      -> contracts.IntentResult
    nlu.missing_slots   -> `missing_check` (Part 1's own wording of the "what is missing" questions)

Ids are the Ergast ids, which are the driverId / constructorId / circuitId properties of the Milestone 2 graph.
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", "src"), os.path.join(HERE, "src")):
    if os.path.isdir(os.path.join(_p, "nlu")) and _p not in sys.path:
        sys.path.insert(0, _p)

from nlu.embed_intent import EmbeddingIntentClassifier, SbertEncoder          # noqa: E402
from nlu.entities import Entities, EntityExtractor                              # noqa: E402
from nlu.preprocess import missing_slots as _nlu_missing                        # noqa: E402
from nlu.rule_intent import RuleIntentClassifier                                # noqa: E402

from contracts import ExtractionResult, IntentResult                            # noqa: E402
from hints import numeric_hints                                                 # noqa: E402

APPROACHES = ["rule", "embedding"]
_AMBIG_SLOT = {"driver": "driver", "constructor": "constructor", "circuit": "circuit"}


def data_dir() -> str:
    cands = [os.environ.get("F1_DATA_DIR"), os.path.join(HERE, "..", "f1"), os.path.join(HERE, "f1"), HERE,
             os.path.join(HERE, ".."), os.path.join(HERE, "formula1_dataset"),
             os.path.join(HERE, "f1_dataset")]
    for d in cands:
        if d and os.path.exists(os.path.join(d, "drivers.csv")) and os.path.exists(os.path.join(d, "races.csv")):
            return os.path.abspath(d)
    raise FileNotFoundError("Ergast CSVs (drivers.csv, races.csv, ...) not found: set F1_DATA_DIR or put them in ./f1")


@lru_cache(maxsize=1)
def _extractor() -> EntityExtractor:
    return EntityExtractor(data_dir())


_classifiers: Dict[str, Any] = {"rule": RuleIntentClassifier()}


def _classifier(approach: str):
    if approach == "embedding" and "embedding" not in _classifiers:
        # raises if sentence-transformers / the model cannot be loaded: the caller falls back to the rule approach
        _classifiers["embedding"] = EmbeddingIntentClassifier(SbertEncoder(), cache_dir=os.path.join(HERE, ".cache"))
    return _classifiers.get(approach, _classifiers["rule"])


# --------------------------------------------------------------------------------- Entities <-> slots
def to_slots(e: Entities) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if e.drivers:
        out["driver"] = {"id": e.drivers[0]["driverId"], "name": e.drivers[0]["name"]}
    if len(e.drivers) > 1:
        out["driver2"] = {"id": e.drivers[1]["driverId"], "name": e.drivers[1]["name"]}
    if e.constructors:
        out["constructor"] = {"id": e.constructors[0]["constructorId"], "name": e.constructors[0]["name"]}
    if e.circuits:
        out["circuit"] = {"id": e.circuits[0]["circuitId"], "name": e.circuits[0]["name"]}
    if e.race:
        out["gp"] = e.race["name"]
    if e.season is not None:
        out["year"] = e.season
    if e.year_from is not None:
        out["year_from"] = e.year_from
    if e.year_to is not None:
        out["year_to"] = e.year_to
    return out


def from_slots(s: Dict[str, Any]) -> Entities:
    """Rebuild a Part 1 Entities from the merged slots (so Part 1's own `missing_slots` rules can be reused)."""
    drivers = [{"driverId": s[k]["id"], "name": s[k]["name"]} for k in ("driver", "driver2") if k in s]
    cons = [{"constructorId": s["constructor"]["id"], "name": s["constructor"]["name"]}] if "constructor" in s else []
    circs = [{"circuitId": s["circuit"]["id"], "name": s["circuit"]["name"]}] if "circuit" in s else []
    race = {"name": s["gp"], "year": s.get("year"), "raceId": None} if "gp" in s else None
    return Entities(drivers=drivers, constructors=cons, circuits=circs, race=race, season=s.get("year"),
                    year_from=s.get("year_from"), year_to=s.get("year_to"))


# --------------------------------------------------------------------------------- the contract
def extract(message: str) -> ExtractionResult:
    e = _extractor().extract(message)
    slots = to_slots(e)
    amb: Dict[str, List[Any]] = {}
    for a in e.ambiguous:
        slot = _AMBIG_SLOT.get(a["type"], a["type"])
        if slot == "driver" and ("driver" in slots or "driver" in amb):   # the 2nd driver of "Hamilton vs Schumacher"
            slot = "driver2"
        amb.setdefault(slot, [{"id": c["id"], "name": c["name"]} for c in a["candidates"]])
    return ExtractionResult(slots, amb, numeric_hints(message), e.n_content, e.pronoun)


def _count_ambiguous_as_entities(e: Entities) -> Entities:
    """Part 1's classifiers treat a message whose only entities are AMBIGUOUS names (e.g. "Compare Hamilton and
    Schumacher") as having no F1 signal and refuse it. An ambiguous name is still a gazetteer hit, so for the intent
    decision only, count each one as an entity of its type (placeholder id -1). Suggested upstream fix:
    make Entities.has_entity() also return True when `ambiguous` is non-empty."""
    import copy
    e = copy.copy(e)
    key = {"driver": ("drivers", "driverId"), "constructor": ("constructors", "constructorId"), "circuit": ("circuits", "circuitId")}
    for a in e.ambiguous:
        attr, idk = key[a["type"]]
        setattr(e, attr, list(getattr(e, attr)) + [{idk: -1, "name": a["text"]}])
    return e


def classify(message: str, approach: str = "rule") -> IntentResult:
    ents = _count_ambiguous_as_entities(_extractor().extract(message))
    note = ""
    try:
        clf = _classifier(approach)
    except Exception as exc:                            # sentence-transformers missing / model not downloadable
        clf = _classifiers["rule"]
        note = f"embedding model unavailable ({type(exc).__name__}); rule classifier used. "
    p = clf.classify(message, ents)
    return IntentResult(p.intent, p.intent is not None, p.score, clf.name, note + (p.reason or ""))


def missing_check(intent: str, slots: Dict[str, Any]) -> Optional[str]:
    """Part 1's own required-entity rules and wording: a question to ask, or None when nothing is missing."""
    return _nlu_missing(intent, from_slots(slots))
