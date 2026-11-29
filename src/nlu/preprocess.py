"""Glue for Section 1: classify -> extract -> follow-up/cache -> clarify. Session state lives in `Session`
(the integration owner can wrap/extend it; the Streamlit app should display `session.cache.summary()`)."""
from __future__ import annotations
from dataclasses import dataclass
from .entities import Entities, EntityExtractor, norm
from .intents import OOS, PODIUM

OOS_MSG = ("I don't have the knowledge to answer that. I can answer Formula 1 questions about results, drivers, "
           "constructors, circuits, qualifying, pit stops and seasons from my knowledge graph.")
REPHRASE_MSG = "I'm not sure what you're asking. Could you rephrase it (for example, mention a driver, team, race or season)?"


@dataclass
class Session:
    intent: str | None = None
    cache: Entities | None = None   # last identified entities (shown in the UI)
    pending: dict | None = None     # open clarification about an ambiguous name


def missing_slots(intent: str, e: Entities) -> str | None:
    """Return a clarification question if a required entity is missing, else None."""
    has_race_year = bool(e.race and e.race.get("year"))
    yr = e.has_year()
    if intent in ("driver_season_career", PODIUM) and not e.drivers: return "Which driver do you mean?"
    if intent == "driver_circuit_record":
        if not e.drivers: return "Which driver do you mean?"
        if not (e.circuits or e.race): return "At which circuit?"
    if intent == "constructor_performance" and not e.constructors: return "Which constructor (team) do you mean?"
    if intent == "head_to_head" and len(e.drivers) < 2:
        return "Which two drivers should I compare?" if not e.drivers else f"Compare {e.drivers[0]['name']} with which other driver?"
    if intent == "race_circuit_facts":
        if e.race and not has_race_year: return f"Which year's {e.race['name']}?"
        if not (e.race or e.circuits): return "Which Grand Prix (and year) or circuit do you mean?"
    if intent == "qualifying_grid" and not (e.drivers or has_race_year or (e.circuits and yr)):
        return "Which driver, or which race (Grand Prix and year / circuit and year)?"
    if intent == "pit_stops":
        if e.race and not has_race_year: return f"Which year's {e.race['name']}?"
        if not (has_race_year or (e.circuits and yr)): return "Which Grand Prix and year do you mean?"
    if intent == "season_history" and not (yr or e.constructors):
        return "Which season (or range of years)?"
    return None


def ambiguity_question(e: Entities) -> str:
    a = e.ambiguous[0]
    opts = ", ".join(c["name"] for c in a["candidates"])
    return f"“{a['text'].title()}” matches more than one {a['type']}: {opts}. Which one do you mean?"


class Preprocessor:
    def __init__(self, extractor: EntityExtractor, classifier):
        self.x, self.clf = extractor, classifier

    def _resolve_pending(self, message, s: Session):
        """Apply the user's answer to an ambiguity question (forename, full name or option number)."""
        a, toks = s.pending["ambiguous"][0], norm(message).split()
        cands = a["candidates"]
        hit = [c for k, c in enumerate(cands, 1) if (str(k) in toks) or any(t in toks for t in norm(c["name"]).split()[:-1])]
        return {a["key"]: hit[0]["id"]} if len(hit) == 1 else None

    def process(self, message: str, s: Session) -> dict:
        forced = None
        if s.pending:
            forced = self._resolve_pending(message, s)
            if forced is None:
                return self._out("clarify", s, reply=ambiguity_question(Entities(ambiguous=s.pending["ambiguous"])))
            message, s.pending = s.pending["text"], None
        new = self.x.extract(message, forced)
        followup_form = bool(s.intent and s.cache and new.n_content == 0 and (new.has_entity() or new.pronoun))
        if followup_form:
            pred, intent, src = None, s.intent, "cache"
        else:
            pred = self.clf.classify(message, new)
            intent, src = pred.intent, "classifier"
            if intent is None and s.intent and s.cache and new.n_content <= 3 and (new.has_entity() or new.pronoun):
                intent, src = s.intent, "cache"
        if intent == OOS:                       # out-of-domain: never touches the cache
            return self._out("out_of_scope", s, reply=OOS_MSG, intent=OOS, pred=pred, new=new)
        if intent is None:
            return self._out("rephrase", s, reply=REPHRASE_MSG, pred=pred, new=new)
        merged = self.x.merge(new, s.cache)
        if merged.ambiguous:                    # ask, do not guess
            s.pending = {"text": message, "ambiguous": merged.ambiguous}
            return self._out("clarify", s, reply=ambiguity_question(merged), intent=intent, pred=pred, new=new)
        s.intent, s.cache = intent, merged
        q = missing_slots(intent, merged)
        if q: return self._out("clarify", s, reply=q, intent=intent, pred=pred, new=new, src=src)
        return self._out("ok", s, intent=intent, pred=pred, new=new, src=src)

    @staticmethod
    def _out(status, s, reply=None, intent=None, pred=None, new=None, src=None):
        return {"status": status, "reply": reply, "intent": intent, "intent_source": src,
                "entities": s.cache, "new_entities": new, "prediction": pred}
