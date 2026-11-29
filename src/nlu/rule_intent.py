"""Rule-based intent classifier: weighted keyword/paraphrase patterns + entity hints.
Also hosts the lexical out-of-scope guard shared with the embedding classifier."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from .entities import norm, Entities
from .intents import OOS, PODIUM

@dataclass
class Prediction:
    intent: str | None            # None = abstain (ask the user to rephrase)
    reason: str = ""
    score: float = 0.0
    margin: float = 0.0
    scores: dict = field(default_factory=dict)

F1_VOCAB = re.compile(r"\b(f1|formula|grands? prix|gp|race|races|racing|drivers?|teams?|constructors?|circuits?|pole|poles|"
                      r"podiums?|laps?|pit|pits|qualif\w*|grid|champion\w*|season|seasons|points|standings|win|wins|won|"
                      r"teammates?|stops?|retire\w*|reliab\w*)\b")
UNSUPPORTED = re.compile(r"\b(weather|rain|temperature|salary|salaries|net worth|worth|earns?|girlfriend|wife|married|dating|"
                         r"tyres?|tires?|compound|softs?|hards?|favou?rite|greatest|goat|all time|opinion|recipe|joke|"
                         r"translate|capital of|news|stocks?|bitcoin|tickets?|hotel|flights?|fantasy|"
                         r"next (season|year|race)|who will win|202[5-9]|203\d)\b")

RULES = {
 PODIUM: [(r"\bpredict\w*|\bforecast\w*|\bestimat\w*", 3), (r"\b(chances?|odds|likelihood|probabilit\w+|likely|unlikely)\b", 2),
          (r"\bwill\b.*\b(podium|top (3|three)|finish)", 3), (r"\bpodium (model|forecast|prediction|probability|chances?|odds)\b", 3),
          (r"\b(top (3|three)|podium)\b.*\bif\b", 2)],
 "driver_season_career": [(r"\b(podiums?|wins|victories|points|titles?|scored?)\b", 1), (r"\b(career|overall|in total|total|all time|tally)\b", 1),
          (r"\bhow many (races|podiums?|wins|points)\b", 1)],
 "driver_circuit_record": [(r"\baverage (finish\w*|position|result)\b", 2), (r"\b(record|history|usually|typically|ever|track record)\b", 1),
          (r"\b(win|won|wins|podiums?|finish\w*|results?)\b", 1)],
 "constructor_performance": [(r"\b(reliab\w*|retire\w*|dnf|mechanical|breakdowns?|break down|failures?)\b", 3),
          (r"\bconstructors?\b|\bteam points\b", 2), (r"\b(points|wins|won)\b", 1)],
 "head_to_head": [(r"\bhead to head\b", 3), (r"\b(vs|versus|compare\w*|against|beat|ahead of|ahead|outperform\w*|teammates?|team mates?|better record|out ?qualif\w*)\b", 2)],
 "race_circuit_facts": [(r"\bwho (won|took the chequered|took the checkered)\b|\bwinner\b|\bchequered flag\b", 3), (r"\bpodium (at|of|in) the\b|\bon the podium\b", 1),
          (r"\b(where is|located|location|country|city|in what city|which country)\b", 3), (r"\b(hosted|held at|list the grands? prix|races? (at|held))\b", 3)],
 "qualifying_grid": [(r"\b(pole|poles|pole position|q1|q2|q3)\b", 3), (r"\bqualif\w*", 2), (r"\b(grid|starting grid|started|start|climbed|gained|places|slot)\b", 2)],
 "pit_stops": [(r"\b(pit|pits|pitstops?|pit stops?|pit lane|pit crew)\b", 3), (r"\b(stops?|stopped)\b", 1)],
 "season_history": [(r"\b(champions?|championship|leader|leading|led|standings|title|topped)\b", 2),
          (r"\b(changed|switched|moved|left|joined|transferr?ed) (teams?|constructors?)\b", 3), (r"\bwho drove for\b|\blineup\b|\bline up\b", 3),
          (r"\b(list|how many) (all )?(different )?(drivers|teams)\b|\bdrivers? (who )?(raced|took part|competed)\b", 3)],
}
PRIORITY = [PODIUM, "head_to_head", "pit_stops", "qualifying_grid", "season_history", "constructor_performance",
            "race_circuit_facts", "driver_circuit_record", "driver_season_career"]


def oos_signal(text: str, ents: Entities | None) -> tuple[bool, bool]:
    """Returns (no_f1_signal, unsupported_topic). Used by both classifiers: OOS is never decided by similarity alone."""
    t = norm(text)
    no_f1 = not (F1_VOCAB.search(t) or (ents and ents.has_entity()))
    return no_f1, bool(UNSUPPORTED.search(t))


class RuleIntentClassifier:
    name = "rule"

    def classify(self, text: str, ents: Entities | None = None) -> Prediction:
        t = norm(text)
        no_f1, unsupported = oos_signal(text, ents)
        scores = {i: float(sum(w for p, w in pats if re.search(p, t))) for i, pats in RULES.items()}
        if ents:  # entity hints
            nd = len(ents.drivers)
            if nd >= 2: scores["head_to_head"] += 3
            if nd == 1 and not ents.circuits and not ents.race: scores["driver_season_career"] += 1
            if nd >= 1 and ents.circuits and not ents.race: scores["driver_circuit_record"] += 2
            if ents.constructors and nd == 0: scores["constructor_performance"] += 1
            if (ents.circuits or ents.race) and nd == 0: scores["race_circuit_facts"] += 1
        ranked = sorted(scores, key=lambda i: (-scores[i], PRIORITY.index(i)))
        best, second = ranked[0], ranked[1]
        if scores[PODIUM] >= 3 and not unsupported:
            return Prediction(PODIUM, "podium pattern", scores[PODIUM], scores[PODIUM] - scores[second if second != PODIUM else ranked[2]], scores)
        if no_f1 or unsupported:
            return Prediction(OOS, "no F1 signal" if no_f1 else "unsupported topic", 0, 0, scores)
        if scores[best] < 1:
            return Prediction(None, "no pattern matched", 0, 0, scores)
        return Prediction(best, "patterns", scores[best], scores[best] - scores[second], scores)
