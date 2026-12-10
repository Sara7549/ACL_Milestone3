"""
Shared contracts between the four parts of Milestone 3.

Part 4 (session state + integration) only depends on the small interfaces below, so the other
parts can plug in without touching the app:

  Part 1  src/nlu/ (via nlu_adapter.py): classify(message, approach) -> IntentResult
                                         extract(message)            -> ExtractionResult
                                         REQUIRED_SLOTS, missing_question(intent, entities)
  Part 2  retrieval.py         : REQUIRED_SLOTS, retrieve(intent, entities) -> RetrievalResult
          prediction.py        : PodiumPredictor (see below), pre-race graph facts
  Part 3  llm_layer.py         : MODELS, answer(model_id, question, intent, entities, retrieval) -> LLMResult
                                 explain_prediction(model_id, payload) -> LLMResult
                                 (built from the Part 3 notebook: same prompts, Groq call and fallback)

`backends.load_backends()` imports those modules when they exist and falls back to
`demo_backend.py` (pandas on the Milestone 2 CSVs, no Neo4j / API key needed) when they do not.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# --------------------------------------------------------------------------------------------
# Intents
# --------------------------------------------------------------------------------------------
OUT_OF_SCOPE = "out_of_scope"
PODIUM_PREDICTION = "podium_prediction"

# --------------------------------------------------------------------------------------------
# Entity slots (what the session cache stores). Values are JSON-serialisable:
#   driver / driver2 / constructor / circuit -> {"id": int, "name": str}
#   gp                                       -> str  (Grand Prix name, e.g. "German Grand Prix")
#   year / year_from / year_to               -> int
# --------------------------------------------------------------------------------------------
SLOTS = ["driver", "driver2", "constructor", "circuit", "gp", "year", "year_from", "year_to"]
SLOT_LABELS = {
    "driver": "Driver", "driver2": "Second driver", "constructor": "Constructor / team",
    "circuit": "Circuit", "gp": "Grand Prix", "year": "Season", "year_from": "From year",
    "year_to": "To year",
}
# A new value for one slot of a group wipes the other slots of that group. Example: a new single
# year ("And in 2020?") must clear a cached year range, and a new circuit must clear a cached GP.
REPLACE_GROUPS = [{"year", "year_from", "year_to"}, {"circuit", "gp"}]


@dataclass
class IntentResult:
    """Output of Part 1's intent classifier (either approach)."""
    label: Optional[str]            # one of the intent labels, or None when the classifier is unsure
    confident: bool = True          # False -> below the minimum score / too small margin / not a label
    score: Optional[float] = None
    approach: str = "rule"          # "rule" | "embedding" | "llm"
    note: str = ""                  # e.g. "second best: head_to_head (0.61)"


@dataclass
class ExtractionResult:
    """Output of Part 1's entity extractor for ONE message (no cache involved)."""
    entities: Dict[str, Any] = field(default_factory=dict)       # slot -> value (see SLOTS)
    ambiguous: Dict[str, List[Any]] = field(default_factory=dict)  # slot -> candidate values (>1 match)
    numeric: Dict[str, float] = field(default_factory=dict)       # optional pre-race hints: grid, quali_position, round, driver_age...
    n_content: Optional[int] = None   # tokens NOT explained by entities / stop words (0 => "And in 2020?" / "What about Norris?")
    pronoun: bool = False             # message uses he/she/they/his/their...


@dataclass
class GraphPayload:
    """Optional subgraph returned with a retrieval, for the drawing + node/edge tables.
    nodes: [{"id": "Driver:1", "label": "Driver", "caption": "Lewis Hamilton", "props": {...}}]
    edges: [{"source": "Result:10", "target": "Driver:1", "type": "BY_DRIVER"}]"""
    nodes: List[Dict[str, Any]] = field(default_factory=list)
    edges: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class RetrievalResult:
    template: str
    cypher: str
    params: Dict[str, Any]
    rows: List[Dict[str, Any]]
    graph: Optional[GraphPayload] = None    # None -> non-graphical result (a number, a list of values)
    scope_note: str = ""                    # what the figures cover / exclude (goes into the prompt)


@dataclass
class LLMResult:
    model: str
    text: str = ""
    prompt: str = ""
    latency_s: float = 0.0
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    error: Optional[str] = None             # any failure -> the UI shows only "API connection error"


@dataclass
class PredictionResult:
    """Part 2's predictor output for one scored row."""
    probability: float
    label: str                              # "podium" | "not podium"
    threshold: float
    contributions: Dict[str, float]         # feature -> signed local SHAP (probability scale)
    base_value: float = 0.0
    explainer: str = "SHAP"
    figure: Any = None                      # optional matplotlib Figure of the local explanation
    notes: List[str] = field(default_factory=list)


API_ERROR_TEXT = "API connection error"
NO_DATA_TEXT = "The knowledge graph has no data for that question."
NO_TEMPLATE_TEXT = ("I can't look that up with those details. Try adding or changing the driver, team, "
                    "Grand Prix or season.")
OUT_OF_SCOPE_TEXT = ("I don't have the knowledge to answer that. I can answer Formula 1 questions that "
                     "the knowledge graph covers (drivers, constructors, races, circuits, qualifying, "
                     "pit stops and seasons) and run the podium predictor.")
