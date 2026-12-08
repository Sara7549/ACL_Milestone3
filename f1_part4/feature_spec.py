"""
Manual pre-race input for the Milestone 1 podium model (brief section 4.a.2).

The model expects 34 features. The form asks for 30 RAW inputs and DERIVES 5 features with exactly the
rules of Milestone 1 (notebook Part 4.4 / Part 9 `_complete_derived`), so the user can never enter an
inconsistent derived value:

    grid_frac = grid_clean / field_size          quali_filled = quali_position
    quali_missing = 0                            grid_minus_quali = grid_clean - quali_position
    grid_penalised = 1 if grid_minus_quali > 0
(grid_zero_flag is the pit-lane checkbox; both *_points_frac fields are entered directly.)

Valid ranges (justified from the Milestone 2 CSVs, results.csv / races.csv / drivers.csv, 1950-2024):
  * field_size: 18-24 in every race since 1996 (CSV max 24); we allow 10-26 for small/future grids.
  * grid / quali position: 1..field_size (a pit-lane start is recoded to largest slot + 1, as in M1 2.6c).
  * round: 1-24 (24 rounds is the most in the data).
  * driver_age: 17-60 (CSV: youngest 17.5, oldest 58.8 on race day).
  * career starts <= 450 (CSV max 404); circuit starts <= 25 (CSV max 21); wins before a race <= 24.
  * driver season points <= 700 (CSV max 530 in a season); constructor points <= 1200.
  * 5-race window features: shares in [0, 1]; drv_n_prior is derived from career starts; tmlin_n_prior = earlier team entries (up to about 1100)".
Cross-field rules (consistency) are in `validate`.
A missing value or an out-of-range value is refused with a message and NO probability is returned.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

# Order and names are exactly FEATS of the Milestone 1 notebook (34 features).
MODEL_FEATURES = [
    "grid_clean", "grid_zero_flag", "grid_frac", "team_best_grid", "team_mean_grid",
    "quali_filled", "quali_missing", "grid_minus_quali", "grid_penalised",
    "drv_podium_l5", "drv_pos_frac_l5", "drv_points_share_l5", "drv_dnf_l5", "drv_n_prior",
    "drv_career_starts_prior", "drv_circuit_starts_prior", "drv_circuit_podiums_prior",
    "tmlin_podium_l5", "tmlin_pos_frac_l5", "tmlin_points_share_l5", "tmlin_dnf_l5", "tmlin_n_prior",
    "ds_points_before", "ds_pos_before", "ds_wins_before", "ds_points_frac",
    "cs_points_before", "cs_pos_before", "cs_wins_before", "cs_points_frac",
    "field_size", "round", "is_home_race", "driver_age",
]
assert len(MODEL_FEATURES) == 34


@dataclass(frozen=True)
class Field:
    name: str
    label: str
    kind: str                 # "int" | "float" | "bool"
    lo: float
    hi: float
    default: float
    group: str
    help: str
    unit: str = ""
    step: float = 1.0
    alias: str = ""           # key a chat message can supply (ExtractionResult.numeric)


F = Field
FIELDS: List[Field] = [
    # ---- race context ----
    F("round", "Round of the season", "int", 1, 24, 10, "Race context", "Race number in the calendar (1 = season opener).", "", 1, "round"),
    F("field_size", "Cars on the grid", "int", 10, 26, 20, "Race context", "Number of cars that start the race (18-24 since 1996).", "cars", 1, "field_size"),
    F("is_home_race", "Home race for the driver", "bool", 0, 1, 0, "Race context", "Tick if the circuit is in the driver's own country."),
    F("driver_age", "Driver age on race day", "float", 17, 60, 28, "Race context", "In years (17.5 to 58.8 in the data).", "years", 0.1, "driver_age"),
    # ---- grid & qualifying ----
    F("grid_clean", "Starting grid slot", "int", 1, 27, 5, "Grid & qualifying", "1 = pole. For a pit-lane start enter the back slot (largest slot + 1, about the number of cars) and tick the box below.", "", 1, "grid"),
    F("grid_zero_flag", "Starts from the pit lane", "bool", 0, 1, 0, "Grid & qualifying", "Tick if the driver starts from the pit lane (grid 0 in the raw data)."),
    F("quali_position", "Qualifying position", "int", 1, 26, 5, "Grid & qualifying", "Where the driver qualified. Differs from the grid slot after a grid penalty.", "", 1, "quali_position"),
    F("team_best_grid", "Team's best grid slot", "int", 1, 27, 3, "Grid & qualifying", "Best starting slot of the two cars of this team in this race (<= own slot).", "", 1),
    F("team_mean_grid", "Team's average grid slot", "float", 1, 27, 6, "Grid & qualifying", "Average starting slot of the team's cars in this race.", "", 0.5),
    # ---- driver form (last 5 races before this one) ----
    # F("drv_n_prior", "Races in driver's form window", "int", 0, 5, 5, "Driver form (last 5 races)", "How many of the last 5 races the driver has data for (fewer early in a career).", "races", 1),
    F("drv_podium_l5", "Driver: podium share", "float", 0, 1, 0.2, "Driver form (last 5 races)", "Share of the last 5 races finished on the podium (0.4 = 2 of 5).", "0-1", 0.05),
    F("drv_pos_frac_l5", "Driver: average finish (fraction of field)", "float", 0, 1, 0.4, "Driver form (last 5 races)", "Average finishing position divided by field size. 0 = always first, 1 = always last.", "0-1", 0.05),
    F("drv_points_share_l5", "Driver: points share", "float", 0, 1, 0.2, "Driver form (last 5 races)", "Points scored divided by the points available in those races.", "0-1", 0.05),
    F("drv_dnf_l5", "Driver: did-not-finish share", "float", 0, 1, 0.1, "Driver form (last 5 races)", "Share of the last 5 races not finished (crash, failure, disqualification).", "0-1", 0.05),
    F("drv_career_starts_prior", "Driver: career starts so far", "int", 0, 450, 80, "Driver history", "Grands Prix started before this one (the most in the data is 404).", "races", 1),
    F("drv_circuit_starts_prior", "Driver: starts at this circuit", "int", 0, 25, 4, "Driver history", "Times the driver has started a race at this circuit before (max 21 in the data).", "races", 1),
    F("drv_circuit_podiums_prior", "Driver: podiums at this circuit", "int", 0, 25, 0, "Driver history", "Podiums at this circuit before this race (cannot exceed starts here).", "podiums", 1),
    # ---- team form ----
    F("tmlin_n_prior", "Team: earlier race entries on record", "int", 0, 1200, 124, "Team form (last 5 races)", "How many race entries the team has had before this one, counting both cars (median 124 in the data).", "entries", 1),
    # F("tmlin_n_prior", "Races in team's form window", "int", 0, 5, 5, "Team form (last 5 races)", "How many of the last 5 races the team has data for.", "races", 1),
    F("tmlin_podium_l5", "Team: podium share", "float", 0, 1, 0.2, "Team form (last 5 races)", "Share of the team's last 5 race entries that ended on the podium.", "0-1", 0.05),
    F("tmlin_pos_frac_l5", "Team: average finish (fraction of field)", "float", 0, 1, 0.4, "Team form (last 5 races)", "Average finishing position / field size. 0 = best, 1 = worst.", "0-1", 0.05),
    F("tmlin_points_share_l5", "Team: points share", "float", 0, 1, 0.2, "Team form (last 5 races)", "Team points divided by points available in those races.", "0-1", 0.05),
    F("tmlin_dnf_l5", "Team: did-not-finish share", "float", 0, 1, 0.1, "Team form (last 5 races)", "Share of the team's last 5 race entries not finished.", "0-1", 0.05),
    # ---- standings before the race ----
    F("ds_points_before", "Driver championship points", "float", 0, 700, 60, "Standings before the race", "Points before this race (0 at round 1; at most 530 in a season in the data).", "pts", 1),
    F("ds_pos_before", "Driver championship position", "int", 1, 40, 8, "Standings before the race", "Position in the drivers' table before this race (at round 1 use your best estimate).", "", 1),
    F("ds_wins_before", "Driver wins this season", "int", 0, 24, 0, "Standings before the race", "Wins this season before this race (cannot exceed round - 1).", "wins", 1),
    F("ds_points_frac", "Driver points vs leader", "float", 0, 1, 0.3, "Standings before the race", "Own points divided by the leader's points (1 = the leader, 0 = no points).", "0-1", 0.05),
    F("cs_points_before", "Constructor championship points", "float", 0, 1200, 90, "Standings before the race", "The team's points before this race.", "pts", 1),
    F("cs_pos_before", "Constructor championship position", "int", 1, 15, 4, "Standings before the race", "Position in the constructors' table before this race.", "", 1),
    F("cs_wins_before", "Constructor wins this season", "int", 0, 24, 0, "Standings before the race", "Team wins this season before this race (cannot exceed round - 1).", "wins", 1),
    F("cs_points_frac", "Constructor points vs leader", "float", 0, 1, 0.3, "Standings before the race", "Team points divided by the leading team's points.", "0-1", 0.05),
]
FIELD_BY_NAME = {f.name: f for f in FIELDS}
GROUPS: List[str] = list(dict.fromkeys(f.group for f in FIELDS))
DEFAULTS: Dict[str, float] = {f.name: f.default for f in FIELDS}


def _num(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None if v is None else float(v)
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def validate(values: Dict[str, Any]) -> Tuple[Dict[str, float], List[str]]:
    """Check one set of raw form values. Returns (clean numeric values, error messages).
    If `errors` is not empty the caller must NOT score the row."""
    errors: List[str] = []
    clean: Dict[str, float] = {}
    for f in FIELDS:
        raw = values.get(f.name)
        x = _num(raw)
        if x is None:
            errors.append(f"{f.label}: a value is required (leave nothing empty).")
            continue
        if f.kind == "int" and abs(x - round(x)) > 1e-9:
            errors.append(f"{f.label}: must be a whole number (got {x:g}).")
            continue
        if f.kind == "bool" and x not in (0.0, 1.0):
            errors.append(f"{f.label}: must be yes or no.")
            continue
        if not (f.lo <= x <= f.hi):
            errors.append(f"{f.label}: {x:g} is outside the valid range {f.lo:g} to {f.hi:g}"
                          + (f" {f.unit}" if f.unit and f.unit != '0-1' else "") + ".")
            continue
        clean[f.name] = float(round(x)) if f.kind == "int" else float(x)
    if errors:
        return clean, errors   # cross-checks need valid numbers first

    c = clean
    pit = bool(c["grid_zero_flag"])
    if c["grid_clean"] > c["field_size"] + (1 if pit else 0):
        errors.append(f"Starting grid slot ({c['grid_clean']:g}) cannot be larger than the cars on the grid ({c['field_size']:g})"
                      + ("" if pit else " (a pit-lane start sits at the back; tick 'Starts from the pit lane')") + ".")
    if pit and c["grid_clean"] < c["field_size"] - 1:
        errors.append("Pit-lane start: the grid slot must be at the back (largest slot + 1, i.e. about the number of cars), as in the Milestone 1 recode.")
    if c["quali_position"] > c["field_size"]:
        errors.append(f"Qualifying position ({c['quali_position']:g}) cannot be larger than the cars on the grid ({c['field_size']:g}).")
    if c["team_best_grid"] > c["grid_clean"]:
        errors.append("Team's best grid slot cannot be worse than the driver's own slot (the team's best includes this car).")
    if c["team_best_grid"] > c["team_mean_grid"] + 1e-9:
        errors.append("Team's best grid slot cannot be larger than the team's average grid slot.")
    if c["team_mean_grid"] > c["field_size"] + 1:
        errors.append("Team's average grid slot cannot exceed the number of grid slots.")
    if c["drv_circuit_podiums_prior"] > c["drv_circuit_starts_prior"]:
        errors.append("Podiums at this circuit cannot exceed starts at this circuit.")
    if c["drv_circuit_starts_prior"] > c["drv_career_starts_prior"]:
        errors.append("Starts at this circuit cannot exceed career starts.")
    # if c["drv_n_prior"] > c["drv_career_starts_prior"]:
    #     errors.append("Races in the driver's form window cannot exceed career starts.")
    for pre, label in (("ds", "Driver"), ("cs", "Constructor")):
        if c[f"{pre}_wins_before"] > c["round"] - 1:
            errors.append(f"{label} wins this season ({c[f'{pre}_wins_before']:g}) cannot exceed the races already run (round - 1 = {c['round'] - 1:g}).")
        if c[f"{pre}_points_before"] == 0 and c[f"{pre}_points_frac"] > 0:
            errors.append(f"{label} points vs leader must be 0 when the {label.lower()} has 0 points.")
        if c[f"{pre}_points_before"] > 0 and c[f"{pre}_points_frac"] == 0:
            errors.append(f"{label} points vs leader cannot be 0 when the {label.lower()} has points.")
    if c["ds_pos_before"] == 1 and c["ds_points_before"] > 0 and abs(c["ds_points_frac"] - 1) > 1e-9:
        errors.append("The championship leader (position 1) must have 'points vs leader' = 1.")
    if c["cs_pos_before"] == 1 and c["cs_points_before"] > 0 and abs(c["cs_points_frac"] - 1) > 1e-9:
        errors.append("The leading constructor (position 1) must have 'points vs leader' = 1.")
    if c["ds_pos_before"] > 1 and c["ds_points_frac"] >= 1:
        errors.append("Only the championship leader can have 'points vs leader' = 1.")
    if c["cs_pos_before"] > 1 and c["cs_points_frac"] >= 1:
        errors.append("Only the leading constructor can have 'points vs leader' = 1.")
    return clean, errors


def to_model_row(clean: Dict[str, float]) -> Dict[str, float]:
    """Raw validated inputs -> the 34 model features (derived fields as in Milestone 1)."""
    row = dict(clean)
    row["drv_n_prior"] = row["drv_career_starts_prior"]
    q = row.pop("quali_position")
    row["quali_filled"] = q
    row["quali_missing"] = 0.0
    row["grid_minus_quali"] = row["grid_clean"] - q
    row["grid_penalised"] = float(row["grid_minus_quali"] > 0)
    row["grid_frac"] = row["grid_clean"] / row["field_size"]
    return {k: float(row[k]) for k in MODEL_FEATURES}


def prefill_from_chat(entities: Dict[str, Any], numeric: Dict[str, float]) -> Dict[str, Any]:
    """Chat message -> prediction form.

    `supplied` = fields the message actually named (shown normally). Every other field gets a default
    (shown in gray). Defaults that depend on a supplied value are kept consistent with it, so the
    prefilled form is never refused by its own cross-checks:
      * qualifying position defaults to the grid slot (no grid penalty assumed),
      * team's best/average grid default to values <= the driver's own slot,
      * cars on the grid default to at least the grid slot.
    """
    supplied: Dict[str, float] = {}
    for f in FIELDS:
        if f.alias and f.alias in numeric:
            supplied[f.name] = numeric[f.alias]
    base = dict(DEFAULTS)
    grid = supplied.get("grid_clean")
    if "field_size" not in supplied and grid is not None:
        base["field_size"] = max(base["field_size"], grid)
    if grid is not None:
        if "quali_position" not in supplied:
            base["quali_position"] = min(grid, base["field_size"])
        base["team_best_grid"] = min(base["team_best_grid"], grid)
        base["team_mean_grid"] = max(base["team_best_grid"], min(base["team_mean_grid"], grid + 3))
    ctx = {k: entities[k] for k in ("driver", "constructor", "circuit", "gp", "year") if k in entities}
    return {"values": {**base, **supplied}, "baseline": base, "supplied": sorted(supplied), "context": ctx}
