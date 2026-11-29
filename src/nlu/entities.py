"""Entity extraction (Section 1.b): drivers, constructors, circuits, races (GP name + year), seasons/year ranges.

Gazetteers are built from the Milestone 1 Ergast CSVs (drivers, constructors, circuits, races, results).
Ids returned are the Ergast ids (driverId, constructorId, circuitId, raceId): map them to the graph
properties used in Milestone 2 when parameterising Cypher.
"""
from __future__ import annotations
import copy, re, unicodedata
from dataclasses import dataclass, field
from pathlib import Path
import pandas as pd

YEAR_RE = re.compile(r"^(19[5-9]\d|20[0-3]\d)$")
PRONOUNS = {"he", "him", "his", "she", "her", "they", "them", "their"}
GENERIC_CONS = {"f1", "team", "racing", "cars", "motors", "gp"}
GENERIC_CIRC = {"circuit", "international", "autodromo", "autodrome", "grand", "prix", "de", "di", "du", "of", "the", "street"}
STOP_SINGLE = set("""will best most first last new may points race win wins won pole grid fast lap laps team drive driver
season who what when where which how many much did does the and for with from than more less then after before about also
been have has had him his her she they them their got get can are was were top big one two three per all any out off not
yes time times long good bad own way key old low high prix grand""".split())
FOLLOWUP_STOP = set("""and what about how in for the of then same also now so ok okay whats is it there he him his she they
them their at during over on a an to from between before after since until up with vs versus or""".split())
CONS_ALIASES = {  # alias -> constructorRef (Ergast); unknown refs are skipped
    "redbull": "red_bull", "red bull racing": "red_bull", "rbr": "red_bull", "mercedes amg": "mercedes",
    "merc": "mercedes", "scuderia ferrari": "ferrari", "alpine f1": "alpine", "haas f1": "haas",
    "aston": "aston_martin", "racing point": "racing_point", "force india": "force_india",
    "toro rosso": "toro_rosso", "alpha tauri": "alphatauri", "alfa romeo": "alfa", "alfa": "alfa",
    "rb f1": "rb", "visa cash app rb": "rb", "mclaren": "mclaren", "maclaren": "mclaren",
}
CIRC_ALIASES = {  # alias -> circuitRef
    "cota": "americas", "austin": "americas", "monte carlo": "monaco", "barcelona": "catalunya",
    "singapore": "marina_bay", "sao paulo": "interlagos", "red bull ring": "red_bull_ring",
    "spielberg": "red_bull_ring", "austria": "red_bull_ring", "spa francorchamps": "spa",
    "abu dhabi": "yas_marina", "mexico city": "rodriguez", "melbourne": "albert_park",
}
PLACEHOLDER = {"driver": "driver", "constructor": "team", "circuit": "circuit", "race": "grand prix", "year": "year"}


def norm(text: str) -> str:
    t = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    t = re.sub(r"['’]s\b", "", t)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", t)).strip()


def _strip(key: str, generic: set) -> str:
    return " ".join(w for w in key.split() if w not in generic)


@dataclass
class Entities:
    drivers: list = field(default_factory=list)       # [{"driverId","name"}]
    constructors: list = field(default_factory=list)  # [{"constructorId","name"}]
    circuits: list = field(default_factory=list)      # [{"circuitId","name"}]
    race: dict | None = None                          # {"name","year","raceId"} (year/raceId may be None)
    season: int | None = None                         # single year
    year_from: int | None = None                      # inclusive range bounds ("before 2020" -> year_to=2019)
    year_to: int | None = None
    pronoun: bool = False
    ambiguous: list = field(default_factory=list)     # [{"type","key","text","candidates":[{"id","name"}]}]
    masked: str = ""                                  # normalised text with entity placeholders (for embeddings)
    n_content: int = 0                                # tokens not explained by entities/stop words

    def has_year(self): return any(v is not None for v in (self.season, self.year_from, self.year_to))
    def has_entity(self): return bool(self.drivers or self.constructors or self.circuits or self.race or self.has_year())

    def summary(self) -> dict:
        """Readable form shown in the UI cache panel / logs."""
        s = {"driver": [d["name"] for d in self.drivers] or None,
             "constructor": [c["name"] for c in self.constructors] or None,
             "circuit": [c["name"] for c in self.circuits] or None,
             "race": (f'{self.race["name"]} {self.race.get("year") or ""}'.strip() if self.race else None),
             "season": self.season, "year_from": self.year_from, "year_to": self.year_to}
        return {k: v for k, v in s.items() if v is not None}

    def params(self) -> dict:
        """Flat parameter dict for Cypher templates (use as query parameters, never string-concatenate)."""
        return {"driver_ids": [d["driverId"] for d in self.drivers],
                "constructor_ids": [c["constructorId"] for c in self.constructors],
                "circuit_ids": [c["circuitId"] for c in self.circuits],
                "race_id": (self.race or {}).get("raceId"), "race_name": (self.race or {}).get("name"),
                "season": self.season, "year_from": self.year_from, "year_to": self.year_to}


def _read(path: Path, **kw) -> pd.DataFrame:
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, na_values=["\\N"], encoding=enc, **kw)
        except UnicodeDecodeError:
            continue
    raise


class EntityExtractor:
    def __init__(self, data_dir: str | Path):
        d = Path(data_dir)
        drv, con, cir, rac = (_read(d / f) for f in ("drivers.csv", "constructors.csv", "circuits.csv", "races.csv"))
        self.gaz: dict[str, dict[str, set]] = {}
        self.drivers = {int(r.driverId): {"driverId": int(r.driverId), "name": f"{r.forename} {r.surname}"} for r in drv.itertuples()}
        self.cons = {int(r.constructorId): {"constructorId": int(r.constructorId), "name": r.name} for r in con.itertuples()}
        self.circs = {int(r.circuitId): {"circuitId": int(r.circuitId), "name": r.name} for r in cir.itertuples()}
        for r in drv.itertuples():
            self._add(norm(f"{r.forename} {r.surname}"), "driver", int(r.driverId))
            self._add(norm(r.surname), "driver", int(r.driverId))
        cref = {r.constructorRef: int(r.constructorId) for r in con.itertuples()}
        for r in con.itertuples():
            for k in {norm(r.name), _strip(norm(r.name), GENERIC_CONS)}:
                self._add(k, "constructor", int(r.constructorId)); self._add(k.replace(" ", ""), "constructor", int(r.constructorId))
        for a, ref in CONS_ALIASES.items():
            if ref in cref: self._add(norm(a), "constructor", cref[ref]); self._add(norm(a).replace(" ", ""), "constructor", cref[ref])
        circref = {r.circuitRef: int(r.circuitId) for r in cir.itertuples()}
        for r in cir.itertuples():
            for k in {norm(r.name), _strip(norm(r.name), GENERIC_CIRC), norm(r.location), norm(r.circuitRef.replace("_", " "))}:
                self._add(k, "circuit", int(r.circuitId))
        for a, ref in CIRC_ALIASES.items():
            if ref in circref: self._add(norm(a), "circuit", circref[ref])
        self.race_stems, self.race_ids = {}, {}
        for r in rac.itertuples():
            self.race_stems[_strip(norm(r.name), {"grand", "prix"})] = r.name
            self.race_ids[(r.name, int(r.year))] = int(r.raceId)
        self.d_years, self.c_years = {}, {}
        rp = d / "results.csv"
        if rp.exists():
            res = _read(rp, usecols=["raceId", "driverId", "constructorId"]).merge(rac[["raceId", "year"]], on="raceId")
            for k, g in res.groupby("driverId")["year"]: self.d_years[int(k)] = set(g.astype(int))
            for k, g in res.groupby("constructorId")["year"]: self.c_years[int(k)] = set(g.astype(int))

    def _add(self, key, typ, ident):
        if key: self.gaz.setdefault(key, {}).setdefault(typ, set()).add(ident)

    # ---------------------------------------------------------------- years
    @staticmethod
    def _years(tokens):
        idx = [i for i, t in enumerate(tokens) if YEAR_RE.match(t)]
        ys = [int(tokens[i]) for i in idx]
        if not ys: return None, None, None, idx
        if len(set(ys)) >= 2: return None, min(ys), max(ys), idx
        y, prev = ys[0], " ".join(tokens[max(0, idx[0] - 2):idx[0]])
        if re.search(r"(before|prior to)$", prev): return None, None, y - 1, idx
        if re.search(r"(until|up to|through|thru|till)$", prev): return None, None, y, idx
        if re.search(r"after$", prev): return None, y + 1, None, idx
        if re.search(r"(since|from)$", prev): return None, y, None, idx
        return y, None, None, idx

    def _filter(self, typ, ids, yrs):
        """Disambiguate by who/what was active in the mentioned years (e.g. 'Schumacher 2021' -> Mick)."""
        table = self.d_years if typ == "driver" else self.c_years
        if len(ids) < 2 or not yrs or not table: return sorted(ids)
        keep = [i for i in ids if table.get(i, set()) & yrs]
        return sorted(keep) if keep else sorted(ids)

    def _race(self, name, year):
        return {"name": name, "year": year, "raceId": self.race_ids.get((name, year)) if year else None}

    # ------------------------------------------------------------- extract
    def extract(self, text: str, forced: dict | None = None) -> Entities:
        """forced: {normalised surface text: driverId} to apply answers to earlier clarification questions."""
        tokens = norm(text).split()
        n, used, kinds = len(tokens), [False] * len(tokens), [None] * len(tokens)
        ents = Entities(pronoun=any(t in PRONOUNS for t in tokens))
        season, y_from, y_to, yidx = self._years(tokens)
        ents.season, ents.year_from, ents.year_to = season, y_from, y_to
        for i in yidx: used[i], kinds[i] = True, "year"
        lo = season or y_from or 1950; hi = season or y_to or 2024
        yrs = set(range(lo, hi + 1)) if (season or y_from or y_to) else set()
        # 1) race by Grand Prix name: "<stem> grand prix" / "<stem> gp"
        for i in range(n):
            end = i + 2 if tokens[i:i + 2] == ["grand", "prix"] else i + 1 if tokens[i] in ("gp", "grandprix") else None
            if end is None: continue
            for k in (3, 2, 1):
                stem = " ".join(tokens[max(0, i - k):i])
                if i - k >= 0 and stem in self.race_stems and not any(used[i - k:i]):
                    for j in range(i - k, end): used[j], kinds[j] = True, "race"
                    ents.race = self._race(self.race_stems[stem], season); break
        # 2) gazetteer n-grams, longest first
        found = []
        for ln in (4, 3, 2, 1):
            for i in range(n - ln + 1):
                if any(used[i:i + ln]): continue
                key = " ".join(tokens[i:i + ln])
                if key not in self.gaz or (ln == 1 and (key in STOP_SINGLE or len(key) < 2)): continue
                types = self.gaz[key]
                typ = next(t for t in ("constructor", "circuit", "driver") if t in types)
                for j in range(i, i + ln): used[j], kinds[j] = True, typ
                found.append((i, typ, key, types[typ]))
        for i, typ, key, ids in sorted(found):
            ids = {forced[key]} if typ == "driver" and forced and key in forced else self._filter(typ, ids, yrs)
            if len(ids) > 1:
                pool = {"driver": self.drivers, "constructor": self.cons, "circuit": self.circs}[typ]
                ents.ambiguous.append({"type": typ, "key": key, "text": key,
                                       "candidates": [{"id": int(x), "name": pool[x]["name"]} for x in ids]})
                continue
            x = int(next(iter(ids)))
            lst, rec = {"driver": (ents.drivers, self.drivers), "constructor": (ents.constructors, self.cons),
                        "circuit": (ents.circuits, self.circs)}[typ]
            if rec[x] not in lst: lst.append(rec[x])
        if ents.race and ents.season is None and ents.race.get("year"): ents.season = ents.race["year"]
        # masked text for the embedding model + content-token count for follow-up detection
        out, last = [], None
        for t, k in zip(tokens, kinds):
            if k is None: out.append(t); last = None
            elif k != last: out.append(PLACEHOLDER[k]); last = k
        ents.masked = " ".join(out)
        ents.n_content = sum(1 for t, k in zip(tokens, kinds) if k is None and t not in FOLLOWUP_STOP)
        return ents

    # --------------------------------------------------------------- cache
    def merge(self, new: Entities, cache: Entities | None) -> Entities:
        """Follow-up logic: keep cached slots, replace only the slots the new message names."""
        if cache is None: return copy.deepcopy(new)
        out = copy.deepcopy(cache)
        for slot in ("drivers", "constructors", "circuits"):
            if getattr(new, slot): setattr(out, slot, getattr(new, slot))
        if new.has_year():
            out.season, out.year_from, out.year_to = new.season, new.year_from, new.year_to
            if out.race and not new.race and new.season: out.race = self._race(out.race["name"], new.season)
        if new.race:
            out.race = new.race
            if new.race.get("year"): out.season, out.year_from, out.year_to = new.race["year"], None, None
        out.pronoun, out.ambiguous, out.masked, out.n_content = new.pronoun, new.ambiguous, new.masked, new.n_content
        return out
