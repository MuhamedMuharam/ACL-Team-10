"""Entity extraction: drivers, constructors, circuits, races (Grand Prix name + year), seasons and year ranges.

Names are matched against gazetteers built from the same CSVs the graph was built from, so every match
carries the graph id (driverId, constructorId, circuitId, raceId).

  drivers       full name, surname, driverRef ("max_verstappen"), a few nicknames ("checo")
  constructors  name, constructorRef, compact form ("redbull", "astonmartin"), aliases ("mercedes amg", "merc")
  circuits      circuit name, circuitRef, city / location ("monza", "spa", "austin"), a few aliases ("cota")
  races         "<name> grand prix" / "<name> gp" + a year
  years         "in 2021", "2014-2021", "between 2014 and 2021", "from 2014 to 2021", "before 2020", "since 2015"

Ambiguity (e.g. "Schumacher" = Michael, Ralf or Mick): candidates are first narrowed to drivers who raced
in the question's year range; if more than one is left the mention is returned as ambiguous and the app asks.
One exception, documented in the README: if one candidate has at least 10x the race entries of every other
(e.g. Lewis vs. Duncan Hamilton, 356 vs. 5), that driver is taken and the assumption is shown in the trace.
"""
import difflib
import os
import re
import unicodedata
from dataclasses import dataclass, field

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO, "data")
YEAR_MIN, YEAR_MAX = 1950, 2024
DOMINANCE = 10

CONSTRUCTOR_ALIASES = {
    "mercedes amg": 131, "mercedes-amg": 131, "amg": 131, "merc": 131, "silver arrows": 131,
    "scuderia ferrari": 6, "red bull racing": 9, "rbr": 9, "aston": 117, "alpine": 214, "haas": 210,
    "alpha tauri": 213, "toro rosso": 5, "racing bulls": 215, "visa cash app rb": 215, "vcarb": 215,
    "alfa": 51, "kick sauber": 15, "stake": 15, "force india": 10, "racing point": 211,
}
CIRCUIT_ALIASES = {
    "spa francorchamps": 13, "spa-francorchamps": 13, "cota": 69, "circuit of the americas": 69,
    "abu dhabi": 24, "yas marina": 24, "singapore": 15, "lusail": 78, "losail": 78, "barcelona": 4, "catalunya": 4,
    "montreal": 7, "mexico city": 32, "sao paulo": 18, "interlagos": 18, "jeddah": 77, "red bull ring": 70,
    "spielberg": 70, "albert park": 1, "melbourne": 1, "silverstone": 9, "monza": 14, "monaco": 6, "monte carlo": 6,
    "zandvoort": 39, "suzuka": 22, "imola": 21, "baku": 73, "miami": 79, "las vegas": 80, "hungaroring": 11,
    "budapest": 11, "sakhir": 3, "shanghai": 17, "portimao": 75, "mugello": 76, "sochi": 71, "hockenheim": 10,
    "nurburgring": 20, "istanbul": 5, "sepang": 2, "magny cours": 8, "paul ricard": 34, "le castellet": 34,
}
# circuitRefs that are also common words or driver names: not used as circuit names on their own
SKIP_CIRCUIT_REFS = {"villeneuve", "george", "galvez", "rodriguez", "ricard", "americas", "phoenix", "riverside",
                     "detroit", "dallas", "essarts", "reims", "lemans"}
TYPO_CUTOFF = 0.84
# ordinary words that look like a name with one letter changed; never offered as typo suggestions
COMMON_WORDS = {"points", "season", "seasons", "podium", "podiums", "finish", "finished", "result", "results", "driver",
                "drivers", "races", "teams", "career", "about", "which", "where", "there", "their", "these", "those",
                "against", "between", "before", "after", "since", "until", "during", "always", "often", "pole", "poles",
                "qualifying", "stops", "average", "grand", "prix", "circuit", "track", "championship", "title", "titles",
                "constructor", "constructors", "winner", "winners", "victory", "victories", "fastest", "slowest", "first",
                "second", "third", "times", "record", "standings", "teammate", "teammates", "compare", "versus",
                "reliable", "reliability", "retire", "retired", "retirements", "started", "starting", "position",
                "positions", "places", "gained", "lineup", "calendar", "rounds", "profile", "nationality", "number",
                "predict", "prediction", "chance", "chances", "model", "likely", "would", "could", "should", "might",
                "think", "world", "champion", "champions", "scored", "score", "total", "overall", "history", "ever",
                "better", "faster", "slower",
                "please", "thanks", "thank", "never", "cheers", "sorry", "hello", "great", "again", "cancel", "drove", "racing", "raced", "monza", "spain", "france", "italy", "japan", "brazil", "mexico", "canada", "austria", "britain"}
# words ending in s that are not a plural of a name
NOT_PLURAL_NAMES = {"williams", "mercedes", "jones", "hughes", "reims", "lewis", "james", "rhodes", "brooks", "boss",
                    "mass", "moss", "bless", "lines", "hills", "phillips"}
DRIVER_ALIASES = {"checo": ("perez", "sergio"), "kimi": ("raikkonen", "kimi"), "lewis": ("hamilton", "lewis"),
                  "seb vettel": ("vettel", "sebastian"), "nando": ("alonso", "fernando")}
# surnames / driverRefs that are ordinary words in questions ("which driver ...", "may", "speed"): only the
# driver's full name matches them
SKIP_SURNAMES = {"driver", "may", "love", "rose", "ward", "said", "speed", "pace", "cross", "south", "stuck", "mass",
                 "ball", "green", "gamble", "sharp", "field", "force", "lewis", "grim", "courage", "hall", "bell",
                 "brown", "fry", "duke", "cannon", "craft", "gaze", "palm", "pic", "ide", "pon", "james", "george",
                 "martin", "jean", "oliver", "simon", "herbert", "lawrence", "duncan", "scott", "said"}


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"'s\b", "", s)
    s = re.sub(r"\bgp\b", "grand prix", s)
    s = re.sub(r"[^a-z0-9\- ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@dataclass
class Mention:
    text: str
    type: str                  # driver | constructor | circuit | race_name
    candidates: list           # ids (race_name: the normalised race name)
    start: int = 0
    note: str = ""


@dataclass
class Entities:
    drivers: list = field(default_factory=list)          # resolved driverIds, in order of mention
    constructor: int = None
    circuit: int = None
    race_name: str = None
    year_from: int = None
    year_to: int = None
    years: list = field(default_factory=list)              # every year mentioned
    ambiguous: list = field(default_factory=list)          # Mention objects with >1 candidate left
    notes: list = field(default_factory=list)              # assumptions shown in the trace
    pronoun: bool = False                                  # he / his / him / they ...
    unknown_race: str = None                               # "martian grand prix": a GP name that is not in the data

    def named_slots(self):
        s = set()
        if self.drivers: s.add("driver")
        if len(self.drivers) > 1: s.add("driver2")
        if self.constructor is not None: s.add("constructor")
        if self.circuit is not None: s.add("circuit")
        if self.race_name: s.add("race")
        if self.year_from is not None: s.add("years")
        return s


class EntityExtractor:
    def __init__(self, data_dir=DATA):
        d = pd.read_csv(f"{data_dir}/drivers.csv", na_values=[r"\N"], keep_default_na=False)
        res = pd.read_csv(f"{data_dir}/results.csv", na_values=[r"\N"], keep_default_na=False)
        races = pd.read_csv(f"{data_dir}/races.csv", na_values=[r"\N"], keep_default_na=False)
        cons = pd.read_csv(f"{data_dir}/constructors.csv", na_values=[r"\N"], keep_default_na=False)
        circ = pd.read_csv(f"{data_dir}/circuits.csv", na_values=[r"\N"], keep_default_na=False)
        ry = res.merge(races[["raceId", "year"]], on="raceId")
        self.entries = ry.groupby("driverId").size().to_dict()
        self.constructor_entries = ry.groupby("constructorId").size().to_dict()
        span = ry.groupby("driverId")["year"].agg(["min", "max"])
        self.driver_years = {i: (int(r["min"]), int(r["max"])) for i, r in span.iterrows()}
        self.driver_teams = ry.groupby("driverId")["constructorId"].agg(set).to_dict()
        cspan = ry.groupby("constructorId")["year"].agg(["min", "max"])
        self.constructor_years = {i: (int(r["min"]), int(r["max"])) for i, r in cspan.iterrows()}
        self.driver_name = {r.driverId: f"{r.forename} {r.surname}" for r in d.itertuples()}
        self.constructor_name = dict(zip(cons["constructorId"], cons["name"]))
        self.circuit_name = dict(zip(circ["circuitId"], circ["name"]))
        self.circuit_city = dict(zip(circ["circuitId"], circ["location"]))
        self.races = races[["raceId", "year", "round", "name", "circuitId", "date"]].copy()
        self.races["key"] = self.races["name"].map(norm)

        phrases = {}                               # normalised phrase -> {(type, id)}

        def put(p, typ, i):
            p = norm(p)
            if p and not p.isdigit():
                phrases.setdefault(p, set()).add((typ, i))

        for r in d.itertuples():
            put(f"{r.forename} {r.surname}", "driver", r.driverId)
            if norm(r.surname) not in SKIP_SURNAMES:
                put(r.surname, "driver", r.driverId)
            if str(r.driverRef).replace("_", " ") not in SKIP_SURNAMES:
                put(str(r.driverRef).replace("_", " "), "driver", r.driverId)
        for alias, (surname, forename) in DRIVER_ALIASES.items():
            for i in d.loc[(d["surname"].map(norm) == surname) & (d["forename"].map(norm) == forename), "driverId"]:
                put(alias, "driver", i)
        for r in cons.itertuples():
            put(r.name, "constructor", r.constructorId)
            put(str(r.constructorRef).replace("_", " "), "constructor", r.constructorId)
            put(norm(r.name).replace(" ", ""), "constructor", r.constructorId)
        for a, i in CONSTRUCTOR_ALIASES.items():
            put(a, "constructor", i)
        for r in circ.itertuples():
            put(r.name, "circuit", r.circuitId)
            if r.circuitRef not in SKIP_CIRCUIT_REFS:
                put(str(r.circuitRef).replace("_", " "), "circuit", r.circuitId)
        loc = circ.groupby(circ["location"].map(norm))["circuitId"].apply(list)
        for l, ids in loc.items():
            if len(ids) == 1 and l not in {"california", "nevada", "florida", "kent", "ontario", "quebec", "styria"}:
                put(l, "circuit", ids[0])
        for a, i in CIRCUIT_ALIASES.items():
            phrases[norm(a)] = {p for p in phrases.get(norm(a), set()) if p[0] != "circuit"} | {("circuit", i)}
        for k in self.races["key"].unique():
            put(k, "race_name", k)
            if k.endswith(" grand prix"):
                put(k[: -len(" grand prix")] + " grand prix", "race_name", k)
        self.phrases = phrases
        self.max_len = max(len(p.split()) for p in phrases)
        # one-word names for typo suggestions ("Verstapen" -> "verstappen"); circuits/teams/drivers only
        self.forenames = {norm(f) for f in d["forename"]}            # "Damon" is an answer to "which Hill?", not a typo
        self.single_names = sorted(p for p, c in phrases.items() if " " not in p and len(p) >= 4
                                   and any(t in ("driver", "constructor", "circuit") for t, _ in c))

    # ------------------------------------------------------------------ years
    def years(self, text):
        t = text.lower().replace("–", "-").replace("—", "-")
        yrs = [int(y) for y in re.findall(r"\b(19[5-9]\d|20[0-2]\d)\b", t)]
        # short range "2014-21"
        m = re.search(r"\b(19[5-9]\d|20[0-2]\d)\s*-\s*(\d{2})\b(?!\d)", t)
        if m and not re.search(r"\b(19[5-9]\d|20[0-2]\d)\s*-\s*(19|20)\d{2}", t):
            y1 = int(m.group(1)); y2 = int(str(y1)[:2] + m.group(2))
            return y1, y2, [y1, y2]
        if not yrs:
            if re.search(r"\b(career|all[- ]time|ever|in total|overall|in history)\b", t):
                return YEAR_MIN, YEAR_MAX, []          # "in his career": every season, replaces a cached year
            return None, None, []
        if re.search(r"\b(before|prior to|until|up to|earlier than)\s+(the\s+)?(" + "|".join(map(str, yrs)) + r")", t):
            y = yrs[0]
            return YEAR_MIN, y - 1 if re.search(r"before|prior to|earlier than", t) else y, yrs
        if re.search(r"\b(since|from)\s+(" + "|".join(map(str, yrs)) + r")\b(?!\s*(to|-|and|until|through))", t):
            return yrs[0], YEAR_MAX, yrs
        if re.search(r"\bafter\s+(" + "|".join(map(str, yrs)) + r")", t):
            return yrs[0] + 1, YEAR_MAX, yrs
        if len(yrs) >= 2:
            return min(yrs[:2]), max(yrs[:2]), yrs
        return yrs[0], yrs[0], yrs

    # ------------------------------------------------------------------ names
    def mentions(self, text):
        toks = norm(text).split()
        out, i = [], 0
        while i < len(toks):
            hit = None
            for n in range(min(self.max_len, len(toks) - i), 0, -1):
                p = " ".join(toks[i:i + n])
                if p in self.phrases:
                    hit = (p, n)
                    break
            if not hit:
                # "Hamiltons wins", "Ferraris points": the name without a trailing s (drivers and teams only)
                w = toks[i]
                if len(w) >= 5 and w.endswith("s") and w[:-1] in self.phrases and w not in NOT_PLURAL_NAMES and \
                        {t for t, _ in self.phrases[w[:-1]]} <= {"driver", "constructor"}:
                    hit = (w[:-1], 1)
            if hit:
                p, n = hit
                out.append((p, self.phrases[p], i))
                i += n
            else:
                i += 1
        return out

    def typo_mentions(self, text, covered):
        """Words that are not a name but are very close to one ("Leclarc" -> Leclerc): suggested, never guessed."""
        toks = norm(text).split()
        out = []
        for i, w in enumerate(toks):
            if i in covered or len(w) < 5 or not w.isalpha() or w in COMMON_WORDS or w in self.phrases \
                    or w in self.forenames:
                continue
            if i + 1 < len(toks) and toks[i + 1] == "grand":          # "martian grand prix" is an unknown race, not a typo
                continue
            m = difflib.get_close_matches(w, self.single_names, n=1, cutoff=TYPO_CUTOFF)
            if m:
                out.append((w, m[0], i))
        return out

    def mask(self, text):
        """Text with entity mentions replaced by type placeholders: 'who won the 2019 german grand prix' ->
        'who won the YEAR RACE'. Used by the embedding classifier so names do not drive the similarity."""
        toks = norm(text).split()
        tag = {"driver": "DRIVER", "constructor": "TEAM", "circuit": "CIRCUIT", "race_name": "RACE"}
        spans = {}
        for p, cands, pos in self.mentions(text):
            types = {t for t, _ in cands}
            t = "race_name" if "race_name" in types else ("circuit" if "circuit" in types and len(p.split()) > 1 else
                 "constructor" if "constructor" in types else "circuit" if "circuit" in types else "driver")
            spans[pos] = (len(p.split()), tag[t])
        out, i = [], 0
        while i < len(toks):
            if i in spans:
                n, tg = spans[i]
                out.append(tg); i += n
            else:
                out.append("YEAR" if re.fullmatch(r"(19|20)\d{2}", toks[i]) else toks[i]); i += 1
        return " ".join(out)

    def _resolve_driver(self, p, ids, yf, yt, notes):
        ids = sorted(ids)
        if len(ids) > 1 and yf is not None:
            act = [i for i in ids if self.driver_years.get(i, (0, 0))[1] >= yf and self.driver_years.get(i, (9999, 0))[0] <= yt]
            ids = act or ids
        if len(ids) > 1:
            n = sorted(((self.entries.get(i, 0), i) for i in ids), reverse=True)
            if n[0][0] >= DOMINANCE * max(n[1][0], 1):
                notes.append(f"'{p}' read as {self.driver_name[n[0][1]]} ({n[0][0]} race entries; "
                             f"other {p.title()}s have at most {n[1][0]}). Use the full name for another driver.")
                ids = [n[0][1]]
        return ids

    def extract(self, text):
        e = Entities()
        e.year_from, e.year_to, e.years = self.years(text)
        e.pronoun = bool(re.search(r"\b(he|his|him|himself|she|her|they|their|them)\b", text.lower()))
        seen_drivers, seen_pos = [], {}
        found = self.mentions(text)
        covered = {pos + k for p, _, pos in found for k in range(len(p.split()))}
        for p, cands, pos in found:
            types = {t for t, _ in cands}
            if "race_name" in types:
                e.race_name = next(i for t, i in cands if t == "race_name")
                continue
            if "circuit" in types and len(p.split()) > 1:      # multi-word circuit names beat drivers/teams
                types = {"circuit"}
            if types >= {"constructor", "driver"}:
                # a team named after a person (Brabham, McLaren, Hill, Williams): the one with more race entries wins
                ce = max(self.constructor_entries.get(i, 0) for t, i in cands if t == "constructor")
                de = sum(self.entries.get(i, 0) for t, i in cands if t == "driver")
                types = {"constructor"} if ce >= de else {"driver"}
            if types >= {"constructor", "circuit"}:
                types = {"circuit"}
            if "circuit" in types and "driver" in types:
                types = {"circuit"}
            if types == {"constructor"} or ("constructor" in types and "driver" not in types):
                ids = sorted({i for t, i in cands if t == "constructor"})
                if len(ids) == 1:
                    if e.constructor is not None and e.constructor != ids[0]:
                        # only one team slot: keep the first team named and say so in the trace ("Ferrari vs Mercedes")
                        e.notes.append(f"Two teams named; using {self.constructor_name[e.constructor]}, "
                                       f"ignoring {self.constructor_name[ids[0]]}.")
                    else:
                        e.constructor = ids[0]
                else:
                    e.ambiguous.append(Mention(p, "constructor", ids, pos))
            elif "circuit" in types:
                ids = sorted({i for t, i in cands if t == "circuit"})
                if len(ids) == 1:
                    if e.circuit is not None and e.circuit != ids[0]:
                        # only one circuit slot: keep the first circuit named and say so in the trace ("Monza vs Monaco")
                        e.notes.append(f"Two circuits named; using {self.circuit_name[e.circuit]}, "
                                       f"ignoring {self.circuit_name[ids[0]]}.")
                    else:
                        e.circuit = ids[0]
                else:
                    e.ambiguous.append(Mention(p, "circuit", ids, pos))
            elif "driver" in types:
                ids = self._resolve_driver(p, {i for t, i in cands if t == "driver"}, e.year_from, e.year_to, e.notes)
                if len(ids) == 1:
                    if ids[0] not in seen_drivers:
                        seen_drivers.append(ids[0]); seen_pos[ids[0]] = pos
                else:
                    e.ambiguous.append(Mention(p, "driver", ids, pos))
        if e.constructor is not None:
            # second narrowing: a named team keeps only the candidates who drove for it ("Verstappen at Red Bull" = Max)
            for m in [m for m in e.ambiguous if m.type == "driver"]:
                left = [i for i in m.candidates if e.constructor in self.driver_teams.get(i, set())]
                if len(left) == 1:
                    e.ambiguous.remove(m)
                    if left[0] not in seen_drivers:
                        seen_drivers.append(left[0]); seen_pos[left[0]] = m.start
                    e.notes.append(f"'{m.text}' taken as {self.driver_name[left[0]]}, the only one who drove for "
                                   f"{self.constructor_name[e.constructor]}.")
            seen_drivers.sort(key=lambda i: seen_pos[i])
        e.drivers = seen_drivers
        for w, name, pos in self.typo_mentions(text, covered):
            cands = self.phrases[name]
            typ = "driver" if any(t == "driver" for t, _ in cands) else ("constructor" if any(t == "constructor" for t, _ in cands) else "circuit")
            ids = sorted({i for t, i in cands if t == typ})
            if typ == "driver":
                ids = self._resolve_driver(name, set(ids), e.year_from, e.year_to, [])   # years narrow it, no dominance note
            e.ambiguous.append(Mention(w, typ, ids, pos, note=f"typo:{name}"))
        if not e.race_name:
            m = re.search(r"\b([a-z]+(?: [a-z]+)?) grand prix\b", norm(text))
            if m:
                words = [w for w in m.group(1).split() if w not in {"the", "a", "at", "in", "of", "for", "this", "that", "next", "last",
                                                         "how", "many", "which", "what", "every", "each", "first", "any", "all",
                                                         "his", "her", "their", "most", "won", "win", "wins", "one", "two",
                                                         "three", "races", "race", "same", "previous", "home", "each", "a"}]
                if words:
                    e.unknown_race = " ".join(words) + " grand prix"
        return e

    # ------------------------------------------------------------------ races
    def resolve_race(self, race_name=None, year=None, circuit=None):
        """raceId for (race name, year) or (circuit, year). Returns (raceId | None, list of candidate rows)."""
        r = self.races
        if year is None:
            return None, []
        r = r[r["year"] == year]
        if race_name:
            r = r[r["key"] == race_name]
        elif circuit is not None:
            r = r[r["circuitId"] == circuit]
        else:
            return None, []
        rows = r.sort_values("round").to_dict("records")
        return (int(rows[0]["raceId"]) if len(rows) == 1 else None), rows

    def resolve_renamed_race(self, race_name, year):
        """'2021 Brazilian Grand Prix' -> the race held that year at the circuit where the Brazilian GP was held nearest
        in time (the 2021 Sao Paulo GP at Interlagos). Not used when that circuit hosted two races in that nearest year
        (one-off extra races: Styrian, 70th Anniversary, Sakhir). Returns (raceId, note) or (None, None)."""
        r = self.races
        if year is None or ((r["key"] == race_name) & (r["year"] == year)).any():
            return None, None
        hist = r[r["key"] == race_name]
        if hist.empty:
            return None, None
        near = hist.loc[(hist["year"] - year).abs().sort_values(kind="stable").index[0]]
        if ((r["year"] == near["year"]) & (r["circuitId"] == near["circuitId"])).sum() > 1:
            return None, None
        cand = r[(r["year"] == year) & (r["circuitId"] == near["circuitId"])]
        if len(cand) != 1:
            return None, None
        c = cand.iloc[0]
        return int(c["raceId"]), (f"There was no {race_name.title()} in {year}; the race at "
                                  f"{self.circuit_name[int(c['circuitId'])]} that year was the {year} {c['name']}, used instead.")

    def describe(self, typ, i):
        if typ == "driver":
            a, b = self.driver_years.get(i, ("?", "?"))
            return f"{self.driver_name[i]} ({a}-{b})"
        if typ == "constructor":
            return self.constructor_name[i]
        if typ == "circuit":
            return f"{self.circuit_name[i]} ({self.circuit_city[i]})"
        return str(i)
