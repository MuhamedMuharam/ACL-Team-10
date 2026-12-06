"""Intent + filled slots -> one Cypher template and its parameters, or the slot that is still missing.

route(intent, slots, text) returns
  {"template": name, "params": {...}}                     ready to run
  {"missing": slot, "question": "Which driver ...?"}      ask the user
"""
import re

from retrieval.templates import T, defaults

ASK = {
    "driver": "Which driver do you mean?",
    "driver2": "Which other driver should I compare with?",
    "constructor": "Which team (constructor) do you mean?",
    "circuit_or_race": "Which race or circuit do you mean? (e.g. 'the 2021 Italian Grand Prix' or 'Monza')",
    "race": "Which race do you mean? Please give the Grand Prix and the year (e.g. 'the 2023 Qatar Grand Prix').",
    "year": "Which season do you mean?",
    "two_years": "Which two seasons should I compare? (e.g. 'between 2020 and 2021')",
}


def _years(slots):
    p = {}
    if slots.get("yearFrom") is not None:
        p["yearFrom"] = slots["yearFrom"]
        p["yearTo"] = slots.get("yearTo", slots["yearFrom"])
    return p


def _has(t, pat):
    return re.search(pat, t.lower()) is not None


# "Who won each race in 2021?", "Which races did Ferrari win in 2019?", "results of the races in 2023"
SEASON_RACES = (r"\b(each|every|all( of)?( the)?) (races?|grands? prix|rounds?)\b|\brace (winners|results)\b|\bwinners? of (each|every|all)\b"
                r"|\bresults of the races\b|\b(which|what) (races|grands? prix)\b|\bwith (the|their|its) winners\b"
                r"|\bhow many (different )?(drivers|teams|constructors) (won|have won|took a win)\b")


# template parameter -> entity slot. Required parameters always come from the slots (the cache may fill them);
# optional filter parameters are filled only when the entity is ACTIVE for this question (see _Ctx.active).
PARAM_SLOT = {"driverId": "driver", "driverId2": "driver2", "constructorId": "constructor", "circuitId": "circuit", "raceId": "race"}
SLOT_VALUE = {"driver": "driver", "driver2": "driver2", "constructor": "constructor", "circuit": "circuit", "race": "raceId"}

# (template, named entity) pairs where the entity has no meaning for that template; the router reports them as
# "not used" (trace + LLM scope line) instead of dropping them silently. tests/test_followups_offline.py checks that
# every other named entity reaches the query.
NOT_APPLICABLE = {
    ("circuit_info", "driver"), ("circuit_info", "constructor"), ("circuit_info", "years"),
    ("circuit_races", "driver"), ("circuit_races", "constructor"),
    ("driver_profile", "circuit"), ("driver_profile", "constructor"), ("driver_profile", "years"),
    ("season_overview", "driver"), ("season_overview", "constructor"), ("season_overview", "circuit"),
    ("season_constructor_table", "driver"), ("season_constructor_table", "constructor"), ("season_constructor_table", "circuit"),
    ("team_changes", "driver"), ("team_changes", "constructor"), ("team_changes", "circuit"),
    ("season_points_table", "driver"), ("season_points_table", "circuit"),
    ("season_race_winners", "circuit"),
    ("race_podium", "driver"), ("race_podium", "constructor"),
    ("driver_race_result", "constructor"),
}


def template_params(name):
    return set(re.findall(r"\$(\w+)", T[name].cypher))


class _Ctx:
    """Which entities belong to THIS question. An entity is active when this message named it, or when the message
    is a follow-up and the previous query used the same value ("and in 2020?" keeps Norris and the British GP).
    A value only left in the cache by an older question is not active, so it cannot narrow a new question."""

    def __init__(self, s):
        self.s, self.named = s, s.get("_named", set())
        self.follow, self.last = bool(s.get("_followup")), (s.get("_last_params") or {})

    def active(self, slot):
        v = self.s.get(SLOT_VALUE.get(slot, slot))
        if v is None or v == "":
            return False
        if slot == "race":      # a race named now, a circuit + season named now, or the cached race re-resolved for a new year
            return bool({"race", "circuit"} & self.named) or ("years" in self.named and bool(self.s.get("race_name"))) \
                or (self.follow and self.last.get("raceId") is not None)
        if slot in self.named:
            return True
        prm = {"driver": "driverId", "driver2": "driverId2", "constructor": "constructorId", "circuit": "circuitId"}[slot]
        return self.follow and self.last.get(prm) == v


def fill(name, s, ctx):
    """Every $parameter of the template, filled the same way for every template."""
    tpl, ps = T[name], template_params(name)
    p = {}
    for prm in ps & set(PARAM_SLOT):
        slot = PARAM_SLOT[prm]
        val = s.get(SLOT_VALUE[slot])
        if prm in tpl.required:
            p[prm] = val
        else:
            p[prm] = val if ctx.active(slot) else None
    if "yearFrom" in ps:
        p.update(_years(s))
    r = {"template": name, "params": defaults(p)}
    unused = [e for e in _named_entities(s, ctx) if not _consumed(e, name, p)]
    if unused:
        r["unused"] = unused
    return r


def _named_entities(s, ctx):
    out = [e for e in ("driver", "driver2", "constructor", "circuit") if e in ctx.named and s.get(SLOT_VALUE[e]) is not None]
    if "years" in ctx.named and s.get("yearFrom") is not None:
        out.append("years")
    return out


def _consumed(entity, name, p):
    ps = template_params(name)
    if entity == "years":
        return "yearFrom" in ps or p.get("raceId") is not None
    if entity == "circuit":
        return p.get("circuitId") is not None or p.get("raceId") is not None
    prm = {"driver": "driverId", "driver2": "driverId2", "constructor": "constructorId"}[entity]
    return p.get(prm) is not None


AGG = r"\bhow many\b|\bmost\b|\btotal\b|\bcount\b|\brecord\b"


def route(intent, s, text):
    t = text.lower()
    c = _Ctx(s)
    ok = lambda name: fill(name, s, c)                                  # noqa: E731
    race_now = c.active("race") and s.get("raceId") is not None
    circuit_named = "circuit" in c.named and s.get("circuit") is not None
    if intent in ("season_history", "race_facts", "driver_performance", "constructor_performance") and _has(t, SEASON_RACES) \
            and s.get("raceId") is None and s.get("circuit") is None:
        if s.get("yearFrom") is None:
            return {"missing": "year", "question": ASK["year"]}
        if s.get("yearTo") not in (None, s["yearFrom"]):
            return {"missing": "year", "question": "Which single season? I list the races of one season at a time."}
        return ok("season_race_winners")

    if intent == "driver_performance":
        if not s.get("driver"):
            return {"missing": "driver", "question": ASK["driver"]}
        if race_now and (c.active("driver") or "race" in c.named):      # "Where did Norris finish at the 2019 British GP?"
            return ok("driver_race_result")
        # the debut is a profile fact ("What was Hamilton's first race?"), unless the question asks for a result the
        # profile does not hold, or narrows to a season, team or circuit ("the first race of 2021", "for Ferrari")
        if _has(t, r"\bdebut|\bfirst (race|grand prix|gp|start)\b") \
                and not _has(t, r"\bwin|\bwon\b|victor|podium|pole|points?\b|finish") \
                and not ({"years", "constructor", "circuit"} & c.named):
            return ok("driver_profile")
        if _has(t, r"\b(each|every|per|by) (season|year)\b|season[- ]by[- ]season|year[- ]by[- ]year|breakdown|break down"):
            return ok("driver_by_season")                               # (+ optional team / circuit)
        if s.get("circuit") is not None:
            return ok("driver_at_circuit")                              # (+ optional team)
        return ok("driver_summary")                                     # (+ optional team)

    if intent == "constructor_performance":
        if s.get("constructor") is None:
            return {"missing": "constructor", "question": ASK["constructor"]}
        if c.active("driver"):                                           # "How reliable was Ferrari with Leclerc?": the driver's results for that team
            if _has(t, r"reliab|dependab|retire|dnf|reason|cause|why|fail|break ?down|ended .* early|mechanical|finish(ing)? rate"):
                return ok("driver_retirements")
            return ok("driver_at_circuit" if s.get("circuit") is not None else "driver_summary")
        if _has(t, r"reliab|dependab|finish(ing)? rate|classified|chequered|checkered|how often .* finish"):
            return ok("constructor_reliability")                        # (+ optional circuit)
        if _has(t, r"retire|dnf|reason|cause|why|fail|break ?down|ended .* early|mechanical"):
            return ok("constructor_retirements")                        # (+ optional circuit)
        if s.get("circuit") is not None:                                 # "How many wins did Ferrari get at Monza?"
            return ok("constructor_at_circuit")
        return ok("constructor_summary")

    if intent == "head_to_head":
        if not s.get("driver"):
            return {"missing": "driver", "question": "Which two drivers should I compare?"}
        if not s.get("driver2"):
            return {"missing": "driver2", "question": ASK["driver2"]}
        if _has(t, r"qualif|out-?qualif|grid|pole"):
            return ok("h2h_qualifying")                                 # (+ optional team / circuit)
        return ok("h2h_race")                                           # (+ optional team / circuit)

    if intent == "race_facts":
        if s.get("circuit") is not None and _has(t, r"where is|located|location|which country|what country|which city|what city|coordinates|in what (country|city)"):
            return ok("circuit_info")
        # circuit-level questions stay circuit-level even when a season turns the circuit into one race
        if s.get("circuit") is not None and (s.get("raceId") is None or circuit_named):
            if s.get("raceId") is None and _has(t, r"where|locat|country|city|coordinates"):
                return ok("circuit_info")
            if _has(t, r"most (wins|victories)|record|won the most|who has won|winners"):
                return ok("circuit_winners")                            # (+ optional team, seasons)
            if _has(t, r"how many|held|host|staged|taken place|took place|which years|calendar|how often"):
                if c.active("driver"):                                  # "How many races has Hamilton done at Monza?"
                    return ok("driver_at_circuit")
                if c.active("constructor"):                             # "How many races has Ferrari done at Monza?"
                    return ok("constructor_at_circuit")
                return ok("circuit_races")
        if s.get("raceId") is not None:
            if c.active("driver"):                                      # "Where did Norris finish at the 2019 British GP?"
                return ok("driver_race_result")
            return ok("race_podium")
        if s.get("race_name") or s.get("circuit") is not None:
            return {"missing": "year", "question": "Which year's race do you mean?"}
        return {"missing": "circuit_or_race", "question": ASK["circuit_or_race"]}

    if intent == "qualifying_grid":
        if _has(t, r"gain|made up|climb|moved up|improve|recover|places|positions|spots") and not _has(t, r"pole"):
            if s.get("raceId") is None:
                return {"missing": "race", "question": ASK["race"]}
            return ok("race_grid_gains")                                # (+ optional driver / team)
        poles_at_circuit = s.get("circuit") is not None and _has(t, r"pole|p1\b|first on the grid|line up first|qualif\w* (first|fastest)") \
            and (s.get("raceId") is None or (circuit_named and _has(t, AGG)))
        if poles_at_circuit:                                            # "How many poles did Hamilton get at Silverstone (in 2019)?"
            return ok("circuit_poles")                                  # (+ optional driver / team / seasons)
        if s.get("raceId") is not None:                                 # "Who got pole at the 2021 Monaco GP?" (+ follow-ups)
            return ok("race_qualifying")                                # (+ optional driver / team)
        if s.get("driver"):
            return ok("driver_qualifying")                              # (+ optional team / circuit)
        if s.get("yearFrom") is not None:
            return ok("season_poles")                                   # (+ optional team)
        return {"missing": "driver", "question": "Which driver or season do you mean?"}

    if intent == "pit_stops":
        if s.get("raceId") is not None and (race_now or not c.active("driver")):
            if _has(t, r"how many\b.*\b(stops|times)|average|each driver|per driver|stops per|number of stops|visits|pitted the most|come in|came in"):
                return ok("race_stop_counts")                           # (+ optional driver / team)
            if _has(t, r"slowest|longest|worst|\bstop\w*\b.*\bmost time"):     # one stop, not a driver's total time
                return ok("race_stop_extremes")                         # fastest + slowest regular stop (+ optional driver / team)
            return ok("race_fastest_stops")                             # (+ optional driver / team)
        if s.get("driver"):
            return ok("driver_pit_summary")                             # (+ optional team / circuit)
        return {"missing": "race", "question": ASK["race"]}

    if intent == "season_history":
        if _has(t, r"chang|switch|moved|swap|different (team|constructor)"):
            if s.get("yearFrom") is None or s.get("yearTo") is None or s["yearFrom"] == s["yearTo"]:
                return {"missing": "two_years", "question": ASK["two_years"]}
            return ok("team_changes")
        if s.get("yearFrom") is None:
            return {"missing": "year", "question": ASK["year"]}
        # "driver field" alone is left out: "Who led the driver field in points?" is a points-table question
        if _has(t, r"how many|how (large|big)|size of the (\w+ ){0,3}field|field size|line-?up|calendar|rounds|took part|competed"):
            return ok("season_overview")
        if _has(t, r"constructor|team|outfit|manufacturer"):
            return ok("season_constructor_table")
        return ok("season_points_table")                                # (+ optional team: "points for Mercedes drivers")

    if intent == "driver_profile":
        if not s.get("driver"):
            return {"missing": "driver", "question": ASK["driver"]}
        if _has(t, r"retire|dnf|fail\w* to finish|races (usually )?end|reasons"):
            return ok("driver_retirements")                             # (+ optional team / circuit)
        return ok("driver_profile")
    return {"missing": "intent", "question": "Could you rephrase that?"}


def _ok(name, params):
    return {"template": name, "params": defaults(params)}
