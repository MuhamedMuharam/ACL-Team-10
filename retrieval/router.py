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


def route(intent, s, text):
    t = text.lower()
    yrs = _years(s)
    named = s.get("_named", set())                   # slots this message (or the question it continues) named
    # the race is part of THIS question: named now, or the cached race re-resolved for a new year ("and in 2020?")
    race_now = s.get("raceId") is not None and ("race" in named or "circuit" in named or ("years" in named and bool(s.get("race_name"))))
    driver_now = bool(s.get("driver")) and "driver" in named
    if intent in ("season_history", "race_facts", "driver_performance", "constructor_performance") and _has(t, SEASON_RACES) \
            and s.get("raceId") is None and s.get("circuit") is None:
        if s.get("yearFrom") is None:
            return {"missing": "year", "question": ASK["year"]}
        if s.get("yearTo") not in (None, s["yearFrom"]):
            return {"missing": "year", "question": "Which single season? I list the races of one season at a time."}
        return _ok("season_race_winners", {"yearFrom": s["yearFrom"],
                                           "driverId": s["driver"] if driver_now else None,
                                           "constructorId": s["constructor"] if (s.get("constructor") is not None and "constructor" in named) else None})
    # a follow-up ("and in 2020?") keeps the driver of the previous one-race answer (Norris at the British GP)
    if s.get("_followup") and s.get("driver") and s.get("_last_template") in ("driver_race_result", "race_qualifying",
                                                                            "race_fastest_stops", "race_stop_counts") \
            and (s.get("_last_params") or {}).get("driverId") == s.get("driver"):
        driver_now = True
    if intent == "driver_performance":
        if not s.get("driver"):
            return {"missing": "driver", "question": ASK["driver"]}
        team = s.get("constructor") if (s.get("constructor") is not None and ("constructor" in named or s.get("_followup"))) else None
        if race_now and (driver_now or "race" in named):                # "Where did Norris finish at the 2019 British GP?"
            return _ok("driver_race_result", {"driverId": s["driver"], "raceId": s["raceId"]})
        if s.get("circuit") is not None:
            return _ok("driver_at_circuit", {"driverId": s["driver"], "circuitId": s["circuit"], **yrs})
        if _has(t, r"\b(each|every|per|by) (season|year)\b|season[- ]by[- ]season|year[- ]by[- ]year|breakdown|break down"):
            return _ok("driver_by_season", {"driverId": s["driver"], **yrs})
        return _ok("driver_summary", {"driverId": s["driver"], "constructorId": team, **yrs})   # "Hamilton's wins at Mercedes"

    if intent == "constructor_performance":
        if s.get("constructor") is None:
            return {"missing": "constructor", "question": ASK["constructor"]}
        p = {"constructorId": s["constructor"], **yrs}
        if _has(t, r"reliab|dependab|finish(ing)? rate|classified|chequered|checkered|how often .* finish"):
            return _ok("constructor_reliability", {**p, "circuitId": s.get("circuit")})   # "... at Monza"
        if _has(t, r"retire|dnf|reason|cause|why|fail|break ?down|ended .* early|mechanical"):
            return _ok("constructor_retirements", {**p, "circuitId": s.get("circuit")})
        if s.get("circuit") is not None:                               # "How many wins did Ferrari get at Monza?"
            return _ok("constructor_at_circuit", {**p, "circuitId": s["circuit"]})
        return _ok("constructor_summary", p)

    if intent == "head_to_head":
        if not s.get("driver"):
            return {"missing": "driver", "question": "Which two drivers should I compare?"}
        if not s.get("driver2"):
            return {"missing": "driver2", "question": ASK["driver2"]}
        p = {"driverId": s["driver"], "driverId2": s["driver2"], "constructorId": s.get("constructor"),
             "circuitId": s.get("circuit"), **yrs}                     # "Norris vs Piastri at Monza"
        if _has(t, r"qualif|out-?qualif|grid|pole"):
            return _ok("h2h_qualifying", p)
        return _ok("h2h_race", p)

    if intent == "race_facts":
        if s.get("circuit") is not None and _has(t, r"where is|located|location|which country|what country|which city|what city|coordinates|in what (country|city)"):
            return _ok("circuit_info", {"circuitId": s["circuit"]})
        if s.get("circuit") is not None and s.get("raceId") is None:
            if _has(t, r"where|locat|country|city|coordinates"):
                return _ok("circuit_info", {"circuitId": s["circuit"]})
            if _has(t, r"most (wins|victories)|record|won the most|who has won|winners"):
                return _ok("circuit_winners", {"circuitId": s["circuit"], **yrs})
            if _has(t, r"how many|held|host|staged|taken place|took place|which years|calendar|how often"):
                return _ok("circuit_races", {"circuitId": s["circuit"], **yrs})
        if s.get("raceId") is not None:
            if driver_now:                                             # "Where did Norris finish at the 2019 British GP?"
                return _ok("driver_race_result", {"driverId": s["driver"], "raceId": s["raceId"]})
            return _ok("race_podium", {"raceId": s["raceId"]})
        if s.get("race_name") or s.get("circuit") is not None:
            return {"missing": "year", "question": "Which year's race do you mean?"}
        return {"missing": "circuit_or_race", "question": ASK["circuit_or_race"]}

    if intent == "qualifying_grid":
        if _has(t, r"gain|made up|climb|moved up|improve|recover|places|positions|spots") and not _has(t, r"pole"):
            if s.get("raceId") is None:
                return {"missing": "race", "question": ASK["race"]}
            return _ok("race_grid_gains", {"raceId": s["raceId"]})
        if s.get("raceId") is not None:                                # "Who got pole at the 2021 Monaco GP?" (+ follow-ups)
            return _ok("race_qualifying", {"raceId": s["raceId"], "driverId": s["driver"] if driver_now else None})
        if s.get("circuit") is not None and s.get("raceId") is None and _has(t, r"pole|p1\b|first on the grid|line up first|qualif\w* (first|fastest)"):
            return _ok("circuit_poles", {"circuitId": s["circuit"], "driverId": s["driver"] if driver_now else None, **yrs})
        if s.get("driver"):
            team = s.get("constructor") if (s.get("constructor") is not None and ("constructor" in named or s.get("_followup"))) else None
            return _ok("driver_qualifying", {"driverId": s["driver"], "constructorId": team, **yrs})   # "Hamilton's poles at Mercedes"
        if yrs:
            return _ok("season_poles", yrs)
        return {"missing": "driver", "question": "Which driver or season do you mean?"}

    if intent == "pit_stops":
        if s.get("raceId") is not None and (race_now or not driver_now):
            p = {"raceId": s["raceId"], "driverId": s["driver"] if (driver_now and race_now) else None}
            if _has(t, r"how many (stops|times)|average|each driver|per driver|stops per|number of stops|visits|pitted the most|come in|came in"):
                return _ok("race_stop_counts", p)
            return _ok("race_fastest_stops", p)                       # with a driver: only his stops
        if s.get("driver"):
            return _ok("driver_pit_summary", {"driverId": s["driver"], "circuitId": s.get("circuit"), **yrs})
        return {"missing": "race", "question": ASK["race"]}

    if intent == "season_history":
        if _has(t, r"chang|switch|moved|swap|different (team|constructor)"):
            if s.get("yearFrom") is None or s.get("yearTo") is None or s["yearFrom"] == s["yearTo"]:
                return {"missing": "two_years", "question": ASK["two_years"]}
            return _ok("team_changes", {"yearFrom": s["yearFrom"], "yearTo": s["yearTo"]})
        if s.get("yearFrom") is None:
            return {"missing": "year", "question": ASK["year"]}
        y = {"yearFrom": s["yearFrom"]}
        if _has(t, r"how many|how (large|big)|line-?up|calendar|rounds|took part|competed"):
            return _ok("season_overview", y)
        if _has(t, r"constructor|team|outfit|manufacturer"):
            return _ok("season_constructor_table", y)
        return _ok("season_points_table", y)

    if intent == "driver_profile":
        if not s.get("driver"):
            return {"missing": "driver", "question": ASK["driver"]}
        if _has(t, r"retire|dnf|fail\w* to finish|races (usually )?end|reasons"):
            return _ok("driver_retirements", {"driverId": s["driver"], "circuitId": s.get("circuit"), **yrs})   # "... at Monaco"
        return _ok("driver_profile", {"driverId": s["driver"]})
    return {"missing": "intent", "question": "Could you rephrase that?"}


def _ok(name, params):
    return {"template": name, "params": defaults(params)}
