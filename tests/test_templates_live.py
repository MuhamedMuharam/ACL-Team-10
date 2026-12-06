"""Every Cypher template against the LIVE Neo4j graph, cross-checked with pandas on the raw CSVs.

Needs the Milestone 2 graph running (credentials from milestone2/config.txt or NEO4J_* env vars).
Run:  .venv/bin/python -m pytest tests/test_templates_live.py -q
"""
import math
import re

import pytest

from retrieval import pandas_reference as ref
from retrieval.templates import T, defaults

HAM, VER, BOT, NOR, RIC, LEC, ALO, SCH, RUS, SAI = 1, 830, 822, 846, 817, 844, 4, 30, 847, 832
SILVERSTONE, MONZA, MONACO, SPA, BAKU = 9, 14, 6, 13, 73
HILL, CRESPO = 71, 761                                   # Damon Hill; Alberto Crespo (entered, never started)
MCLAREN, WILLIAMS, REDBULL, MERCEDES, FERRARI = 1, 3, 9, 131, 6

CASES = {
    "driver_summary": [{"driverId": LEC, "yearFrom": 2022}, {"driverId": HAM}, {"driverId": NOR, "yearFrom": 2015},
                       {"driverId": HAM, "constructorId": MERCEDES}, {"driverId": HAM, "constructorId": FERRARI}],   # FERRARI: none before 2025
    "driver_by_season": [{"driverId": NOR}, {"driverId": ALO, "yearFrom": 2005, "yearTo": 2007},
                         {"driverId": HAM, "constructorId": MERCEDES}, {"driverId": HAM, "circuitId": SILVERSTONE}],
    "driver_at_circuit": [{"driverId": HAM, "circuitId": SILVERSTONE, "yearTo": 2019}, {"driverId": SCH, "circuitId": MONACO},
                          {"driverId": NOR, "circuitId": 32}, {"driverId": HAM, "circuitId": SILVERSTONE, "constructorId": MERCEDES}],
    "constructor_summary": [{"constructorId": REDBULL, "yearFrom": 2023}, {"constructorId": FERRARI, "yearFrom": 2000, "yearTo": 2004}],
    "constructor_reliability": [{"constructorId": WILLIAMS, "yearFrom": 2014, "yearTo": 2021}, {"constructorId": MCLAREN, "yearFrom": 2015},
                                {"constructorId": FERRARI, "circuitId": MONZA}],
    "constructor_retirements": [{"constructorId": WILLIAMS, "yearFrom": 2014, "yearTo": 2021}, {"constructorId": WILLIAMS, "circuitId": MONACO}],
    "h2h_race": [{"driverId": NOR, "driverId2": RIC, "constructorId": MCLAREN}, {"driverId": HAM, "driverId2": BOT},
                 {"driverId": LEC, "driverId2": SAI, "yearFrom": 2022, "yearTo": 2022}, {"driverId": VER, "driverId2": LEC},
                 {"driverId": NOR, "driverId2": 857, "circuitId": MONZA}],                                   # 857 = Piastri
    "h2h_qualifying": [{"driverId": HAM, "driverId2": BOT}, {"driverId": LEC, "driverId2": SAI},
                       {"driverId": HAM, "driverId2": BOT, "circuitId": SILVERSTONE}],
    "race_podium": [{"raceId": 1018}, {"raceId": 1110}, {"raceId": 999999}],
    "circuit_races": [{"circuitId": MONZA}, {"circuitId": BAKU}, {"circuitId": MONACO, "yearFrom": 2000, "yearTo": 2009}],
    "circuit_info": [{"circuitId": MONZA}, {"circuitId": BAKU}],
    "circuit_winners": [{"circuitId": MONACO}, {"circuitId": SILVERSTONE, "yearFrom": 2010}, {"circuitId": MONZA, "constructorId": FERRARI}],
    "driver_qualifying": [{"driverId": VER, "yearFrom": 2023}, {"driverId": HAM}, {"driverId": SCH, "yearFrom": 1990, "yearTo": 1993},
                          {"driverId": HAM, "constructorId": MERCEDES}, {"driverId": HAM, "constructorId": MCLAREN},
                          {"driverId": HAM, "circuitId": SILVERSTONE}],
    "season_poles": [{"yearFrom": 2023}, {"yearFrom": 2010, "yearTo": 2013}, {"yearFrom": 2021, "constructorId": MERCEDES}],
    "race_grid_gains": [{"raceId": 1065}, {"raceId": 1110}, {"raceId": 1065, "constructorId": FERRARI}, {"raceId": 1065, "driverId": HAM}],
    "race_fastest_stops": [{"raceId": 1116}, {"raceId": 1110}, {"raceId": 800}, {"raceId": 961},   # 961: two stops tie for fastest
                           {"raceId": 1115, "driverId": VER}, {"raceId": 1115, "driverId": HAM},   # HAM: out on lap 1, no stops
                           {"raceId": 1115, "constructorId": REDBULL}, {"raceId": 1121}],   # 1121: the constructor question of the rating sheet
    "race_stop_extremes": [{"raceId": 1031}, {"raceId": 1061}, {"raceId": 1100},          # 1061, 1100: red-flag stops over 60 s
                           {"raceId": 1058}, {"raceId": 1031, "driverId": HAM},           # 1058: two stops tie for fastest
                           {"raceId": 1121, "constructorId": FERRARI},
                           {"raceId": 914, "driverId": ALO},                              # only stops over 60 s
                           {"raceId": 1142, "driverId": ALO}],                            # two stops tie for slowest
    "race_stop_counts": [{"raceId": 1116}, {"raceId": 1110}, {"raceId": 1115, "driverId": VER}, {"raceId": 1115, "constructorId": REDBULL}],
    "driver_race_result": [{"driverId": NOR, "raceId": 1019}, {"driverId": VER, "raceId": 1073}, {"driverId": NOR, "raceId": 900}],
    "constructor_at_circuit": [{"constructorId": FERRARI, "circuitId": MONZA},
                               {"constructorId": MCLAREN, "circuitId": MONACO, "yearFrom": 2000, "yearTo": 2010}],
    "race_qualifying": [{"raceId": 1056}, {"raceId": 1080, "driverId": LEC}, {"raceId": 1080, "driverId": 1}, {"raceId": 1056, "constructorId": MERCEDES}],
    "circuit_poles": [{"circuitId": MONACO}, {"circuitId": SILVERSTONE, "driverId": HAM}, {"circuitId": MONZA, "yearFrom": 2010},
                      {"circuitId": MONACO, "constructorId": FERRARI}],
    "driver_pit_summary": [{"driverId": HAM, "yearFrom": 2023}, {"driverId": NOR}, {"driverId": HAM, "circuitId": SILVERSTONE},
                           {"driverId": HAM, "constructorId": MERCEDES}],
    "season_points_table": [{"yearFrom": 2021}, {"yearFrom": 1988}, {"yearFrom": 2021, "constructorId": MERCEDES}],
    "season_constructor_table": [{"yearFrom": 2021}, {"yearFrom": 2014}],
    "season_overview": [{"yearFrom": 2021}, {"yearFrom": 1955}, {"yearFrom": 2010}],   # 2010: the size of the field
    "team_changes": [{"yearFrom": 2020, "yearTo": 2021}, {"yearFrom": 2022, "yearTo": 2023},
                     {"yearFrom": 1986, "yearTo": 1997},                  # a true zero: Berger, Benetton in both
                     {"yearFrom": 2024, "yearTo": 2025}],                 # no data: 2025 is not in the graph
    "season_race_winners": [{"yearFrom": 2021}, {"yearFrom": 2019, "constructorId": FERRARI}, {"yearFrom": 2020, "driverId": HAM},
                            {"yearFrom": 1988}, {"yearFrom": 2019, "driverId": NOR}],
    "driver_profile": [{"driverId": LEC}, {"driverId": ALO}, {"driverId": VER}, {"driverId": HILL},   # HILL: first entry a DNQ
                       {"driverId": CRESPO}],                                                 # CRESPO: never started
    "driver_retirements": [{"driverId": LEC}, {"driverId": HAM, "yearFrom": 2007, "yearTo": 2012}, {"driverId": LEC, "circuitId": MONACO},
                           {"driverId": HAM, "constructorId": MCLAREN}],
    "ctx_driver_at_circuit_before": [{"driverId": VER, "circuitId": SPA, "beforeDate": "2023-07-30"}],
    "ctx_constructor_reliability_before": [{"constructorId": REDBULL, "beforeDate": "2023-07-30", "yearFrom": 2020}],
    "ctx_driver_season_before": [{"driverId": VER, "beforeDate": "2023-07-30", "yearFrom": 2023}],
}


@pytest.fixture(scope="module")
def kg():
    from retrieval.kg import KG
    k = KG()
    try:
        k.driver.verify_connectivity()
    except Exception as e:                                   # pragma: no cover
        pytest.skip(f"Neo4j not reachable: {e}")
    yield k
    k.close()


@pytest.fixture(scope="module")
def tables():
    return ref.load()


def _eq(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-4)  # Neo4j rounds half up, numpy half to even
    return a == b


def test_every_template_has_cases():
    assert set(CASES) == set(T)


def test_templates_are_safe():
    """Parameters only, named columns, and LIMIT or aggregation at the end."""
    agg = re.compile(r"\b(count|sum|avg|min|max|collect|round)\s*\(", re.I)
    for t in T.values():
        q = t.cypher.strip()
        assert "$" in q, t.name
        last = q.split("RETURN")[-1]
        assert re.search(r"\bLIMIT\s+\d+\s*$", q) or agg.search(last), f"{t.name} must end with LIMIT or aggregation"
        assert " AS " in last, f"{t.name} must return named columns"
        for s in t.required + t.optional:
            assert f"${s}" in q or s in ("yearTo",), f"{t.name}: slot {s} not used"


@pytest.mark.parametrize("name", sorted(CASES))
def test_template_matches_pandas(kg, tables, name):
    for params in CASES[name]:
        p = defaults(params)
        rows, keys, _ = kg.run(T[name].cypher, p)
        expected = getattr(ref, name)(tables, p)
        if name == "race_stop_counts":
            if expected:
                assert len(rows) == expected[0]["drivers"] and rows[0]["stops"] == expected[0]["max_stops"]
                assert _eq(rows[0]["race_avg_stops"], expected[0]["race_avg_stops"])
                assert {(r["driver"], r["constructor"], r["stops"]) for r in rows} == expected[0]["per_driver"], params
            else:
                assert rows == []
            continue
        if name == "driver_profile":
            e = expected[0]
            r = rows[0]
            assert (r["nationality"], r["date_of_birth"], r["first_season"], r["last_season"]) == \
                   (e["nationality"], e["date_of_birth"], e["first_season"], e["last_season"])
            assert len(r["teams"]) == e["n_teams"]
            assert (r["first_race"], r["first_race_date"], r["age_at_debut"]) == \
                   (e["first_race"], e["first_race_date"], e["age_at_debut"]), params
            continue
        assert len(rows) == len(expected), (name, params, rows, expected)
        for r, e in zip(rows, expected):
            for k, v in e.items():
                if k in r:
                    assert _eq(r[k], v), (name, params, k, r[k], v)
            if name in ("h2h_race", "h2h_qualifying", "race_grid_gains", "race_fastest_stops", "race_stop_extremes"):
                for k in e:
                    if k not in ("constructorId", "driverId"):
                        assert k in r, (name, k)


@pytest.mark.parametrize("name", sorted(CASES))
def test_evidence_queries_run(kg, name):
    """The subgraph query of the retrieval trace runs for every case (a syntax error there would crash the app)."""
    if not T[name].evidence:
        pytest.skip("no evidence query")
    for params in CASES[name]:
        kg.run_graph(T[name].evidence, defaults(params))


# One case per template that asks for facts the graph does not have. The app says "no data" only when a template
# returns zero rows, so a template must never return a row of zeros or nulls instead.
NO_DATA = {
    "driver_summary": {"driverId": NOR, "yearFrom": 2010, "yearTo": 2012},                 # before his debut (2019)
    "driver_by_season": {"driverId": NOR, "yearFrom": 2010, "yearTo": 2012},
    "driver_at_circuit": {"driverId": NOR, "circuitId": SILVERSTONE, "yearTo": 2018},
    "driver_race_result": {"driverId": NOR, "raceId": 900},
    "constructor_summary": {"constructorId": REDBULL, "yearFrom": 1990, "yearTo": 2004},   # Red Bull from 2005
    "constructor_reliability": {"constructorId": REDBULL, "yearFrom": 1990, "yearTo": 2004},
    "constructor_retirements": {"constructorId": REDBULL, "yearFrom": 1990, "yearTo": 2004},
    "constructor_at_circuit": {"constructorId": REDBULL, "circuitId": MONZA, "yearFrom": 1990, "yearTo": 2004},
    "h2h_race": {"driverId": HAM, "driverId2": VER},                                       # never team-mates
    "h2h_qualifying": {"driverId": HAM, "driverId2": VER},
    "race_podium": {"raceId": 999999},                                                     # no such race
    "circuit_races": {"circuitId": BAKU, "yearFrom": 1950, "yearTo": 2015},                # Baku from 2016
    "circuit_info": {"circuitId": 999999},                                                 # no such circuit
    "circuit_winners": {"circuitId": BAKU, "yearFrom": 1950, "yearTo": 2015},
    "driver_qualifying": {"driverId": HAM, "yearFrom": 1994, "yearTo": 2006},              # before his debut (2007)
    "season_poles": {"yearFrom": 1990, "yearTo": 1993},                                    # qualifying from 1994
    "race_grid_gains": {"raceId": 999999},
    "race_qualifying": {"raceId": 324},                                                    # 1990 Monaco GP
    "circuit_poles": {"circuitId": BAKU, "yearFrom": 1950, "yearTo": 2015},
    "race_fastest_stops": {"raceId": 800},                                                 # pit stops from 2011
    "race_stop_counts": {"raceId": 800},
    "race_stop_extremes": {"raceId": 800},
    "driver_pit_summary": {"driverId": HAM, "yearFrom": 2007, "yearTo": 2010},
    "season_points_table": {"yearFrom": 2025},                                             # graph ends in 2024
    "season_constructor_table": {"yearFrom": 2025},
    "season_overview": {"yearFrom": 2025},
    "team_changes": {"yearFrom": 2024, "yearTo": 2025},
    "season_race_winners": {"yearFrom": 2025},
    "driver_profile": {"driverId": 999999},                                                # no such driver
    "driver_retirements": {"driverId": HAM, "yearFrom": 1990, "yearTo": 2006},
    "ctx_driver_at_circuit_before": {"driverId": VER, "circuitId": SPA, "beforeDate": "2015-01-01"},
    "ctx_constructor_reliability_before": {"constructorId": REDBULL, "beforeDate": "2005-01-01", "yearFrom": 2002},
    "ctx_driver_season_before": {"driverId": VER, "beforeDate": "2023-03-01", "yearFrom": 2023},  # before the opener
}


def test_every_template_has_a_no_data_case():
    assert set(NO_DATA) == set(T)


@pytest.mark.parametrize("name", sorted(NO_DATA))
def test_template_returns_no_rows_when_data_is_missing(kg, name):
    rows, _, _ = kg.run(T[name].cypher, defaults(NO_DATA[name]))
    assert rows == [], (name, rows)


@pytest.mark.parametrize("driver, debut", [
    (VER, ("2015 Australian Grand Prix", "2015-03-15", 17)),
    (HILL, ("1992 British Grand Prix", "1992-07-12", 31)),         # did not qualify at the 1992 Spanish GP first
    (CRESPO, (None, None, None)),                                  # entered once, never started: no debut
])
def test_debut_is_the_first_start(kg, driver, debut):
    r = kg.run(T["driver_profile"].cypher, defaults({"driverId": driver}))[0][0]
    assert (r["first_race"], r["first_race_date"], r["age_at_debut"]) == debut


def test_stops_over_the_limit_are_counted_not_ranked(kg):
    """Alonso's only stops at race 914 are red-flag stops: no fastest or slowest stop, just their count."""
    rows = kg.run(T["race_stop_extremes"].cypher, defaults({"raceId": 914, "driverId": ALO}))[0]
    assert [(r["extreme"], r["milliseconds"], r["stops_over_limit"]) for r in rows] == [(None, None, 1)]


def test_a_tied_slowest_stop_goes_to_the_earlier_lap(kg):
    """Alonso's two stops at race 1142 both took 21.407 s (laps 4 and 24): the earlier lap is both extremes."""
    rows = kg.run(T["race_stop_extremes"].cypher, defaults({"raceId": 1142, "driverId": ALO}))[0]
    assert [(r["extreme"], r["lap"], r["milliseconds"]) for r in rows] == [("fastest", 4, 21407), ("slowest", 4, 21407)]


def test_the_profile_evidence_shows_the_debut(kg):
    """Damon Hill's first entry (1992 Spanish GP) was not a start: the trace shows the race the answer names."""
    nodes, _ = kg.run_graph(T["driver_profile"].evidence, defaults({"driverId": HILL}))
    races = {(n["props"]["year"], n["props"]["name"]) for n in nodes if n["label"] == "Race"}
    assert (1992, "British Grand Prix") in races


def test_requirement_counts():
    assert len(T) == 33                                        # the count the README and the report state
    qa = [t for t in T.values() if t.intent != "podium_prediction"]
    intents = {t.intent for t in qa}
    assert len(intents) >= 8                                   # + podium_prediction + out_of_scope = 10
    assert sum(t.hops >= 2 for t in qa) >= 3
    assert sum(len(t.required) + len([o for o in t.optional if o != "yearTo"]) >= 2 for t in qa) >= 2
    assert len({t.intent for t in qa if t.new_vs_m2}) >= 6 and sum(t.new_vs_m2 for t in qa) >= 6
