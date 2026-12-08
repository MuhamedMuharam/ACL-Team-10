"""Parameterised Cypher templates over the UNCHANGED Milestone 2 schema.

Schema used (directions as in M2):
  (Race)-[:AT_CIRCUIT]->(Circuit)        (Race)-[:IN_SEASON]->(Season)
  (Result|Qualifying|PitStop)-[:FOR_RACE]->(Race)
  (Result|Qualifying|PitStop)-[:BY_DRIVER]->(Driver)
  (Result|Qualifying)-[:FOR_CONSTRUCTOR]->(Constructor)
  (Result)-[:HAS_STATUS]->(Status)

Rules every template follows:
  * user values only enter through $parameters (never string concatenation);
  * named columns;
  * the query ends in an aggregation or a LIMIT, so the LLM context stays small.

Each Template also has an `evidence` query that returns a small subgraph (paths, LIMITed) for the
retrieval trace, or None when the answer is a single aggregate value.
"""
from dataclasses import dataclass, field
from typing import Optional

YEAR_MIN, YEAR_MAX = 1950, 2024
DNQ = "['Did not qualify', 'Did not prequalify', 'Withdrew']"
CLASSIFIED = "(st.status = 'Finished' OR st.status STARTS WITH '+')"
DNAME = "d.forename + ' ' + d.surname"
# The longest regular pit stop. Longer stops (red flags, repairs) are left out of the fastest and slowest stop of a
# race and of the average stop time.
REGULAR_STOP_MAX_MS = 60000
REGULAR_STOP_S = REGULAR_STOP_MAX_MS // 1000


@dataclass
class Template:
    name: str
    intent: str
    description: str
    required: list                     # entity slots that must be filled
    cypher: str
    evidence: Optional[str] = None     # subgraph query for the trace (None = aggregate value only)
    optional: list = field(default_factory=list)
    hops: int = 1                      # longest chain of relationships from the anchor entity
    new_vs_m2: bool = True             # False when it generalises one of the five M2 verification queries
    scope: str = ""                    # what the figures cover / exclude, passed to the LLM


T = {}


def add(t):
    T[t.name] = t


# ---------------------------------------------------------------- 1. driver performance
# driver_summary: points, wins, podiums, entries and average finish of a driver in a season / range / whole career
add(Template(
    "driver_summary", "driver_performance",
    "Points, wins, podiums, race entries and average finishing order of a driver over a season or year range.",
    ["driverId"], f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $yearFrom AND s.year <= $yearTo
  AND ($constructorId IS NULL OR EXISTS {{ (r)-[:FOR_CONSTRUCTOR]->(:Constructor {{constructorId: $constructorId}}) }})
WITH d, min(s.year) AS first_season, max(s.year) AS last_season,
     count(r) AS race_entries, sum(r.points) AS points,
     sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
     sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS podiums,
     round(toFloat(sum(r.positionOrder)) / count(r), 2) AS avg_finish_order
OPTIONAL MATCH (tm:Constructor {{constructorId: $constructorId}})
RETURN {DNAME} AS driver, tm.constructor_name AS team, first_season, last_season, race_entries, points, wins, podiums,
       avg_finish_order LIMIT 1""",
    evidence="""
MATCH p = (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $yearFrom AND s.year <= $yearTo AND r.position <= 3
  AND ($constructorId IS NULL OR EXISTS { (r)-[:FOR_CONSTRUCTOR]->(:Constructor {constructorId: $constructorId}) })
RETURN p ORDER BY ra.date LIMIT 12""",
    optional=["yearFrom", "yearTo", "constructorId"], hops=3,
    scope="Grand Prix results only (sprint races are not in the graph); points as recorded per race in the dataset (1950-2024); "
          "if the team column is set, only races driven for that team."))

# driver_by_season: the same figures as driver_summary, one row per season ('season by season')
add(Template(
    "driver_by_season", "driver_performance",
    "Season-by-season points, wins and podiums of a driver.",
    ["driverId"], f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $yearFrom AND s.year <= $yearTo
  AND ($constructorId IS NULL OR EXISTS {{ (r)-[:FOR_CONSTRUCTOR]->(:Constructor {{constructorId: $constructorId}}) }})
  AND ($circuitId IS NULL OR EXISTS {{ (ra)-[:AT_CIRCUIT]->(:Circuit {{circuitId: $circuitId}}) }})
WITH d, s.year AS season, count(r) AS race_entries, sum(r.points) AS points,
     sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
     sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS podiums
OPTIONAL MATCH (tm:Constructor {{constructorId: $constructorId}})
OPTIONAL MATCH (ci:Circuit {{circuitId: $circuitId}})
RETURN {DNAME} AS driver, tm.constructor_name AS team, ci.circuit_name AS circuit, season, race_entries, points, wins, podiums
ORDER BY season LIMIT 25""",
    optional=["yearFrom", "yearTo", "constructorId", "circuitId"], hops=3,
    scope="Grand Prix results only (no sprint races); at most 25 seasons are listed. If the team column is set, only results for that team. If the circuit column is set, only races at that circuit."))

# driver_at_circuit: a driver's starts, wins, podiums and average finish at one circuit (e.g. Hamilton at Silverstone)
add(Template(
    "driver_at_circuit", "driver_performance",
    "A driver's starts, wins, podiums and average finish at one circuit, optionally within a year range.",
    ["driverId", "circuitId"], f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuitId}}),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE ra.year >= $yearFrom AND ra.year <= $yearTo AND NOT st.status IN {DNQ}
  AND ($constructorId IS NULL OR EXISTS {{ (r)-[:FOR_CONSTRUCTOR]->(:Constructor {{constructorId: $constructorId}}) }})
WITH d, c, count(DISTINCT ra) AS starts,
     sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
     sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS podiums,
     round(toFloat(sum(r.positionOrder)) / count(r), 2) AS avg_finish_order,
     min(ra.year) AS first_year, max(ra.year) AS last_year
OPTIONAL MATCH (tm:Constructor {{constructorId: $constructorId}})
RETURN {DNAME} AS driver, c.circuit_name AS circuit, tm.constructor_name AS team, starts, wins, podiums, avg_finish_order,
       first_year, last_year LIMIT 1""",
    evidence="""
MATCH p = (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId})
WHERE ra.year >= $yearFrom AND ra.year <= $yearTo
  AND ($constructorId IS NULL OR EXISTS { (r)-[:FOR_CONSTRUCTOR]->(:Constructor {constructorId: $constructorId}) })
RETURN p ORDER BY ra.date LIMIT 12""",
    optional=["yearFrom", "yearTo", "constructorId"], hops=3, new_vs_m2=False,
    scope="Starts exclude 'Did not qualify', 'Did not prequalify' and 'Withdrew' entries; Grand Prix results only. If the team column is set, only results for that team."))

# driver_race_result: NEW: one driver in one race: grid, finish, points, status ('Where did Norris finish at the 2019 British GP?')
add(Template(
    "driver_race_result", "driver_performance",
    "Where one driver started and finished in one Grand Prix, his points and how the race ended.",
    ["driverId", "raceId"], f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race {{raceId: $raceId}}),
      (r)-[:FOR_CONSTRUCTOR]->(c:Constructor), (r)-[:HAS_STATUS]->(st:Status)
RETURN ra.year + ' ' + ra.name AS race, {DNAME} AS driver, c.constructor_name AS constructor, r.grid AS grid,
       r.positionText AS finish, r.positionOrder AS classification_order, r.points AS points, st.status AS status
ORDER BY classification_order LIMIT 3""",
    evidence="""
MATCH p = (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race {raceId: $raceId}),
      q = (r)-[:FOR_CONSTRUCTOR]->(c:Constructor), s = (r)-[:HAS_STATUS]->(st:Status)
RETURN p, q, s LIMIT 3""",
    hops=2, scope="That driver's result row(s) in that race; finish 'R' = retired, 'D' = disqualified; grid 0 = pit-lane start."))

# ---------------------------------------------------------------- 2. constructor performance
# constructor_summary: a team's points, wins, podiums and car entries in a season / range
add(Template(
    "constructor_summary", "constructor_performance",
    "Points, wins, podiums and entries of a constructor over a season or year range.",
    ["constructorId"], """
MATCH (c:Constructor {constructorId: $constructorId})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $yearFrom AND s.year <= $yearTo
RETURN c.constructor_name AS constructor, min(s.year) AS first_season, max(s.year) AS last_season,
       count(r) AS car_entries, sum(r.points) AS points,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS podiums""",
    optional=["yearFrom", "yearTo"], hops=3,
    scope="Sum of the points of the team's cars in Grand Prix results (no sprints); not the official constructors' table, which can differ (e.g. penalties)."))

# constructor_reliability: share of a team's entries classified at the finish over a period (reliability)
add(Template(
    "constructor_reliability", "constructor_performance",
    "Share of a constructor's entries classified at the finish ('Finished' or '+N Laps') over a period.",
    ["constructorId"], f"""
MATCH (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE ra.year >= $yearFrom AND ra.year <= $yearTo
  AND ($circuitId IS NULL OR EXISTS {{ (ra)-[:AT_CIRCUIT]->(:Circuit {{circuitId: $circuitId}}) }})
WITH c, count(r) AS entries, sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END) AS classified
OPTIONAL MATCH (ci:Circuit {{circuitId: $circuitId}})
RETURN c.constructor_name AS constructor, ci.circuit_name AS circuit, entries, classified, entries - classified AS not_classified,
       round(toFloat(classified) / entries, 4) AS reliability""",
    optional=["yearFrom", "yearTo", "circuitId"], hops=2, new_vs_m2=False,
    scope="Reliability = classified entries / all entries; counts every non-classified status (accidents too), as in M2 query 2; "
          "if the circuit column is set, only races at that circuit."))

# constructor_retirements: a team's most frequent non-finishing reasons (status) over a period
add(Template(
    "constructor_retirements", "constructor_performance",
    "The most frequent non-finishing reasons (status) of a constructor over a period.",
    ["constructorId"], f"""
MATCH (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE ra.year >= $yearFrom AND ra.year <= $yearTo AND NOT {CLASSIFIED}
  AND ($circuitId IS NULL OR EXISTS {{ (ra)-[:AT_CIRCUIT]->(:Circuit {{circuitId: $circuitId}}) }})
WITH c, st, count(r) AS entries
OPTIONAL MATCH (ci:Circuit {{circuitId: $circuitId}})
RETURN c.constructor_name AS constructor, ci.circuit_name AS circuit, st.status AS status, entries
ORDER BY entries DESC, status LIMIT 8""",
    evidence=f"""
MATCH p = (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:HAS_STATUS]->(st:Status),
      (r)-[:FOR_RACE]->(ra:Race)
WHERE ra.year >= $yearFrom AND ra.year <= $yearTo AND NOT {CLASSIFIED}
  AND ($circuitId IS NULL OR EXISTS {{ (ra)-[:AT_CIRCUIT]->(:Circuit {{circuitId: $circuitId}}) }})
RETURN p LIMIT 12""",
    optional=["yearFrom", "yearTo", "circuitId"], hops=2,
    scope="Top 8 non-classified statuses by number of entries; if the circuit column is set, only races at that circuit."))

# constructor_at_circuit: NEW: a team's races, points, wins and podiums at one circuit ('Ferrari wins at Monza')
add(Template(
    "constructor_at_circuit", "constructor_performance",
    "A constructor's races, points, wins and podiums at one circuit, optionally within a year range.",
    ["constructorId", "circuitId"], """
MATCH (c:Constructor {constructorId: $constructorId})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit {circuitId: $circuitId})
WHERE ra.year >= $yearFrom AND ra.year <= $yearTo
RETURN c.constructor_name AS constructor, ci.circuit_name AS circuit, count(DISTINCT ra) AS races, count(r) AS car_entries,
       sum(r.points) AS points, sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS podiums, min(ra.year) AS first_year, max(ra.year) AS last_year""",
    evidence="""
MATCH p = (c:Constructor {constructorId: $constructorId})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(ci:Circuit {circuitId: $circuitId})
WHERE ra.year >= $yearFrom AND ra.year <= $yearTo AND r.position = 1
RETURN p ORDER BY ra.date DESC LIMIT 10""",
    optional=["yearFrom", "yearTo"], hops=3,
    scope="Grand Prix results of the team's cars at that circuit (no sprints); a win or podium counts each car."))

# ---------------------------------------------------------------- 3. head-to-head
# h2h_race: two drivers in races where they were team-mates: who finished ahead more often
add(Template(
    "h2h_race", "head_to_head",
    "Two drivers in the races where they drove for the same constructor: who finished ahead more often.",
    ["driverId", "driverId2"], """
MATCH (a:Driver {driverId: $driverId})<-[:BY_DRIVER]-(ra:Result)-[:FOR_RACE]->(race:Race)<-[:FOR_RACE]-(rb:Result)-[:BY_DRIVER]->(b:Driver {driverId: $driverId2}),
      (ra)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(rb)
WHERE race.year >= $yearFrom AND race.year <= $yearTo
  AND ($constructorId IS NULL OR c.constructorId = $constructorId)
  AND ($circuitId IS NULL OR EXISTS { (race)-[:AT_CIRCUIT]->(:Circuit {circuitId: $circuitId}) })
WITH a, b, c, count(DISTINCT race) AS shared_races,
     sum(CASE WHEN ra.positionOrder < rb.positionOrder THEN 1 ELSE 0 END) AS a_ahead,
     sum(CASE WHEN rb.positionOrder < ra.positionOrder THEN 1 ELSE 0 END) AS b_ahead,
     min(race.year) AS first_year, max(race.year) AS last_year
OPTIONAL MATCH (ci:Circuit {circuitId: $circuitId})
RETURN a.forename + ' ' + a.surname AS driver_a, b.forename + ' ' + b.surname AS driver_b,
       c.constructor_name AS constructor, ci.circuit_name AS circuit, shared_races, a_ahead, b_ahead, first_year, last_year
ORDER BY shared_races DESC, constructor LIMIT 10""",
    evidence="""
MATCH p1 = (a:Driver {driverId: $driverId})<-[:BY_DRIVER]-(ra:Result)-[:FOR_RACE]->(race:Race),
      p2 = (race)<-[:FOR_RACE]-(rb:Result)-[:BY_DRIVER]->(b:Driver {driverId: $driverId2}),
      p3 = (ra)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(rb)
WHERE race.year >= $yearFrom AND race.year <= $yearTo AND ($constructorId IS NULL OR c.constructorId = $constructorId)
  AND ($circuitId IS NULL OR EXISTS { (race)-[:AT_CIRCUIT]->(:Circuit {circuitId: $circuitId}) })
RETURN p1, p2, p3 ORDER BY race.date DESC LIMIT 4""",
    optional=["constructorId", "yearFrom", "yearTo", "circuitId"], hops=4, new_vs_m2=False,
    scope="Only races where both drove for the same team; 'ahead' compares the final classification order (positionOrder); "
          "if the circuit column is set, only races at that circuit."))

# h2h_qualifying: two team-mates in qualifying: who out-qualified whom
add(Template(
    "h2h_qualifying", "head_to_head",
    "Two team-mates' qualifying head-to-head: who out-qualified whom in shared sessions.",
    ["driverId", "driverId2"], """
MATCH (a:Driver {driverId: $driverId})<-[:BY_DRIVER]-(qa:Qualifying)-[:FOR_RACE]->(race:Race)<-[:FOR_RACE]-(qb:Qualifying)-[:BY_DRIVER]->(b:Driver {driverId: $driverId2}),
      (qa)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(qb)
WHERE race.year >= $yearFrom AND race.year <= $yearTo
  AND ($constructorId IS NULL OR c.constructorId = $constructorId)
  AND ($circuitId IS NULL OR EXISTS { (race)-[:AT_CIRCUIT]->(:Circuit {circuitId: $circuitId}) })
WITH a, b, c, count(DISTINCT race) AS shared_sessions,
     sum(CASE WHEN qa.position < qb.position THEN 1 ELSE 0 END) AS a_ahead,
     sum(CASE WHEN qb.position < qa.position THEN 1 ELSE 0 END) AS b_ahead
OPTIONAL MATCH (ci:Circuit {circuitId: $circuitId})
RETURN a.forename + ' ' + a.surname AS driver_a, b.forename + ' ' + b.surname AS driver_b,
       c.constructor_name AS constructor, ci.circuit_name AS circuit, shared_sessions, a_ahead, b_ahead
ORDER BY shared_sessions DESC, constructor LIMIT 10""",
    optional=["constructorId", "yearFrom", "yearTo", "circuitId"], hops=4,
    scope="Qualifying data exists from 1994 on; same-team sessions only; if the circuit column is set, only sessions at that circuit."))

# ---------------------------------------------------------------- 4. race and circuit facts
# race_podium: winner and top 3 of one Grand Prix
add(Template(
    "race_podium", "race_facts",
    "Winner and podium of one Grand Prix.",
    ["raceId"], f"""
MATCH (ra:Race {{raceId: $raceId}})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver),
      (r)-[:FOR_CONSTRUCTOR]->(c:Constructor), (ra)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE r.positionOrder <= 3
RETURN ra.year + ' ' + ra.name AS race, toString(ra.date) AS date, ci.circuit_name AS circuit,
       r.positionOrder AS position, {DNAME} AS driver, c.constructor_name AS constructor, r.points AS points
ORDER BY position LIMIT 3""",
    evidence="""
MATCH p = (ci:Circuit)<-[:AT_CIRCUIT]-(ra:Race {raceId: $raceId})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver),
      q = (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE r.positionOrder <= 3
RETURN p, q LIMIT 3""",
    hops=2, scope="Final classification order (positionOrder) of that race."))

# circuit_races: how many Grands Prix a circuit hosted, and in which years
add(Template(
    "circuit_races", "race_facts",
    "How many Grands Prix a circuit hosted, and in which years.",
    ["circuitId"], """
MATCH (c:Circuit {circuitId: $circuitId})<-[:AT_CIRCUIT]-(ra:Race)
WHERE ra.year >= $yearFrom AND ra.year <= $yearTo
WITH c, ra ORDER BY ra.year
RETURN c.circuit_name AS circuit, c.circuit_loc AS location, c.circuit_country AS country,
       count(ra) AS races_held, min(ra.year) AS first_year, max(ra.year) AS last_year,
       collect(DISTINCT ra.name) AS race_names, collect(ra.year)[..40] AS years""",
    optional=["yearFrom", "yearTo"], hops=1,
    scope="Races recorded in the dataset (1950-2024) at that circuit; up to 40 years are listed."))

# circuit_info: where a circuit is: city, country, coordinates
add(Template(
    "circuit_info", "race_facts",
    "Where a circuit is (city, country, coordinates).",
    ["circuitId"], """
MATCH (c:Circuit {circuitId: $circuitId})
RETURN c.circuit_name AS circuit, c.circuit_loc AS location, c.circuit_country AS country,
       c.lat AS latitude, c.lng AS longitude LIMIT 1""",
    hops=0, scope="Circuit properties stored in the graph."))

# circuit_winners: drivers with the most wins at one circuit
add(Template(
    "circuit_winners", "race_facts",
    "Drivers with the most wins at a circuit.",
    ["circuitId"], f"""
OPTIONAL MATCH (tm:Constructor {{constructorId: $constructorId}})
MATCH (c:Circuit {{circuitId: $circuitId}})<-[:AT_CIRCUIT]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE r.position = 1 AND ra.year >= $yearFrom AND ra.year <= $yearTo
  AND ($constructorId IS NULL OR EXISTS {{ (r)-[:FOR_CONSTRUCTOR]->(:Constructor {{constructorId: $constructorId}}) }})
WITH c, d, r, ra, tm ORDER BY ra.year
RETURN c.circuit_name AS circuit, tm.constructor_name AS team, {DNAME} AS driver, count(r) AS wins, collect(ra.year) AS years
ORDER BY wins DESC, driver LIMIT 5""",
    optional=["yearFrom", "yearTo", "constructorId"], hops=3, scope="Wins = classified first place at that circuit. If the team column is set, only results for that team."))

# ---------------------------------------------------------------- 5. qualifying and grid
# driver_qualifying: a driver's poles, Q3 appearances and average qualifying position in a season / range
add(Template(
    "driver_qualifying", "qualifying_grid",
    "A driver's pole positions, Q3 appearances and average qualifying position over a season or range.",
    ["driverId"], f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $yearFrom AND s.year <= $yearTo
  AND ($circuitId IS NULL OR EXISTS {{ (ra)-[:AT_CIRCUIT]->(:Circuit {{circuitId: $circuitId}}) }})
  AND ($constructorId IS NULL OR EXISTS {{ (q)-[:FOR_CONSTRUCTOR]->(:Constructor {{constructorId: $constructorId}}) }})
WITH d, min(s.year) AS first_season, max(s.year) AS last_season,
     count(q) AS qualifying_sessions, sum(CASE WHEN q.position = 1 THEN 1 ELSE 0 END) AS poles,
     sum(CASE WHEN q.q3 IS NOT NULL THEN 1 ELSE 0 END) AS q3_appearances,
     round(toFloat(sum(q.position)) / count(q), 2) AS avg_qualifying_position
OPTIONAL MATCH (tm:Constructor {{constructorId: $constructorId}})
OPTIONAL MATCH (ci:Circuit {{circuitId: $circuitId}})
RETURN {DNAME} AS driver, tm.constructor_name AS team, ci.circuit_name AS circuit, first_season, last_season, qualifying_sessions, poles,
       q3_appearances, avg_qualifying_position LIMIT 1""",
    evidence="""
MATCH p = (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $yearFrom AND s.year <= $yearTo AND q.position = 1
  AND ($circuitId IS NULL OR EXISTS { (ra)-[:AT_CIRCUIT]->(:Circuit {circuitId: $circuitId}) })
  AND ($constructorId IS NULL OR EXISTS { (q)-[:FOR_CONSTRUCTOR]->(:Constructor {constructorId: $constructorId}) })
RETURN p ORDER BY ra.date LIMIT 12""",
    optional=["yearFrom", "yearTo", "constructorId", "circuitId"], hops=3,
    scope="If the team column is set, only sessions driven for that team; if the circuit column is set, only sessions at that circuit. Qualifying sessions recorded from 1994; pole = qualifying position 1 (not the grid after penalties). Q3 exists from 2006."))

# season_poles: drivers with the most poles in a season / range
add(Template(
    "season_poles", "qualifying_grid",
    "Which drivers took the most pole positions in a season or range.",
    ["yearFrom"], f"""
OPTIONAL MATCH (tm:Constructor {{constructorId: $constructorId}})
MATCH (s:Season)<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d:Driver)
WHERE s.year >= $yearFrom AND s.year <= $yearTo AND q.position = 1
  AND ($constructorId IS NULL OR EXISTS {{ (q)-[:FOR_CONSTRUCTOR]->(:Constructor {{constructorId: $constructorId}}) }})
RETURN {DNAME} AS driver, tm.constructor_name AS team, count(q) AS poles
ORDER BY poles DESC, driver LIMIT 5""",
    optional=["yearTo", "constructorId"], hops=3, scope="Qualifying position 1 per race; qualifying is recorded from 1994. If the team column is set, only results for that team."))

# race_grid_gains: drivers who gained the most places from grid to finish in one race
add(Template(
    "race_grid_gains", "qualifying_grid",
    "Drivers who gained the most places from their grid slot to their finish in one race.",
    ["raceId"], """
MATCH (ra:Race {raceId: $raceId})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE r.grid > 0 AND r.position IS NOT NULL AND ($driverId IS NULL OR d.driverId = $driverId)
  AND ($constructorId IS NULL OR EXISTS { (r)-[:FOR_CONSTRUCTOR]->(:Constructor {constructorId: $constructorId}) })
RETURN ra.year + ' ' + ra.name AS race, d.forename + ' ' + d.surname AS driver, r.grid AS grid,
       r.position AS finish, r.grid - r.position AS places_gained
ORDER BY places_gained DESC, finish LIMIT 5""",
    evidence="""
MATCH p = (ra:Race {raceId: $raceId})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE r.grid > 0 AND r.position IS NOT NULL AND ($driverId IS NULL OR d.driverId = $driverId)
  AND ($constructorId IS NULL OR EXISTS { (r)-[:FOR_CONSTRUCTOR]->(:Constructor {constructorId: $constructorId}) })
RETURN p ORDER BY r.grid - r.position DESC LIMIT 5""",
    optional=["driverId", "constructorId"], hops=2,
    scope="Classified finishers that started from a grid slot (pit-lane starts, grid 0, are excluded); optionally one driver or one team's drivers."))

# race_qualifying: NEW: qualifying order of one race (pole first), or one driver's qualifying in it
add(Template(
    "race_qualifying", "qualifying_grid",
    "Qualifying order of one Grand Prix (pole sitter first), or one driver's qualifying in that race.",
    ["raceId"], f"""
MATCH (ra:Race {{raceId: $raceId}})<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d:Driver),
      (q)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE ($driverId IS NULL OR d.driverId = $driverId) AND ($constructorId IS NULL OR c.constructorId = $constructorId)
RETURN ra.year + ' ' + ra.name AS race, q.position AS qualifying_position, {DNAME} AS driver,
       c.constructor_name AS constructor, q.q1 AS q1, q.q2 AS q2, q.q3 AS q3
ORDER BY qualifying_position LIMIT 10""",
    evidence="""
MATCH p = (ra:Race {raceId: $raceId})<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d:Driver)
WHERE ($driverId IS NULL OR d.driverId = $driverId)
  AND ($constructorId IS NULL OR EXISTS { (q)-[:FOR_CONSTRUCTOR]->(:Constructor {constructorId: $constructorId}) })
RETURN p ORDER BY q.position LIMIT 3""",
    optional=["driverId", "constructorId"], hops=2,
    scope="Qualifying session result (from 1994); with a team, only that team's drivers; pole = qualifying position 1, which can differ from the starting grid after penalties; top 10 listed."))

# circuit_poles: NEW: drivers with the most poles at one circuit, or one driver's poles there
add(Template(
    "circuit_poles", "qualifying_grid",
    "Drivers with the most pole positions at one circuit (or one driver's poles there).",
    ["circuitId"], f"""
OPTIONAL MATCH (tm:Constructor {{constructorId: $constructorId}})
MATCH (ci:Circuit {{circuitId: $circuitId}})<-[:AT_CIRCUIT]-(ra:Race)<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d:Driver)
WHERE q.position = 1 AND ra.year >= $yearFrom AND ra.year <= $yearTo AND ($driverId IS NULL OR d.driverId = $driverId)
  AND ($constructorId IS NULL OR EXISTS {{ (q)-[:FOR_CONSTRUCTOR]->(:Constructor {{constructorId: $constructorId}}) }})
WITH ci, d, q, ra, tm ORDER BY ra.year
RETURN ci.circuit_name AS circuit, tm.constructor_name AS team, {DNAME} AS driver, count(q) AS poles, collect(ra.year) AS years
ORDER BY poles DESC, driver LIMIT 5""",
    evidence="""
MATCH p = (ci:Circuit {circuitId: $circuitId})<-[:AT_CIRCUIT]-(ra:Race)<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d:Driver)
WHERE q.position = 1 AND ra.year >= $yearFrom AND ra.year <= $yearTo AND ($driverId IS NULL OR d.driverId = $driverId)
  AND ($constructorId IS NULL OR EXISTS { (q)-[:FOR_CONSTRUCTOR]->(:Constructor {constructorId: $constructorId}) })
RETURN p ORDER BY ra.date DESC LIMIT 8""",
    optional=["driverId", "yearFrom", "yearTo", "constructorId"], hops=3,
    scope="Qualifying position 1 at that circuit; qualifying is recorded from 1994, so earlier poles are not counted. If the team column is set, only results for that team."))

# ---------------------------------------------------------------- 6. pit stops and strategy
# race_fastest_stops: fastest pit stops of one race (optionally only one driver's stops)
add(Template(
    "race_fastest_stops", "pit_stops",
    "The fastest pit stops of one race, with the constructor of each stop.",
    ["raceId"], """
OPTIONAL MATCH (tm:Constructor {constructorId: $constructorId})
MATCH (ra:Race {raceId: $raceId})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver),
      (ra)<-[:FOR_RACE]-(rr:Result)-[:BY_DRIVER]->(d), (rr)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE ($driverId IS NULL OR d.driverId = $driverId)
  AND ($constructorId IS NULL OR c.constructorId = $constructorId)
RETURN ra.year + ' ' + ra.name AS race, tm.constructor_name AS team, d.forename + ' ' + d.surname AS driver,
       c.constructor_name AS constructor, p.stop AS stop, p.lap AS lap, p.duration AS duration_s, p.milliseconds AS milliseconds
ORDER BY milliseconds ASC, lap, driver LIMIT 5""",
    evidence="""
MATCH p = (ra:Race {raceId: $raceId})<-[:FOR_RACE]-(ps:PitStop)-[:BY_DRIVER]->(d:Driver),
      q = (ra)<-[:FOR_RACE]-(rr:Result)-[:BY_DRIVER]->(d), r = (rr)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE ($driverId IS NULL OR d.driverId = $driverId)
  AND ($constructorId IS NULL OR c.constructorId = $constructorId)
RETURN p, q, r ORDER BY ps.milliseconds, ps.lap, d.forename + ' ' + d.surname LIMIT 5""",
    optional=["driverId", "constructorId"], hops=2,
    scope="Pit-lane time as recorded (pit-stop data exists from 2011); constructor = the one on the driver's result in this race; "
          "with a driver: only his stops; with a team: only stops of drivers who raced for that team in this race."))

# race_stop_counts: number of stops per driver in one race + race average (optionally one driver)
add(Template(
    "race_stop_counts", "pit_stops",
    "Number of stops per driver in one race, with each driver's constructor, and the race average.",
    ["raceId"], """
MATCH (ra:Race {raceId: $raceId})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WITH ra, d, count(p) AS stops
MATCH (ra)<-[:FOR_RACE]-(rr:Result)-[:BY_DRIVER]->(d), (rr)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH ra, collect({driverId: d.driverId, driver: d.forename + ' ' + d.surname, constructorId: c.constructorId,
                  constructor: c.constructor_name, stops: stops}) AS per_driver, avg(stops) AS mean_stops
UNWIND per_driver AS row
WITH ra, row, mean_stops WHERE ($driverId IS NULL OR row.driverId = $driverId)
  AND ($constructorId IS NULL OR row.constructorId = $constructorId)
RETURN ra.year + ' ' + ra.name AS race, row.driver AS driver, row.constructor AS constructor, row.stops AS stops,
       round(mean_stops, 2) AS race_avg_stops
ORDER BY stops DESC, driver LIMIT 25""",
    optional=["driverId", "constructorId"], hops=2,
    scope="Only drivers with at least one recorded stop are counted (pit-stop data from 2011); constructor = the one on the driver's result "
          "in this race; the race average always covers every driver; with a driver or team, only those rows are listed."))

# race_stop_extremes: the fastest and the slowest regular stop of one race, plus the count of longer stops
add(Template(
    "race_stop_extremes", "pit_stops",
    f"The fastest and the slowest pit stop of one race, with the constructor of each; stops over {REGULAR_STOP_S} s are counted, not ranked.",
    ["raceId"], f"""
OPTIONAL MATCH (tm:Constructor {{constructorId: $constructorId}})
MATCH (ra:Race {{raceId: $raceId}})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver),
      (ra)<-[:FOR_RACE]-(rr:Result)-[:BY_DRIVER]->(d), (rr)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE ($driverId IS NULL OR d.driverId = $driverId)
  AND ($constructorId IS NULL OR c.constructorId = $constructorId)
WITH ra, tm, p, {DNAME} AS driver, c.constructor_name AS constructor
ORDER BY p.milliseconds, p.lap, driver
WITH ra, tm, collect({{driver: driver, constructor: constructor, stop: p.stop, lap: p.lap, duration_s: p.duration,
                      milliseconds: p.milliseconds}}) AS stops
WITH ra, tm, stops, [s IN stops WHERE s.milliseconds <= {REGULAR_STOP_MAX_MS}] AS regular
UNWIND CASE WHEN size(regular) = 0 THEN [{{extreme: null, s: {{}}}}]
            ELSE [{{extreme: 'fastest', s: head(regular)}},
                  {{extreme: 'slowest', s: [s IN regular WHERE s.milliseconds = last(regular).milliseconds][0]}}] END AS x
WITH ra, tm, x, size(stops) - size(regular) AS longer
RETURN ra.year + ' ' + ra.name AS race, tm.constructor_name AS team, x.extreme AS extreme, x.s.driver AS driver,
       x.s.constructor AS constructor, x.s.stop AS stop, x.s.lap AS lap, x.s.duration_s AS duration_s,
       x.s.milliseconds AS milliseconds, longer AS stops_over_limit LIMIT 2""",
    evidence=f"""
MATCH (ra:Race {{raceId: $raceId}})<-[:FOR_RACE]-(ps:PitStop)-[:BY_DRIVER]->(d:Driver),
      (ra)<-[:FOR_RACE]-(rr:Result)-[:BY_DRIVER]->(d), (rr)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE ($driverId IS NULL OR d.driverId = $driverId)
  AND ($constructorId IS NULL OR c.constructorId = $constructorId)
WITH ps ORDER BY ps.milliseconds, ps.lap, {DNAME}
WITH collect(ps) AS stops
WITH [s IN stops WHERE s.milliseconds <= {REGULAR_STOP_MAX_MS}] AS regular
UNWIND [head(regular), [s IN regular WHERE s.milliseconds = last(regular).milliseconds][0]] AS ps
MATCH p = (ra:Race {{raceId: $raceId}})<-[:FOR_RACE]-(ps)-[:BY_DRIVER]->(d:Driver),
      q = (ra)<-[:FOR_RACE]-(rr:Result)-[:BY_DRIVER]->(d), r = (rr)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN p, q, r LIMIT 2""",
    optional=["driverId", "constructorId"], hops=2,
    scope=f"Pit-lane time as recorded (pit-stop data from 2011); fastest and slowest are taken from the stops of {REGULAR_STOP_S} s or "
          f"less (on equal times, the earlier lap, then the driver name); stops over {REGULAR_STOP_S} s (red flags, repairs) are only "
          "counted in stops_over_limit, and a single row with an empty extreme means every stop was over that limit; constructor = the one on the driver's result in this race; "
          "with a driver or team, only those stops."))

# driver_pit_summary: a driver's pit stops over a season / range: count, per race, fastest, average
add(Template(
    "driver_pit_summary", "pit_stops",
    "A driver's pit stops over a season or range: total, per race, fastest and median-free average time.",
    ["driverId"], f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $yearFrom AND s.year <= $yearTo
  AND ($circuitId IS NULL OR EXISTS {{ (ra)-[:AT_CIRCUIT]->(:Circuit {{circuitId: $circuitId}}) }})
  AND ($constructorId IS NULL OR EXISTS {{ MATCH (d)<-[:BY_DRIVER]-(rr:Result)-[:FOR_RACE]->(ra) MATCH (rr)-[:FOR_CONSTRUCTOR]->(:Constructor {{constructorId: $constructorId}}) }})
WITH d, min(s.year) AS first_season, max(s.year) AS last_season,
     count(DISTINCT ra) AS races_with_stops, count(p) AS stops,
     round(toFloat(count(p)) / count(DISTINCT ra), 2) AS stops_per_race,
     min(p.milliseconds) AS fastest_stop_ms,
     round(avg(CASE WHEN p.milliseconds <= {REGULAR_STOP_MAX_MS} THEN p.milliseconds END)) AS avg_stop_ms_under_60s
OPTIONAL MATCH (ci:Circuit {{circuitId: $circuitId}})
OPTIONAL MATCH (tm:Constructor {{constructorId: $constructorId}})
RETURN {DNAME} AS driver, ci.circuit_name AS circuit, tm.constructor_name AS team, first_season, last_season, races_with_stops, stops, stops_per_race,
       fastest_stop_ms, avg_stop_ms_under_60s LIMIT 1""",
    optional=["yearFrom", "yearTo", "circuitId", "constructorId"], hops=3,
    scope=f"Pit-stop data from 2011; the average leaves out stops over {REGULAR_STOP_S} s (red flags, repairs); if the circuit column is set, only races at that circuit; if the team column is set, only races driven for that team."))

# ---------------------------------------------------------------- 7. season and history
# season_points_table: top 5 drivers by points in a season (summed race points, not official standings)
add(Template(
    "season_points_table", "season_history",
    "Drivers with the most points in a season (from race results).",
    ["yearFrom"], f"""
OPTIONAL MATCH (tm:Constructor {{constructorId: $constructorId}})
MATCH (s:Season {{year: $yearFrom}})<-[:IN_SEASON]-(:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE true
  AND ($constructorId IS NULL OR EXISTS {{ (r)-[:FOR_CONSTRUCTOR]->(:Constructor {{constructorId: $constructorId}}) }})
WITH d, tm, sum(r.points) AS points, sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins
RETURN {DNAME} AS driver, tm.constructor_name AS team, points, wins
ORDER BY points DESC, wins DESC, driver LIMIT 5""",
    optional=["constructorId"], hops=3, new_vs_m2=False,
    scope="Sum of Grand Prix points in the graph; sprint points (2021+) are not included, so totals can differ from the official standings. If the team column is set, only results for that team."))

# season_constructor_table: top 5 teams by points in a season (summed race points)
add(Template(
    "season_constructor_table", "season_history",
    "Constructors with the most points in a season (from race results).",
    ["yearFrom"], """
MATCH (s:Season {year: $yearFrom})<-[:IN_SEASON]-(:Race)<-[:FOR_RACE]-(r:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH c, sum(r.points) AS points, sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins
RETURN c.constructor_name AS constructor, points, wins
ORDER BY points DESC, wins DESC, constructor LIMIT 5""",
    hops=3, scope="Sum of the team's Grand Prix points in the graph; no sprints, no penalties."))

# season_overview: how many races, drivers and teams a season had
add(Template(
    "season_overview", "season_history",
    "How many races, drivers and constructors took part in a season.",
    ["yearFrom"], """
MATCH (s:Season {year: $yearFrom})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver),
      (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN s.year AS season, count(DISTINCT ra) AS races, count(DISTINCT d) AS drivers, count(DISTINCT c) AS constructors""",
    hops=3, scope="Every driver with a result row in that season (including non-starters recorded in results)."))

# team_changes: drivers whose main team differed between two seasons
# The EXISTS checks drop every row when a season has no results, and grouping by the two seasons then returns no row
# (no data) instead of a row of zeros. When both seasons have results every driver reaches the total, so nobody
# changing teams gives drivers_changed = 0 (a true zero).
add(Template(
    "team_changes", "season_history",
    "Drivers whose main team differed between two seasons. 0 is a true answer; a season without results gives no data.",
    ["yearFrom", "yearTo"], """
MATCH (s:Season)<-[:IN_SEASON]-(:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver),
      (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE s.year IN [$yearFrom, $yearTo]
  AND EXISTS { (:Season {year: $yearFrom})<-[:IN_SEASON]-(:Race)<-[:FOR_RACE]-(:Result) }
  AND EXISTS { (:Season {year: $yearTo})<-[:IN_SEASON]-(:Race)<-[:FOR_RACE]-(:Result) }
WITH d, s.year AS season, c, count(r) AS entries
ORDER BY entries DESC, c.constructorId ASC
WITH d, season, head(collect(c.constructor_name)) AS team
WITH d, head(collect(CASE WHEN season = $yearFrom THEN team END)) AS team_from,
        head(collect(CASE WHEN season = $yearTo THEN team END)) AS team_to
WITH d.forename + ' ' + d.surname AS driver, team_from, team_to,
     team_from IS NOT NULL AND team_to IS NOT NULL AND team_from <> team_to AS changed
ORDER BY driver
RETURN $yearFrom AS season_from, $yearTo AS season_to, sum(CASE WHEN changed THEN 1 ELSE 0 END) AS drivers_changed,
       collect(CASE WHEN changed THEN driver + ' (' + team_from + ' -> ' + team_to + ')' END) AS changes""",
    hops=3, new_vs_m2=False,
    scope="Main team = the constructor with most entries that season; only drivers who raced in both seasons; "
          "0 drivers changed is a true answer."))

# ---------------------------------------------------------------- 8. driver profile (our extra intent)
# season_race_winners: NEW: every race of one season with its winner (optionally only one driver's / one team's wins)
add(Template(
    "season_race_winners", "season_history",
    "Every Grand Prix of one season with its date, circuit, winner and winning team; optionally only one driver's or one team's wins.",
    ["yearFrom"], """
MATCH (s:Season {year: $yearFrom})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver),
      (r)-[:FOR_CONSTRUCTOR]->(c:Constructor), (ra)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE r.positionOrder = 1 AND ($driverId IS NULL OR d.driverId = $driverId)
  AND ($constructorId IS NULL OR c.constructorId = $constructorId)
WITH ra, ci, d, c ORDER BY ra.round
WITH collect({round: ra.round, race: ra.name, date: toString(ra.date), circuit: ci.circuit_name,
              winner: d.forename + ' ' + d.surname, constructor: c.constructor_name}) AS wins
WITH wins, reduce(acc = [], w IN wins | CASE WHEN w.winner IN acc THEN acc ELSE acc + w.winner END) AS winners
UNWIND wins AS w
RETURN w.round AS round, w.race AS race, w.date AS date, w.circuit AS circuit, w.winner AS winner,
       w.constructor AS constructor, size(wins) AS races_listed, size(winners) AS different_winners
ORDER BY round LIMIT 25""",
    evidence="""
MATCH p = (s:Season {year: $yearFrom})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver),
      q = (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE r.positionOrder = 1 AND ($driverId IS NULL OR d.driverId = $driverId)
  AND ($constructorId IS NULL OR c.constructorId = $constructorId)
RETURN p, q ORDER BY ra.round LIMIT 10""",
    optional=["driverId", "constructorId"], hops=3,
    scope="Winner = first in the final classification of each Grand Prix of that season (no sprints); at most 25 races listed; "
          "races_listed and different_winners count the listed races and their distinct winners."))

# driver_profile: who a driver is: nationality, birth date, code, number, teams and seasons, and the debut
add(Template(
    "driver_profile", "driver_profile",
    "Who a driver is: nationality, date of birth, code, the teams and seasons in the graph, and the debut (first start).",
    ["driverId"], f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(r:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor),
      (r)-[:FOR_RACE]->(ra:Race)
WITH d, c, min(ra.year) AS from_year, max(ra.year) AS to_year ORDER BY from_year
WITH d, min(from_year) AS first_season, max(to_year) AS last_season,
     collect(c.constructor_name + ' (' + from_year + '-' + to_year + ')') AS teams
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(start:Result)-[:FOR_RACE]->(start_race:Race), (start)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN {DNQ}
WITH d, first_season, last_season, teams, start_race ORDER BY start_race.date, start_race.raceId
WITH d, first_season, last_season, teams, head(collect(start_race)) AS debut
RETURN {DNAME} AS driver, d.nationality AS nationality, toString(d.dob) AS date_of_birth,
       d.code AS code, d.number AS permanent_number, first_season, last_season, teams,
       debut.year + ' ' + debut.name AS first_race, toString(debut.date) AS first_race_date,
       duration.between(d.dob, debut.date).years AS age_at_debut LIMIT 1""",
    evidence=f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(r:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH d, c, min(r.resultId) AS rid
MATCH p = (d)<-[:BY_DRIVER]-(r:Result {{resultId: rid}})-[:FOR_CONSTRUCTOR]->(c)
RETURN p LIMIT 10
UNION
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(start:Result)-[:FOR_RACE]->(start_race:Race), (start)-[:HAS_STATUS]->(st:Status)
WHERE NOT st.status IN {DNQ}
WITH d, start, start_race ORDER BY start_race.date, start_race.raceId LIMIT 1
MATCH p = (d)<-[:BY_DRIVER]-(start)-[:FOR_RACE]->(start_race)
RETURN p""",
    hops=2, scope="Driver properties and the constructors of the driver's result rows; debut = the first start (entries marked Did not "
                  "qualify, Did not prequalify or Withdrew are not starts); age_at_debut in whole years on that date."))

# driver_retirements: how a driver's races ended: classified finishes vs top retirement reasons
add(Template(
    "driver_retirements", "driver_profile",
    "How a driver's races ended: classified finishes vs. the most common retirement reasons.",
    ["driverId"], f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(r:Result)-[:HAS_STATUS]->(st:Status),
      (r)-[:FOR_RACE]->(ra:Race)
WHERE ra.year >= $yearFrom AND ra.year <= $yearTo
  AND ($circuitId IS NULL OR EXISTS {{ (ra)-[:AT_CIRCUIT]->(:Circuit {{circuitId: $circuitId}}) }})
  AND ($constructorId IS NULL OR EXISTS {{ (r)-[:FOR_CONSTRUCTOR]->(:Constructor {{constructorId: $constructorId}}) }})
WITH d, CASE WHEN {CLASSIFIED} THEN 'Classified finish' ELSE st.status END AS outcome, count(r) AS entries
OPTIONAL MATCH (ci:Circuit {{circuitId: $circuitId}})
OPTIONAL MATCH (tm:Constructor {{constructorId: $constructorId}})
RETURN {DNAME} AS driver, ci.circuit_name AS circuit, tm.constructor_name AS team, outcome, entries ORDER BY entries DESC, outcome LIMIT 8""",
    optional=["yearFrom", "yearTo", "circuitId", "constructorId"], hops=2,
    scope="'Classified finish' = Finished or +N Laps; top 8 outcomes; if the circuit column is set, only races at that circuit; if the team column is set, only races driven for that team."))

# ---------------------------------------------------------------- prediction context (pre-race facts only)
# ctx_driver_at_circuit_before: prediction context: driver's record at the circuit, only races before the scored race
add(Template(
    "ctx_driver_at_circuit_before", "podium_prediction",
    "Driver's record at the circuit in races strictly before the scored race date.",
    ["driverId", "circuitId", "beforeDate"], f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuitId}}),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE ra.date < date($beforeDate) AND NOT st.status IN {DNQ}
RETURN {DNAME} AS driver, c.circuit_name AS circuit, count(DISTINCT ra) AS starts_before,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins_before,
       sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS podiums_before,
       max(ra.year) AS last_visit""",
    hops=3, scope="Only races before the scored race's date."))

# ctx_constructor_reliability_before: prediction context: team reliability in the seasons before the scored race
add(Template(
    "ctx_constructor_reliability_before", "podium_prediction",
    "Constructor reliability over the 3 seasons before the scored race, up to the day before it.",
    ["constructorId", "beforeDate", "yearFrom"], f"""
MATCH (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE ra.date < date($beforeDate) AND ra.year >= $yearFrom
WITH c, count(r) AS entries, sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END) AS classified
RETURN c.constructor_name AS constructor, entries AS entries_before, classified AS classified_before,
       round(toFloat(classified) / entries, 4) AS reliability_before""",
    hops=2, scope="Races from yearFrom up to (not including) the scored race."))

# ctx_driver_season_before: prediction context: driver's points, wins, podiums so far that season, before the race
add(Template(
    "ctx_driver_season_before", "podium_prediction",
    "Driver's points, wins and podiums so far in the season, before the scored race.",
    ["driverId", "beforeDate", "yearFrom"], f"""
MATCH (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season {{year: $yearFrom}})
WHERE ra.date < date($beforeDate)
RETURN {DNAME} AS driver, s.year AS season, count(r) AS races_before, sum(r.points) AS points_before,
       sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins_before,
       sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS podiums_before""",
    hops=3, scope="Grand Prix results of that season before the scored race; no sprints."))


# Which template answers a question of an intent, by the slots it has (first match wins; see router).
INTENTS = {
    "driver_performance": "Driver results: points, wins, podiums, average finish (season, range, career, at a circuit, in one race).",
    "constructor_performance": "Team results: points, wins, podiums, reliability and retirement reasons over a period or at a circuit.",
    "head_to_head": "Two drivers compared in shared races or qualifying as team-mates.",
    "race_facts": "Race winner/podium, races held at a circuit, circuit location, most wins at a circuit.",
    "qualifying_grid": "Poles, Q3 appearances, average qualifying, qualifying order of one race, poles at a circuit, places gained.",
    "pit_stops": "Fastest pit stops in a race, its fastest and slowest stop, stops per driver, a driver's pit-stop summary.",
    "season_history": "Season points leaders (drivers / constructors), season size, team changes between seasons.",
    "driver_profile": "Who a driver is (nationality, birth date, teams) and how his races ended.",
    "podium_prediction": "Predict whether a driver finishes on the podium of a race (opens the prediction view).",
    "out_of_scope": "Anything the graph cannot answer (weather, salaries, tyres, lap-by-lap, non-F1).",
}


def defaults(params):
    """Fill optional year bounds and nullable slots so every $parameter exists."""
    p = dict(params)
    p.setdefault("yearFrom", YEAR_MIN)
    p.setdefault("yearTo", p["yearFrom"] if "yearFrom" in params and "yearTo" not in params else YEAR_MAX)
    p.setdefault("constructorId", None)
    p.setdefault("driverId", None)
    p.setdefault("circuitId", None)        # optional circuit filter (reliability, retirements, head-to-head, pit summary)          # optional driver filter (race_qualifying, circuit_poles, race pit stops)
    return p


# Evidence subgraphs for the retrieval trace (a small, LIMITed sample of the paths each answer was read from).
YR = "s.year >= $yearFrom AND s.year <= $yearTo"
_EVIDENCE = {
    "driver_by_season": f"""
MATCH p = (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {YR}
  AND ($constructorId IS NULL OR EXISTS {{ (r)-[:FOR_CONSTRUCTOR]->(:Constructor {{constructorId: $constructorId}}) }})
  AND ($circuitId IS NULL OR EXISTS {{ (ra)-[:AT_CIRCUIT]->(:Circuit {{circuitId: $circuitId}}) }})
RETURN p ORDER BY r.points DESC, ra.date LIMIT 10""",
    "constructor_summary": f"""
MATCH p = (c:Constructor {{constructorId: $constructorId}})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {YR}
RETURN p ORDER BY r.points DESC, ra.date LIMIT 10""",
    "constructor_reliability": """
MATCH p = (c:Constructor {constructorId: $constructorId})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race),
      q = (r)-[:HAS_STATUS]->(st:Status)
WHERE ra.year >= $yearFrom AND ra.year <= $yearTo
  AND ($circuitId IS NULL OR EXISTS { (ra)-[:AT_CIRCUIT]->(:Circuit {circuitId: $circuitId}) })
RETURN p, q ORDER BY ra.date DESC LIMIT 8""",
    "h2h_qualifying": """
MATCH p1 = (a:Driver {driverId: $driverId})<-[:BY_DRIVER]-(qa:Qualifying)-[:FOR_RACE]->(race:Race),
      p2 = (race)<-[:FOR_RACE]-(qb:Qualifying)-[:BY_DRIVER]->(b:Driver {driverId: $driverId2}),
      p3 = (qa)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(qb)
WHERE race.year >= $yearFrom AND race.year <= $yearTo AND ($constructorId IS NULL OR c.constructorId = $constructorId)
  AND ($circuitId IS NULL OR EXISTS { (race)-[:AT_CIRCUIT]->(:Circuit {circuitId: $circuitId}) })
RETURN p1, p2, p3 ORDER BY race.date DESC LIMIT 4""",
    "circuit_races": f"""
MATCH p = (c:Circuit {{circuitId: $circuitId}})<-[:AT_CIRCUIT]-(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {YR}
RETURN p ORDER BY ra.date DESC LIMIT 10""",
    "circuit_info": """
MATCH p = (c:Circuit {circuitId: $circuitId})<-[:AT_CIRCUIT]-(ra:Race)
RETURN p ORDER BY ra.date DESC LIMIT 3""",
    "circuit_winners": """
MATCH p = (c:Circuit {circuitId: $circuitId})<-[:AT_CIRCUIT]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE r.position = 1 AND ra.year >= $yearFrom AND ra.year <= $yearTo
  AND ($constructorId IS NULL OR EXISTS { (r)-[:FOR_CONSTRUCTOR]->(:Constructor {constructorId: $constructorId}) })
RETURN p ORDER BY ra.date DESC LIMIT 8""",
    "season_poles": f"""
MATCH p = (s:Season)<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d:Driver)
WHERE {YR} AND q.position = 1
  AND ($constructorId IS NULL OR EXISTS {{ (q)-[:FOR_CONSTRUCTOR]->(:Constructor {{constructorId: $constructorId}}) }})
RETURN p ORDER BY ra.date LIMIT 10""",
    "race_stop_counts": """
MATCH p = (ra:Race {raceId: $raceId})<-[:FOR_RACE]-(ps:PitStop)-[:BY_DRIVER]->(d:Driver),
      q = (ra)<-[:FOR_RACE]-(rr:Result)-[:BY_DRIVER]->(d), r = (rr)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE ($driverId IS NULL OR d.driverId = $driverId)
  AND ($constructorId IS NULL OR c.constructorId = $constructorId)
RETURN p, q, r ORDER BY ps.stop, ps.lap LIMIT 10""",
    "driver_pit_summary": f"""
MATCH p = (d:Driver {{driverId: $driverId}})<-[:BY_DRIVER]-(ps:PitStop)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season)
WHERE {YR}
  AND ($circuitId IS NULL OR EXISTS {{ (ra)-[:AT_CIRCUIT]->(:Circuit {{circuitId: $circuitId}}) }})
  AND ($constructorId IS NULL OR EXISTS {{ MATCH (d)<-[:BY_DRIVER]-(rr:Result)-[:FOR_RACE]->(ra) MATCH (rr)-[:FOR_CONSTRUCTOR]->(:Constructor {{constructorId: $constructorId}}) }})
RETURN p ORDER BY ra.date, ps.stop LIMIT 10""",
    "season_points_table": """
MATCH p = (s:Season {year: $yearFrom})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE r.position = 1
  AND ($constructorId IS NULL OR EXISTS { (r)-[:FOR_CONSTRUCTOR]->(:Constructor {constructorId: $constructorId}) })
RETURN p ORDER BY ra.date LIMIT 10""",
    "season_constructor_table": """
MATCH p = (s:Season {year: $yearFrom})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE r.position = 1
RETURN p ORDER BY ra.date LIMIT 10""",
    "season_overview": """
MATCH p = (s:Season {year: $yearFrom})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver),
      q = (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE r.position = 1
RETURN p, q ORDER BY ra.date LIMIT 8""",
    "team_changes": """
MATCH p = (s1:Season {year: $yearFrom})<-[:IN_SEASON]-(ra1:Race)<-[:FOR_RACE]-(r1:Result)-[:BY_DRIVER]->(d:Driver)
          <-[:BY_DRIVER]-(r2:Result)-[:FOR_RACE]->(ra2:Race)-[:IN_SEASON]->(s2:Season {year: $yearTo}),
      q1 = (r1)-[:FOR_CONSTRUCTOR]->(c1:Constructor), q2 = (r2)-[:FOR_CONSTRUCTOR]->(c2:Constructor)
WHERE ra1.round = 1 AND ra2.round = 1 AND c1 <> c2
RETURN p, q1, q2 LIMIT 4""",
    "driver_retirements": """
MATCH p = (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race),
      q = (r)-[:HAS_STATUS]->(st:Status)
WHERE ra.year >= $yearFrom AND ra.year <= $yearTo AND NOT (st.status = 'Finished' OR st.status STARTS WITH '+')
  AND ($circuitId IS NULL OR EXISTS { (ra)-[:AT_CIRCUIT]->(:Circuit {circuitId: $circuitId}) })
  AND ($constructorId IS NULL OR EXISTS { (r)-[:FOR_CONSTRUCTOR]->(:Constructor {constructorId: $constructorId}) })
RETURN p, q ORDER BY ra.date DESC LIMIT 8""",
    "ctx_driver_at_circuit_before": """
MATCH p = (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId})
WHERE ra.date < date($beforeDate)
RETURN p ORDER BY ra.date DESC LIMIT 8""",
    "ctx_constructor_reliability_before": """
MATCH p = (c:Constructor {constructorId: $constructorId})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race),
      q = (r)-[:HAS_STATUS]->(st:Status)
WHERE ra.date < date($beforeDate) AND ra.year >= $yearFrom
RETURN p, q ORDER BY ra.date DESC LIMIT 8""",
    "ctx_driver_season_before": """
MATCH p = (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(s:Season {year: $yearFrom})
WHERE ra.date < date($beforeDate)
RETURN p ORDER BY ra.date LIMIT 11""",
}
for _n, _q in _EVIDENCE.items():
    if not T[_n].evidence:
        T[_n].evidence = _q
