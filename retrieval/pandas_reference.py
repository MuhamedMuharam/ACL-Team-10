"""Independent pandas versions of every Cypher template, computed from the raw CSVs in data/.

Used only by tests/test_templates_live.py to cross-check the graph answers. The graph stores the raw
Ergast values (no M1 cleaning), so these functions use the raw CSVs too.
Only the 60 s regular-stop cut-off is shared with the templates: it is a definition (CONTEXT.md), not query logic.
"""
import os

import numpy as np
import pandas as pd

from retrieval.templates import REGULAR_STOP_MAX_MS

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DNQ = {"Did not qualify", "Did not prequalify", "Withdrew"}


def load(data_dir=os.path.join(REPO, "data")):
    na = dict(na_values=[r"\N", ""], keep_default_na=False)
    t = {n: pd.read_csv(f"{data_dir}/{n}.csv", **na) for n in
         ["results", "races", "drivers", "constructors", "circuits", "status", "qualifying", "pit_stops"]}
    t["races"]["date"] = pd.to_datetime(t["races"]["date"])
    t["drivers"]["name"] = t["drivers"]["forename"] + " " + t["drivers"]["surname"]
    res = (t["results"].merge(t["races"][["raceId", "year", "date", "name", "circuitId"]], on="raceId")
           .merge(t["status"], on="statusId"))
    res["classified"] = (res["status"] == "Finished") | res["status"].str.startswith("+")
    t["res"] = res
    t["q"] = t["qualifying"].merge(t["races"][["raceId", "year"]], on="raceId")
    t["ps"] = t["pit_stops"].merge(t["races"][["raceId", "year", "name"]], on="raceId")
    # a stop's constructor is the one on the driver's result in the same race (one result per driver and race from 2011)
    team = t["results"].loc[t["results"]["raceId"].isin(t["ps"]["raceId"]), ["raceId", "driverId", "constructorId"]].merge(
        t["constructors"][["constructorId", "name"]].rename(columns={"name": "constructor"}), on="constructorId")
    t["ps"] = t["ps"].merge(team[["raceId", "driverId", "constructor"]], on=["raceId", "driverId"], how="left", validate="many_to_one")
    return t


def _circ(t, df, p):
    """Optional circuit filter (circuitId in the params) for tables that have a raceId."""
    if p.get("circuitId") is None:
        return df
    return df[df["raceId"].isin(t["races"].loc[t["races"]["circuitId"] == p["circuitId"], "raceId"])]


def _team(df, p):
    """Optional team filter for results / qualifying rows (both carry constructorId)."""
    return df if p.get("constructorId") is None else df[df["constructorId"] == p["constructorId"]]


def _team_pit(t, df, p):
    """Optional team filter for pit stops: the driver's result in the same race carries the team."""
    if p.get("constructorId") is None:
        return df
    k = t["results"].loc[t["results"]["constructorId"] == p["constructorId"], ["raceId", "driverId"]].drop_duplicates()
    return df.merge(k, on=["raceId", "driverId"])


def _yr(df, p, col="year"):
    return df[(df[col] >= p["yearFrom"]) & (df[col] <= p["yearTo"])]


def driver_summary(t, p):
    r = _yr(t["res"][t["res"]["driverId"] == p["driverId"]], p)
    if p.get("constructorId") is not None:
        r = r[r["constructorId"] == p["constructorId"]]
    if r.empty:
        return []
    return [{"race_entries": len(r), "points": r["points"].sum(), "wins": int((r["position"] == 1).sum()),
             "podiums": int((r["position"] <= 3).sum()), "avg_finish_order": round(r["positionOrder"].sum() / len(r), 2)}]


def driver_by_season(t, p):
    r = _team(_circ(t, _yr(t["res"][t["res"]["driverId"] == p["driverId"]], p), p), p)
    g = r.groupby("year").agg(race_entries=("resultId", "size"), points=("points", "sum"),
                              wins=("position", lambda s: int((s == 1).sum())), podiums=("position", lambda s: int((s <= 3).sum())))
    return [{"season": y, **row} for y, row in g.head(25).to_dict("index").items()]


def driver_at_circuit(t, p):
    r = _team(_yr(t["res"][(t["res"]["driverId"] == p["driverId"]) & (t["res"]["circuitId"] == p["circuitId"])], p), p)
    r = r[~r["status"].isin(DNQ)]
    if r.empty:
        return []
    return [{"starts": r["raceId"].nunique(), "wins": int((r["position"] == 1).sum()), "podiums": int((r["position"] <= 3).sum()),
             "avg_finish_order": round(r["positionOrder"].sum() / len(r), 2)}]


def constructor_summary(t, p):
    r = _yr(t["res"][t["res"]["constructorId"] == p["constructorId"]], p)
    if r.empty:
        return []
    return [{"car_entries": len(r), "points": r["points"].sum(), "wins": int((r["position"] == 1).sum()),
             "podiums": int((r["position"] <= 3).sum())}]


def constructor_reliability(t, p):
    r = _circ(t, _yr(t["res"][t["res"]["constructorId"] == p["constructorId"]], p), p)
    if r.empty:
        return []
    return [{"entries": len(r), "classified": int(r["classified"].sum()), "reliability": round(r["classified"].mean(), 4)}]


def constructor_retirements(t, p):
    r = _circ(t, _yr(t["res"][(t["res"]["constructorId"] == p["constructorId"]) & ~t["res"]["classified"]], p), p)
    c = r.groupby("status").size().reset_index(name="entries").sort_values(["entries", "status"], ascending=[False, True])
    return c.head(8).to_dict("records")


def _shared(a, b, key, p):
    m = a.merge(b, on=["raceId", "constructorId"], suffixes=("_a", "_b"))
    m = m[(m["year_a"] >= p["yearFrom"]) & (m["year_a"] <= p["yearTo"])]
    if p.get("constructorId") is not None:
        m = m[m["constructorId"] == p["constructorId"]]
    return m


def h2h_race(t, p):
    a = _circ(t, t["res"][t["res"]["driverId"] == p["driverId"]], p)
    b = t["res"][t["res"]["driverId"] == p["driverId2"]]
    m = _shared(a, b, "positionOrder", p)
    out = []
    for cid, g in m.groupby("constructorId"):
        out.append({"constructorId": cid, "shared_races": g["raceId"].nunique(),
                    "a_ahead": int((g["positionOrder_a"] < g["positionOrder_b"]).sum()),
                    "b_ahead": int((g["positionOrder_b"] < g["positionOrder_a"]).sum())})
    return sorted(out, key=lambda r: -r["shared_races"])


def h2h_qualifying(t, p):
    a = _circ(t, t["q"][t["q"]["driverId"] == p["driverId"]], p)
    b = t["q"][t["q"]["driverId"] == p["driverId2"]]
    m = _shared(a, b, "position", p)
    out = []
    for cid, g in m.groupby("constructorId"):
        out.append({"constructorId": cid, "shared_sessions": g["raceId"].nunique(),
                    "a_ahead": int((g["position_a"] < g["position_b"]).sum()),
                    "b_ahead": int((g["position_b"] < g["position_a"]).sum())})
    return sorted(out, key=lambda r: -r["shared_sessions"])


def race_podium(t, p):
    r = t["res"][(t["res"]["raceId"] == p["raceId"]) & (t["res"]["positionOrder"] <= 3)].sort_values("positionOrder")
    r = r.merge(t["drivers"][["driverId", "name"]], on="driverId")
    return [{"position": int(x.positionOrder), "driver": x.name_y} for x in r.itertuples()]


def circuit_races(t, p):
    r = _yr(t["races"][t["races"]["circuitId"] == p["circuitId"]], p)
    if r.empty:
        return []
    return [{"races_held": len(r), "first_year": int(r["year"].min()), "last_year": int(r["year"].max())}]


def circuit_info(t, p):
    c = t["circuits"][t["circuits"]["circuitId"] == p["circuitId"]]
    return [{"location": x.location, "country": x.country} for x in c.itertuples()]


def circuit_winners(t, p):
    r = _team(_yr(t["res"][(t["res"]["circuitId"] == p["circuitId"]) & (t["res"]["position"] == 1)], p), p)
    r = r.merge(t["drivers"][["driverId", "name"]], on="driverId")
    c = r.groupby("name_y").size().reset_index(name="wins").sort_values(["wins", "name_y"], ascending=[False, True])
    return [{"driver": x.name_y, "wins": int(x.wins)} for x in c.head(5).itertuples()]


def driver_qualifying(t, p):
    q = _circ(t, _yr(t["q"][t["q"]["driverId"] == p["driverId"]], p), p)
    if p.get("constructorId") is not None:
        q = q[q["constructorId"] == p["constructorId"]]
    if q.empty:
        return []
    return [{"qualifying_sessions": len(q), "poles": int((q["position"] == 1).sum()), "q3_appearances": int(q["q3"].notna().sum()),
             "avg_qualifying_position": round(q["position"].sum() / len(q), 2)}]


def season_poles(t, p):
    q = _team(_yr(t["q"][t["q"]["position"] == 1], p), p).merge(t["drivers"][["driverId", "name"]], on="driverId")
    c = q.groupby("name").size().reset_index(name="poles").sort_values(["poles", "name"], ascending=[False, True])
    return [{"driver": x.name, "poles": int(x.poles)} for x in c.head(5).itertuples()]


def race_grid_gains(t, p):
    r = _team(t["res"][(t["res"]["raceId"] == p["raceId"]) & (t["res"]["grid"] > 0) & t["res"]["position"].notna()], p).copy()
    if p.get("driverId") is not None:
        r = r[r["driverId"] == p["driverId"]]
    r["places_gained"] = r["grid"] - r["position"]
    r = r.sort_values(["places_gained", "position"], ascending=[False, True]).head(5)
    return [{"driverId": int(x.driverId), "places_gained": int(x.places_gained)} for x in r.itertuples()]


def race_fastest_stops(t, p):
    s = _team_pit(t, t["ps"][t["ps"]["raceId"] == p["raceId"]], p)
    if p.get("driverId") is not None:
        s = s[s["driverId"] == p["driverId"]]
    s = s.merge(t["drivers"][["driverId", "name"]].rename(columns={"name": "driver"}), on="driverId").sort_values(["milliseconds", "lap", "driver"]).head(5)
    return [{"milliseconds": int(x.milliseconds), "lap": int(x.lap), "driver": x.driver, "constructor": x.constructor} for x in s.itertuples()]


def race_stop_extremes(t, p):
    s = _team_pit(t, t["ps"][t["ps"]["raceId"] == p["raceId"]], p)
    if p.get("driverId") is not None:
        s = s[s["driverId"] == p["driverId"]]
    s = s.merge(t["drivers"][["driverId", "name"]].rename(columns={"name": "driver"}), on="driverId")
    s = s.sort_values(["milliseconds", "lap", "driver"])
    regular = s[s["milliseconds"] <= REGULAR_STOP_MAX_MS]
    longer = len(s) - len(regular)
    if s.empty:
        return []
    if regular.empty:
        return [{"extreme": None, "driver": None, "constructor": None, "lap": None, "milliseconds": None, "stops_over_limit": longer}]
    picks = [("fastest", regular.head(1)), ("slowest", regular[regular["milliseconds"] == regular["milliseconds"].max()].head(1))]
    return [{"extreme": k, "driver": x.driver, "constructor": x.constructor, "lap": int(x.lap), "milliseconds": int(x.milliseconds),
             "stops_over_limit": longer} for k, df in picks for x in df.itertuples()]


def race_stop_counts(t, p):
    s = t["ps"][t["ps"]["raceId"] == p["raceId"]]
    if s.empty:
        return []
    c = s.groupby("driverId").size()
    mean = round(c.mean(), 2)                                  # the race average always covers every driver
    if p.get("driverId") is not None:
        c = c[c.index == p["driverId"]]
    if p.get("constructorId") is not None:
        keep = set(_team_pit(t, s, p)["driverId"])
        c = c[c.index.isin(keep)]
    if c.empty:
        return []
    who = s.drop_duplicates("driverId").set_index("driverId").join(t["drivers"].set_index("driverId")["name"].rename("driver"))
    per_driver = {(who.at[d, "driver"], who.at[d, "constructor"], int(n)) for d, n in c.items()}
    return [{"drivers": len(c), "max_stops": int(c.max()), "race_avg_stops": mean, "per_driver": per_driver}]


def driver_pit_summary(t, p):
    s = _team_pit(t, _circ(t, _yr(t["ps"][t["ps"]["driverId"] == p["driverId"]], p), p), p)
    if s.empty:
        return []
    return [{"races_with_stops": s["raceId"].nunique(), "stops": len(s), "fastest_stop_ms": int(s["milliseconds"].min()),
             "avg_stop_ms_under_60s": float(round(s.loc[s["milliseconds"] <= REGULAR_STOP_MAX_MS, "milliseconds"].mean()))}]


def season_points_table(t, p):
    r = _team(t["res"][t["res"]["year"] == p["yearFrom"]], p).merge(t["drivers"][["driverId", "name"]], on="driverId")
    g = r.groupby("name_y").agg(points=("points", "sum"), wins=("position", lambda s: int((s == 1).sum()))).reset_index()
    g = g.sort_values(["points", "wins", "name_y"], ascending=[False, False, True]).head(5)
    return [{"driver": x.name_y, "points": x.points, "wins": x.wins} for x in g.itertuples()]


def season_constructor_table(t, p):
    r = t["res"][t["res"]["year"] == p["yearFrom"]].merge(t["constructors"][["constructorId", "name"]], on="constructorId")
    g = r.groupby("name_y").agg(points=("points", "sum"), wins=("position", lambda s: int((s == 1).sum()))).reset_index()
    g = g.sort_values(["points", "wins", "name_y"], ascending=[False, False, True]).head(5)
    return [{"constructor": x.name_y, "points": x.points, "wins": x.wins} for x in g.itertuples()]


def season_overview(t, p):
    r = t["res"][t["res"]["year"] == p["yearFrom"]]
    return [{"races": r["raceId"].nunique(), "drivers": r["driverId"].nunique(), "constructors": r["constructorId"].nunique()}]


def team_changes(t, p):
    r = t["res"][t["res"]["year"].isin([p["yearFrom"], p["yearTo"]])]
    if set(r["year"]) != {p["yearFrom"], p["yearTo"]}:              # a season without results: no data
        return []
    e = r.groupby(["driverId", "year", "constructorId"]).size().reset_index(name="n")
    e = e.sort_values(["n", "constructorId"], ascending=[False, True]).drop_duplicates(["driverId", "year"])
    w = e.pivot(index="driverId", columns="year", values="constructorId").dropna()
    return [{"drivers_changed": int((w[p["yearFrom"]] != w[p["yearTo"]]).sum())}]


def driver_profile(t, p):
    d = t["drivers"][t["drivers"]["driverId"] == p["driverId"]].iloc[0]
    r = t["res"][t["res"]["driverId"] == p["driverId"]]
    starts = r[~r["status"].isin(DNQ)].sort_values(["date", "raceId"])
    debut = {"first_race": None, "first_race_date": None, "age_at_debut": None}
    if not starts.empty:
        first, born = starts.iloc[0], pd.Timestamp(d["dob"])
        on = first["date"]
        debut = {"first_race": f"{first['year']} {first['name']}", "first_race_date": on.strftime("%Y-%m-%d"),
                 "age_at_debut": on.year - born.year - ((on.month, on.day) < (born.month, born.day))}   # whole years on that date
    return [{"nationality": d["nationality"], "date_of_birth": d["dob"], "first_season": int(r["year"].min()),
             "last_season": int(r["year"].max()), "n_teams": r["constructorId"].nunique(), **debut}]


def driver_retirements(t, p):
    r = _team(_circ(t, _yr(t["res"][t["res"]["driverId"] == p["driverId"]], p), p), p)
    o = np.where(r["classified"], "Classified finish", r["status"])
    c = pd.Series(o).value_counts().reset_index()
    c.columns = ["outcome", "entries"]
    c = c.sort_values(["entries", "outcome"], ascending=[False, True]).head(8)
    return c.to_dict("records")


def driver_race_result(t, p):
    r = t["res"][(t["res"]["driverId"] == p["driverId"]) & (t["res"]["raceId"] == p["raceId"])].sort_values("positionOrder").head(3)
    return [{"grid": int(x.grid), "classification_order": int(x.positionOrder), "points": float(x.points), "status": x.status}
            for x in r.itertuples()]


def constructor_at_circuit(t, p):
    r = _yr(t["res"][(t["res"]["constructorId"] == p["constructorId"]) & (t["res"]["circuitId"] == p["circuitId"])], p)
    if r.empty:
        return []
    return [{"races": r["raceId"].nunique(), "car_entries": len(r), "points": r["points"].sum(),
             "wins": int((r["position"] == 1).sum()), "podiums": int((r["position"] <= 3).sum()),
             "first_year": int(r["year"].min()), "last_year": int(r["year"].max())}]


def race_qualifying(t, p):
    q = _team(t["q"][t["q"]["raceId"] == p["raceId"]], p)
    if p.get("driverId") is not None:
        q = q[q["driverId"] == p["driverId"]]
    return [{"qualifying_position": int(x)} for x in q.sort_values("position")["position"].head(10)]


def circuit_poles(t, p):
    q = t["q"].merge(t["races"][["raceId", "circuitId"]], on="raceId")
    q = _team(_yr(q[(q["circuitId"] == p["circuitId"]) & (q["position"] == 1)], p), p)
    if p.get("driverId") is not None:
        q = q[q["driverId"] == p["driverId"]]
    q = q.merge(t["drivers"][["driverId", "name"]], on="driverId")
    c = q.groupby("name").size().reset_index(name="poles").sort_values(["poles", "name"], ascending=[False, True])
    return [{"driver": x.name, "poles": int(x.poles)} for x in c.head(5).itertuples()]


def season_race_winners(t, p):
    r = t["res"][(t["res"]["year"] == p["yearFrom"]) & (t["res"]["positionOrder"] == 1)]
    if p.get("driverId") is not None:
        r = r[r["driverId"] == p["driverId"]]
    if p.get("constructorId") is not None:
        r = r[r["constructorId"] == p["constructorId"]]
    r = r.merge(t["races"][["raceId", "round"]], on="raceId").merge(t["drivers"][["driverId", "name"]], on="driverId")
    r = r.sort_values("round")
    n, k = len(r), r["driverId"].nunique()
    return [{"round": int(x.round), "winner": x.name_y, "races_listed": n, "different_winners": k} for x in r.head(25).itertuples()]


def ctx_driver_at_circuit_before(t, p):
    r = t["res"][(t["res"]["driverId"] == p["driverId"]) & (t["res"]["circuitId"] == p["circuitId"]) &
                 (t["res"]["date"] < pd.Timestamp(p["beforeDate"])) & ~t["res"]["status"].isin(DNQ)]
    if r.empty:
        return []
    return [{"starts_before": r["raceId"].nunique(), "wins_before": int((r["position"] == 1).sum()),
             "podiums_before": int((r["position"] <= 3).sum())}]


def ctx_constructor_reliability_before(t, p):
    r = t["res"][(t["res"]["constructorId"] == p["constructorId"]) & (t["res"]["date"] < pd.Timestamp(p["beforeDate"])) &
                 (t["res"]["year"] >= p["yearFrom"])]
    if r.empty:
        return []
    return [{"entries_before": len(r), "classified_before": int(r["classified"].sum())}]


def ctx_driver_season_before(t, p):
    r = t["res"][(t["res"]["driverId"] == p["driverId"]) & (t["res"]["year"] == p["yearFrom"]) &
                 (t["res"]["date"] < pd.Timestamp(p["beforeDate"]))]
    if r.empty:
        return []
    return [{"races_before": len(r), "points_before": r["points"].sum(), "wins_before": int((r["position"] == 1).sum())}]
