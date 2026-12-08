"""Pre-race features for ONE driver at ONE race, computed from the Milestone 1 CSVs.

The 18 features follow the Milestone 1 definitions (see prediction/m1_features.py and milestone1/DECISIONS.md), but here
they are built for a single (driver, race) and every historical value is read only from races that took
place strictly BEFORE the scored race:

  grid        grid_pos, grid_pct       the scored race's starting grid (D7 re-ranking, pit lane = last slot)
  qualifying  quali_position, quali_gap_pct, grid_penalty
                                       the scored race's qualifying session (and, 2021-22, the sprint that set the grid)
  standings   drv_/con_ pts_share, rank, win_share  -> the standings table published after the PREVIOUS race
                                       (the previous season's final table for a season opener, D13)
  form        last-5 podium rate / average finish, last-10 mechanical-failure rate
                                       -> the driver's / team's previous races only (the M1 shift(1), D14)
  context     driver_age (on race day), experience (number of earlier races on the grid)

From the scored race itself the features are: the grid slot, the qualifying row, the sprint result (2021-22)
and the constructor entry. Its finishing order, points and the standings published after it are never read;
tests/test_prerace_features.py checks this.
Known limitation (Milestone 1 D6/D7): the cleaning that decides who was on the grid also looks at the scored
race's laps, positionText and status, because the CSVs have no pre-race entry list. For a car with raw grid 0
this changes its computed starting slot (report section 6.2).

Usage:
    b = PreRaceFeatureBuilder()
    out = b.build(driver_id=830, race_id=1110)       # Verstappen, 2023 Belgian GP
    out["features"]   -> {feature: value or None}
    out["provenance"] -> where each block came from (previous race id, races used for form, ...)
"""
import numpy as np
import pandas as pd

from prediction.m1_features import (FEATURES, clean_results, load_tables, race_calendar,
                                    standings_before)

FORM_WINDOW, MECH_WINDOW = 5, 10


class PreRaceFeatureBuilder:
    def __init__(self, df=None):
        self.df = df if df is not None else load_tables()
        self.races = race_calendar(self.df).set_index("raceId")
        clean = clean_results(self.df)
        clean = clean.merge(self.races[["race_seq", "date"]], left_on="raceId", right_index=True, how="left")
        clean["finish_pct"] = (clean["finish_rank"] - 1) / (clean["field_size"] - 1)
        clean["mech_fail"] = (clean["category"] == "mechanical").astype(int)
        self.clean = clean
        self.drivers = self.df["drivers"].set_index("driverId")
        self.sprint_races = set(self.df["sprint_results"]["raceId"])
        self._st_cache = {}

    def _st(self, table, key, prefix, exclusions):
        k = (table, bool(exclusions))
        if k not in self._st_cache:
            self._st_cache[k] = standings_before(self.df, self.races.reset_index(), table, key, prefix, bool(exclusions))
        return self._st_cache[k]

    # ---------- scored race ----------
    def grid_drivers(self, race_id):
        """The drivers build() can score: the cleaned grid (D6), in starting order."""
        rows = self.clean[self.clean["raceId"] == race_id]
        return [int(d) for d in rows.sort_values(["grid_clean", "driverId"])["driverId"]]

    def _sprint(self, driver_id, race_id, year):
        """None unless a sprint set this race's grid (2021-22, D15); then {"position": sprint finish or None}."""
        if race_id not in self.sprint_races or not 2021 <= year <= 2022:
            return None
        sp = self.df["sprint_results"]
        s = sp[(sp["raceId"] == race_id) & (sp["driverId"] == driver_id)]["positionOrder"]
        return {"position": int(s.iloc[0]) if len(s) else None}

    def _grid_entry(self, driver_id, race_id):
        rows = self.clean[self.clean["raceId"] == race_id]
        me = rows[rows["driverId"] == driver_id]
        if me.empty:
            return None, int(len(rows)) or None
        r = me.iloc[0]
        return {"grid_pos": int(r["grid_clean"]), "field_size": int(r["field_size"]), "pit_lane_start": int(r["pit_lane_start"]),
                "constructorId": int(r["constructorId"])}, int(r["field_size"])

    def _qualifying(self, driver_id, race_id, grid_pos, year):
        q = self.df["qualifying"][self.df["qualifying"]["raceId"] == race_id][["driverId", "position", "q1_sec"]]
        out = {"quali_position": None, "quali_gap_pct": None, "grid_penalty": None}
        mine = q[q["driverId"] == driver_id]
        if mine.empty:
            return out
        best = q["q1_sec"].min()
        gap = (mine["q1_sec"].iloc[0] / best - 1) * 100 if pd.notna(mine["q1_sec"].iloc[0]) else np.nan
        out["quali_position"] = float(mine["position"].iloc[0])
        out["quali_gap_pct"] = None if pd.isna(gap) or gap > 20 else float(gap)
        reference = out["quali_position"]
        sprint = self._sprint(driver_id, race_id, year)
        if sprint is not None:                                             # D15: the sprint set the grid
            reference = sprint["position"]
        if grid_pos is not None and reference is not None:
            out["grid_penalty"] = float(grid_pos - reference)
        return out

    # ---------- strictly earlier races ----------
    def _standings(self, key, entity_id, race_id, prefix):
        race = self.races.loc[race_id]
        prev = race["prev_raceId"]
        out = {f"{prefix}_pts_share_before": None, f"{prefix}_rank_before": None, f"{prefix}_win_share_before": None}
        if pd.isna(prev):
            return out, None
        prev = int(prev)
        assert self.races.loc[prev, "date"] < race["date"], "standings must come from an earlier race"
        table = "driver_standings" if prefix == "drv" else "constructor_standings"
        st = self._st(table, key, prefix, race["round"] == 1)
        st = st[st["prev_raceId"] == prev]
        if st.empty:                                                    # e.g. no constructor standings before 1958
            return out, prev
        mine = st[st[key] == entity_id]
        if mine.empty or pd.isna(mine[f"{prefix}_rank_before"].iloc[0]):
            # D13: no row (or excluded) -> 0 points, no wins, ranked after the last ranked entry of the final table
            final = self._st(table, key, prefix, True)
            worst = final[final["prev_raceId"] == prev][f"{prefix}_rank_before"].max()
            return {f"{prefix}_pts_share_before": 0.0, f"{prefix}_rank_before": float(worst + 1),
                    f"{prefix}_win_share_before": 0.0}, prev
        m = mine.iloc[0]
        return {c: float(m[c]) for c in out}, prev

    def _form(self, driver_id, constructor_id, seq):
        past = self.clean[self.clean["race_seq"] < seq]
        d = past[past["driverId"] == driver_id].sort_values("race_seq")
        last = d.tail(FORM_WINDOW)
        out = {"drv_podium_rate_last5": float(last["podium"].mean()) if len(last) else None,
               "drv_avg_finish_last5": float(last["finish_pct"].mean()) if len(last) else None,
               "experience": float(len(d))}
        c = (past[past["constructorId"] == constructor_id]
             .groupby(["raceId", "race_seq"], as_index=False)
             .agg(p=("podium", "mean"), f=("finish_pct", "mean"), m=("mech_fail", "mean")).sort_values("race_seq"))
        c5, c10 = c.tail(FORM_WINDOW), c.tail(MECH_WINDOW)
        out.update({"con_podium_rate_last5": float(c5["p"].mean()) if len(c5) else None,
                    "con_avg_finish_last5": float(c5["f"].mean()) if len(c5) else None,
                    "con_mech_rate_last10": float(c10["m"].mean()) if len(c10) else None})
        prov = {"driver_races_used": [int(x) for x in last["raceId"]],
                "constructor_races_used_last5": [int(x) for x in c5["raceId"]]}
        return out, prov

    def build(self, driver_id, race_id, constructor_id=None):
        """Features for driver_id at race_id. If the driver has no grid entry in that race, the grid/qualifying
        features are None and constructor_id must be given (the user then fills the grid in the prediction view)."""
        if race_id not in self.races.index:
            raise ValueError(f"unknown raceId {race_id}")
        race = self.races.loc[race_id]
        entry, field_size = self._grid_entry(driver_id, race_id)
        if entry is not None:
            constructor_id = entry["constructorId"]
        elif constructor_id is None:
            raise ValueError("driver is not on the grid of that race; pass constructor_id")
        grid_pos = entry["grid_pos"] if entry else None
        feats = {"grid_pos": grid_pos,
                 "grid_pct": (grid_pos - 1) / (field_size - 1) if entry else None}
        feats.update(self._qualifying(driver_id, race_id, grid_pos, int(race["year"])))
        drv, prev = self._standings("driverId", driver_id, race_id, "drv")
        con, _ = self._standings("constructorId", constructor_id, race_id, "con")
        feats.update(drv); feats.update(con)
        form, form_prov = self._form(driver_id, constructor_id, race["race_seq"])
        feats.update(form)
        dob = self.drivers.loc[driver_id, "dob"]
        feats["driver_age"] = float((race["date"] - dob).days / 365.25) if pd.notna(dob) else None
        feats = {f: (None if feats[f] is None or (isinstance(feats[f], float) and np.isnan(feats[f])) else round(float(feats[f]), 6))
                 for f in FEATURES}
        return {"driverId": int(driver_id), "raceId": int(race_id), "constructorId": int(constructor_id),
                "race_date": str(race["date"].date()), "field_size": field_size, "on_grid": entry is not None,
                "pit_lane_start": entry["pit_lane_start"] if entry else 0, "features": feats,
                "sprint": self._sprint(driver_id, race_id, int(race["year"])),
                "provenance": {"standings_from_raceId": prev,
                               "standings_from_date": str(self.races.loc[prev, "date"].date()) if prev else None,
                               **form_prov}}

    def actual_finish(self, driver_id, race_id):
        """Post-race outcome, for display AFTER predicting (never used as a feature)."""
        r = self.clean[(self.clean["raceId"] == race_id) & (self.clean["driverId"] == driver_id)]
        if r.empty:
            return None
        r = r.iloc[0]
        return {"finish_position": int(r["positionOrder"]), "podium": bool(r["podium"]), "status": r["status"]}
