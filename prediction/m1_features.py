"""Milestone 1 cleaning and feature engineering, ported 1:1 from milestone1/F1_Podium_Prediction.ipynb.

Only the steps that the model table depends on are kept (cells 15, 17, 23, 25-35, 58-74 of the notebook);
plots and printed checks are left out. The decision numbers (D4, D7, D13, ...) refer to milestone1/DECISIONS.md.

build_model_table() returns the same table the notebook writes to milestone1/outputs/f1_modeling_table.csv, and
scripts/export_model.py checks that equality before it fits the model.
"""
import html
import os
import re

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO, "data")
SENT = r"\N"
TRAIN_START, TRAIN_END, VAL_END = 1950, 2019, 2021          # D17

FEATURE_GROUPS = {                                           # D16 minus the three no-signal candidates (D30)
    "grid": ["grid_pos", "grid_pct"],
    "qualifying": ["quali_position", "quali_gap_pct", "grid_penalty"],
    "standings": ["drv_pts_share_before", "drv_rank_before", "drv_win_share_before",
                  "con_pts_share_before", "con_rank_before", "con_win_share_before"],
    "form": ["drv_podium_rate_last5", "drv_avg_finish_last5",
             "con_podium_rate_last5", "con_avg_finish_last5", "con_mech_rate_last10"],
    "context": ["driver_age", "experience"],
}
FEATURES = [f for fs in FEATURE_GROUPS.values() for f in fs]
ID_COLS = ["raceId", "driverId", "constructorId", "year", "round", "date"]
TABLES = ["circuits", "constructors", "drivers", "driver_standings", "constructor_standings",
          "races", "results", "qualifying", "sprint_results", "status"]

# D3: status label -> category (only "mechanical" and the non-starter categories are used by the features)
FINISHED_RE = re.compile(r"^(Finished|Lapped|\+\d+ Laps?)$")
STATUS_GROUPS = {
    "finished": {"Not classified"},
    "did_not_qualify": {"Did not qualify", "Did not prequalify", "107% Rule"},
    "withdrawn": {"Withdrew", "Did not start"},
    "regulation": {"Disqualified", "Excluded", "Underweight"},
    "accident_driver": {"Accident", "Collision", "Spun off", "Collision damage", "Fatal accident", "Injury", "Injured",
                        "Eye injury", "Illness", "Driver unwell", "Physical"},
    "team_operational": {"Wheel nut", "Fuel rig", "Refuelling"},
    "ambiguous": {"Retired", "Puncture", "Tyre puncture", "Tyre", "Wheel", "Wheel rim", "Front wing", "Rear wing",
                  "Broken wing", "Undertray", "Damage", "Debris", "Out of fuel", "Stalled", "Handling",
                  "Not restarted", "Safety", "Safety concerns"},
    "mechanical": {"Engine", "Gearbox", "Transmission", "Clutch", "Hydraulics", "Electrical", "Radiator", "Suspension",
                   "Brakes", "Differential", "Overheating", "Mechanical", "Driver Seat", "Driveshaft", "Fuel pressure",
                   "Water pressure", "Throttle", "Steering", "Technical", "Electronics", "Heat shield fire", "Exhaust",
                   "Oil leak", "Water leak", "Fuel pump", "Track rod", "Oil pressure", "Engine fire", "Pneumatics",
                   "Fire", "Wheel bearing", "Fuel system", "Oil line", "Launch control", "Fuel", "Power loss",
                   "Vibrations", "Drivetrain", "Ignition", "Chassis", "Battery", "Halfshaft", "Crankshaft",
                   "Alternator", "Safety belt", "Oil pump", "Fuel leak", "Injection", "Distributor", "Turbo",
                   "CV joint", "Water pump", "Spark plugs", "Fuel pipe", "Oil pipe", "Axle", "Water pipe", "Magneto",
                   "Supercharger", "Engine misfire", "Power Unit", "ERS", "Brake duct", "Seat", "Cooling system"},
}
_LABEL_TO_CAT = {lab: cat for cat, labs in STATUS_GROUPS.items() for lab in labs}


def status_category(s):
    return "finished" if FINISHED_RE.match(s) else _LABEL_TO_CAT.get(s)


def to_seconds(s):
    """'1:27.452' -> 87.452, '27.452' -> 27.452, NaN -> NaN (notebook cell 17)."""
    if pd.isna(s):
        return np.nan
    parts = str(s).strip().split(":")
    try:
        if len(parts) == 1:
            return float(parts[0])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except ValueError:
        pass
    return np.nan


def load_tables(data_dir=DATA_DIR):
    """Clean working copies of the CSVs: '\\N' and '' become NaN, dates and times are typed (cells 15, 17)."""
    df = {t: pd.read_csv(f"{data_dir}/{t}.csv", na_values=[SENT, ""], keep_default_na=False) for t in TABLES}
    df["races"]["date"] = pd.to_datetime(df["races"]["date"], errors="coerce")
    df["drivers"]["dob"] = pd.to_datetime(df["drivers"]["dob"], errors="coerce")
    df["qualifying"]["q1_sec"] = df["qualifying"]["q1"].map(to_seconds)
    for t in ["results", "sprint_results"]:
        for c in ["number", "position", "fastestLap", "rank", "fastestLapSpeed", "milliseconds"]:
            if c in df[t]:
                df[t][c] = pd.to_numeric(df[t][c], errors="coerce")
    df["constructors"]["name"] = df["constructors"]["name"].map(html.unescape)
    df["status"]["category"] = df["status"]["status"].map(status_category)
    return df


def own_car_rule(t):
    """D4 rule C: keep the car only this driver is recorded in, else the lowest resultId (cell 27)."""
    number = t["number"].fillna(-t["resultId"])
    solo = t.groupby([t["raceId"], t["constructorId"], number])["driverId"].transform("nunique").eq(1)
    n_solo = solo.groupby([t["raceId"], t["driverId"]]).transform("sum")
    first = (solo & n_solo.eq(1)).map({True: 0, False: 1})
    return t.assign(_first=first).sort_values(["_first", "resultId"]).drop_duplicates(["raceId", "driverId"]).drop(columns="_first")


def clean_results(df):
    """Cells 25-35: one row per car on the grid, with grid_clean, field_size, finish_rank, category and podium."""
    res = df["results"].merge(df["races"][["raceId", "year", "round", "name"]], on="raceId", how="left")
    res = res.merge(df["status"][["statusId", "status", "category"]], on="statusId", how="left")
    res = res.merge(df["drivers"][["driverId", "surname"]], on="driverId", how="left")
    res_dedup = own_car_rule(res)                                                  # D4
    indy = res_dedup["name"].eq("Indianapolis 500")                                # D5
    q_keys = set(zip(df["qualifying"]["raceId"], df["qualifying"]["driverId"]))
    res_dedup["has_quali_row"] = [k in q_keys for k in zip(res_dedup["raceId"], res_dedup["driverId"])]
    failed_to_qualify = (res_dedup["category"].eq("did_not_qualify") | res_dedup["positionText"].eq("F")) & res_dedup["laps"].eq(0)
    never_on_grid = res_dedup["grid"].eq(0) & res_dedup["laps"].eq(0) & ~res_dedup["has_quali_row"]
    on_grid = res_dedup[~(indy | failed_to_qualify | never_on_grid)].copy()        # D6
    on_grid["started_race"] = on_grid["laps"].gt(0) | ~on_grid["positionText"].isin(["W", "F"])

    qpos = df["qualifying"].set_index(["raceId", "driverId"])["position"]
    on_grid["quali_pos_tmp"] = [qpos.get(k, np.nan) for k in zip(on_grid["raceId"], on_grid["driverId"])]
    on_grid["pit_lane_start"] = (on_grid["grid"].eq(0) & on_grid["started_race"]).astype(int)   # D7
    slot = on_grid["grid"].where(on_grid["grid"] > 0)
    slot = slot.fillna(on_grid["quali_pos_tmp"].where(~on_grid["started_race"]))
    slot = slot.fillna(1000)
    on_grid["grid_clean"] = slot.groupby(on_grid["raceId"]).rank(method="min").astype(int)
    on_grid["field_size"] = on_grid.groupby("raceId")["driverId"].transform("size")
    pit = on_grid["pit_lane_start"] == 1
    on_grid.loc[pit, "grid_clean"] = on_grid.loc[pit, "field_size"]
    on_grid["finish_rank"] = on_grid.groupby("raceId")["positionOrder"].rank(method="min").astype(int)
    on_grid["category"] = np.where(on_grid["category"].eq("withdrawn") & on_grid["started_race"], "ambiguous",
                                   np.where(~on_grid["started_race"], "did_not_start", on_grid["category"]))
    on_grid["podium"] = (on_grid["positionOrder"] <= 3).astype(int)                # D8
    return on_grid.drop(columns=["quali_pos_tmp"]).sort_values(["year", "round", "grid_clean"]).reset_index(drop=True)


def race_calendar(df):
    """Races in time order with race_seq, and prev_raceId = the race whose standings hold just before (cells 60, 66)."""
    races = df["races"][["raceId", "year", "round", "circuitId", "date", "name"]].sort_values(["date", "raceId"]).reset_index(drop=True)
    races["race_seq"] = np.arange(len(races))
    season_order = races.sort_values(["year", "round"]).copy()
    season_order["prev_raceId"] = season_order.groupby("year")["raceId"].shift(1)
    last_of_season = season_order.groupby("year")["raceId"].last()
    openers = season_order["prev_raceId"].isna()
    season_order.loc[openers, "prev_raceId"] = season_order.loc[openers, "year"].map(lambda y: last_of_season.get(y - 1, np.nan))
    races["prev_raceId"] = races["raceId"].map(season_order.set_index("raceId")["prev_raceId"])
    return races


def standings_before(df, races, table, key, prefix, apply_exclusions):
    """Standings after prev_raceId (cell 66)."""
    races_so_far = races.set_index("raceId")["round"]
    st = df[table][["raceId", key, "points", "position", "positionText", "wins"]].copy()
    if apply_exclusions:
        excluded = ~st["positionText"].astype(str).str.isdigit()
        st.loc[excluded, ["points", "wins"]] = 0
        st.loc[excluded, "position"] = np.nan
    st["leader_pts"] = st.groupby("raceId")["points"].transform("max")
    st[f"{prefix}_pts_share_before"] = np.where(st["leader_pts"] > 0, st["points"] / st["leader_pts"], 0.0)
    st[f"{prefix}_rank_before"] = st["position"]
    st[f"{prefix}_win_share_before"] = st["wins"] / st["raceId"].map(races_so_far)
    st = st.rename(columns={"raceId": "prev_raceId"})
    return st[["prev_raceId", key, f"{prefix}_pts_share_before", f"{prefix}_rank_before", f"{prefix}_win_share_before"]]


def build_model_table(df=None, results_clean=None):
    """The notebook's model_table (cells 60-74), with ID columns, the 18 features, field_size and podium."""
    df = df if df is not None else load_tables()
    results_clean = results_clean if results_clean is not None else clean_results(df)
    races = race_calendar(df)
    base = results_clean[["raceId", "driverId", "constructorId", "year", "grid_clean", "pit_lane_start", "started_race",
                          "field_size", "finish_rank", "category", "podium"]].copy()
    base = base.merge(races[["raceId", "round", "circuitId", "date", "race_seq", "prev_raceId"]], on="raceId", how="left",
                      validate="many_to_one")
    base = base.sort_values(["race_seq", "grid_clean"]).reset_index(drop=True)

    # grid (cell 62)
    base["grid_pos"] = base["grid_clean"]
    base["grid_pct"] = (base["grid_clean"] - 1) / (base["field_size"] - 1)

    # qualifying (cell 64, D15)
    q = df["qualifying"][["raceId", "driverId", "position", "q1_sec"]].copy()
    q["q1_best"] = q.groupby("raceId")["q1_sec"].transform("min")
    q["quali_gap_pct"] = (q["q1_sec"] / q["q1_best"] - 1) * 100
    q.loc[q["quali_gap_pct"] > 20, "quali_gap_pct"] = np.nan
    base = base.merge(q[["raceId", "driverId", "position", "quali_gap_pct"]].rename(columns={"position": "quali_position"}),
                      on=["raceId", "driverId"], how="left", validate="one_to_one")
    sprint_pos = df["sprint_results"].set_index(["raceId", "driverId"])["positionOrder"]
    sprint_set_grid = base["raceId"].isin(set(df["sprint_results"]["raceId"])) & base["year"].between(2021, 2022)
    reference = base["quali_position"].copy()
    reference[sprint_set_grid] = [sprint_pos.get(k, np.nan) for k in
                                  zip(base.loc[sprint_set_grid, "raceId"], base.loc[sprint_set_grid, "driverId"])]
    base["grid_penalty"] = base["grid_pos"] - reference

    # standings before the race (cell 66, D13)
    for table, key, prefix in [("driver_standings", "driverId", "drv"), ("constructor_standings", "constructorId", "con")]:
        st_in = standings_before(df, races, table, key, prefix, False)
        st_final = standings_before(df, races, table, key, prefix, True)
        cols = [c for c in st_in.columns if c.startswith(prefix)]
        m_in = base[["prev_raceId", key]].merge(st_in, on=["prev_raceId", key], how="left", validate="many_to_one")
        m_fin = base[["prev_raceId", key]].merge(st_final, on=["prev_raceId", key], how="left", validate="many_to_one")
        opener = (base["round"] == 1).to_numpy()
        for c in cols:
            base[c] = np.where(opener, m_fin[c].to_numpy(), m_in[c].to_numpy())
        has_table = base["prev_raceId"].isin(st_final["prev_raceId"])
        worst = st_final.groupby("prev_raceId")[f"{prefix}_rank_before"].max()
        missing = has_table & base[f"{prefix}_rank_before"].isna()
        base.loc[missing, [f"{prefix}_pts_share_before", f"{prefix}_win_share_before"]] = 0.0
        base.loc[missing, f"{prefix}_rank_before"] = base.loc[missing, "prev_raceId"].map(worst) + 1

    # past-only form (cell 71, D14)
    base["finish_pct"] = (base["finish_rank"] - 1) / (base["field_size"] - 1)
    base["mech_fail"] = (base["category"] == "mechanical").astype(int)
    base = base.sort_values(["race_seq", "grid_pos"]).reset_index(drop=True)
    g = base.groupby("driverId")
    base["drv_podium_rate_last5"] = g["podium"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    base["drv_avg_finish_last5"] = g["finish_pct"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    base["experience"] = g.cumcount()
    con_race = (base.groupby(["constructorId", "raceId", "race_seq"], as_index=False)
                .agg(con_podiums=("podium", "mean"), con_finish=("finish_pct", "mean"), con_mech=("mech_fail", "mean"))
                .sort_values("race_seq"))
    gc = con_race.groupby("constructorId")
    con_race["con_podium_rate_last5"] = gc["con_podiums"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    con_race["con_avg_finish_last5"] = gc["con_finish"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    con_race["con_mech_rate_last10"] = gc["con_mech"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    base = base.merge(con_race[["constructorId", "raceId", "con_podium_rate_last5", "con_avg_finish_last5", "con_mech_rate_last10"]],
                      on=["constructorId", "raceId"], how="left", validate="many_to_one")

    # context (cell 74)
    base = base.merge(df["drivers"][["driverId", "dob"]], on="driverId", how="left", validate="many_to_one")
    base["driver_age"] = (base["date"] - base["dob"]).dt.days / 365.25

    out = base[ID_COLS + FEATURES + ["field_size", "pit_lane_start", "podium", "finish_rank"]]
    out = out.sort_values(["date", "raceId", "grid_pos"]).reset_index(drop=True)
    out[FEATURES + ["field_size", "pit_lane_start"]] = out[FEATURES + ["field_size", "pit_lane_start"]].astype(float).round(6)
    return out


def split_of(year):
    """D18: season-based split."""
    return np.select([year < TRAIN_START, year <= TRAIN_END, year <= VAL_END], ["before window", "train", "validation"], "test")
