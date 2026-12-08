"""Leakage and correctness tests for prediction/prerace_features.py.

Run:  .venv/bin/python -m pytest tests/test_prerace_features.py -q
"""
import numpy as np
import pandas as pd
import pytest

from prediction.m1_features import FEATURES, build_model_table, load_tables
from prediction.prerace_features import PreRaceFeatureBuilder

SPA23, VER = 1110, 830


@pytest.fixture(scope="module")
def df():
    return load_tables()


@pytest.fixture(scope="module")
def builder(df):
    return PreRaceFeatureBuilder(df)


@pytest.fixture(scope="module")
def table(df):
    return build_model_table(df)


def _same(a, b):
    return (a is None and pd.isna(b)) or (a is not None and pd.notna(b) and abs(a - b) < 1e-6)


def test_matches_m1_model_table(builder, table):
    """Per-row features equal the M1 notebook's vectorised features (sample over every era, incl. openers)."""
    sample = pd.concat([table.sample(150, random_state=1),
                        table[table["year"] >= 2022].sample(100, random_state=2),
                        table[table["round"] == 1].sample(30, random_state=3),
                        table[table["experience"] == 0].sample(20, random_state=4)])
    bad = []
    for r in sample.itertuples():
        f = builder.build(r.driverId, r.raceId)["features"]
        for c in FEATURES:
            if not _same(f[c], getattr(r, c)):
                bad.append((r.raceId, r.driverId, c, f[c], getattr(r, c)))
    assert not bad, bad[:10]


def test_verstappen_spa_2023_values(builder):
    f = builder.build(VER, SPA23)["features"]
    assert f["grid_pos"] == 6 and f["quali_position"] == 1 and f["grid_penalty"] == 5
    assert f["experience"] == 174 and f["drv_win_share_before"] == pytest.approx(0.818182)


def test_standings_come_from_previous_race(builder, df):
    out = builder.build(VER, SPA23)
    races = df["races"]
    prev = out["provenance"]["standings_from_raceId"]
    r = races.set_index("raceId")
    assert r.loc[prev, "year"] == 2023 and r.loc[prev, "round"] == 11          # Hungary, the race before Spa
    st = df["driver_standings"]
    pts_prev = st[(st["raceId"] == prev) & (st["driverId"] == VER)]["points"].iloc[0]
    leader_prev = st[st["raceId"] == prev]["points"].max()
    assert out["features"]["drv_pts_share_before"] == pytest.approx(pts_prev / leader_prev)
    pts_after = st[(st["raceId"] == SPA23) & (st["driverId"] == VER)]["points"].iloc[0]
    assert pts_after != pts_prev                                                 # the leaky post-race value differs


def test_season_opener_uses_previous_season_final_table(builder, df):
    races = df["races"]
    bahrain24 = races[(races["year"] == 2024) & (races["round"] == 1)]["raceId"].iloc[0]
    out = builder.build(VER, bahrain24)
    prev = out["provenance"]["standings_from_raceId"]
    last23 = races[races["year"] == 2023].sort_values("round")["raceId"].iloc[-1]
    assert prev == last23


def test_rolling_windows_are_shifted(builder):
    """Form = the 5 races BEFORE the scored race; the scored race itself is never in the window."""
    out = builder.build(VER, SPA23)
    used = out["provenance"]["driver_races_used"]
    assert SPA23 not in used and len(used) == 5
    c = builder.clean
    hand = c[(c["driverId"] == VER) & c["raceId"].isin(used)]["podium"].mean()
    assert out["features"]["drv_podium_rate_last5"] == pytest.approx(hand)
    seq = builder.races.loc[SPA23, "race_seq"]
    assert all(builder.races.loc[r, "race_seq"] < seq for r in used + out["provenance"]["constructor_races_used_last5"])


def test_no_leakage_when_outcome_and_future_are_removed(df, builder):
    """Destroy the scored race's outcome and every later race: the features must not change."""
    before = builder.build(VER, SPA23)["features"]
    date = df["races"].set_index("raceId").loc[SPA23, "date"]
    later = set(df["races"].loc[df["races"]["date"] > date, "raceId"])
    cut = {t: d.copy() for t, d in df.items()}
    for t in ["results", "qualifying", "sprint_results"]:
        cut[t] = cut[t][~cut[t]["raceId"].isin(later)]
    for t in ["driver_standings", "constructor_standings"]:                     # standings published after the race
        cut[t] = cut[t][~cut[t]["raceId"].isin(later | {SPA23})]
    res = cut["results"]
    m = res["raceId"] == SPA23
    res.loc[m, "positionOrder"] = res.loc[m, "positionOrder"].sample(frac=1, random_state=0).to_numpy()  # scramble the result
    res.loc[m, ["points", "position", "milliseconds"]] = np.nan
    after = PreRaceFeatureBuilder(cut).build(VER, SPA23)["features"]
    assert before == after


def test_changing_scored_race_podium_does_not_change_features(df):
    cut = {t: d.copy() for t, d in df.items()}
    res = cut["results"]
    m = (res["raceId"] == SPA23) & (res["driverId"] == VER)
    a = PreRaceFeatureBuilder(df).build(VER, SPA23)["features"]
    res.loc[m, "positionOrder"] = 20
    b = PreRaceFeatureBuilder(cut).build(VER, SPA23)["features"]
    assert a == b


def test_every_driver_on_the_grid_list_can_be_built():
    b = PreRaceFeatureBuilder()
    r = b.df["races"]
    san_marino_2002 = int(r[(r["year"] == 2002) & (r["name"] == "San Marino Grand Prix")]["raceId"].iloc[0])
    d = b.df["drivers"]
    yoong = int(d[d["surname"] == "Yoong"]["driverId"].iloc[0])            # failed to qualify (D6)
    ids = b.grid_drivers(san_marino_2002)
    assert yoong not in ids and len(ids) > 15
    for i in ids:
        b.build(i, san_marino_2002)


def test_sprint_weekend_finish_is_reported_only_where_the_sprint_set_the_grid():
    b = PreRaceFeatureBuilder()
    assert b.build(830, 1061)["sprint"] == {"position": 1}                 # 2021 British GP, Verstappen won the sprint
    assert b.build(830, 1110)["sprint"] is None                            # 2023 Belgian GP: the sprint did not set the grid
