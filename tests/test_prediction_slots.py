import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from app.prediction_slots import extract_given, reconcile_grid


CASES = [
    ("grid slot 3, cars on the grid 20, qualifying position 2",
     {"grid_pos": 3, "field_size": 20, "quali_position": 2}),
    ("gap to fastest q1 lap 0.4%", {"quali_gap_pct": 0.4}),
    ("grid change vs. qualifying 2 places", {"grid_penalty": 2}),
    ("grid change 2", {"grid_penalty": 2}),
    ("a 3-place grid penalty", {"grid_penalty": 3}),
    ("Driver points share 0.8, Team points share 0.9",
     {"drv_pts_share_before": 0.8, "con_pts_share_before": 0.9}),
    ("Driver championship rank 2, Team championship rank 1",
     {"drv_rank_before": 2, "con_rank_before": 1}),
    ("driver win share 0.3 and team win share 0.4",
     {"drv_win_share_before": 0.3, "con_win_share_before": 0.4}),
    ("Driver podium rate, last 5: 0.6; Team podium rate, last 5: 0.5",
     {"drv_podium_rate_last5": 0.6, "con_podium_rate_last5": 0.5}),
    ("Driver average finish, last 5 0.2, Team average finish, last 5 0.25",
     {"drv_avg_finish_last5": 0.2, "con_avg_finish_last5": 0.25}),
    ("Team mechanical failure rate, last 10 0.05", {"con_mech_rate_last10": 0.05}),
    ("Driver age 27 and previous starts 80", {"driver_age": 27.0, "experience": 80}),
    ("he is 27 years old with 80 previous starts", {"driver_age": 27.0, "experience": 80}),
    ("leading the championship", {"drv_rank_before": 1}),
    ("2nd in the constructors' championship", {"con_rank_before": 2}),
    ("P2 in the championship", {"drv_rank_before": 2}),
    ("on his debut", {"experience": 0}),
    ("podium rate 60%", {"drv_podium_rate_last5": 0.6}),
    ("constructor reliability, last 10 0.95", {"con_mech_rate_last10": 0.05}),   # reliability = 1 - failure rate
    ("cars on the grid 20", {"field_size": 20}),
    ("grid slot 3.5", {}),
    ("grid slot 99", {"grid_pos": 99}),
    ("predict norris at the 2024 miami grand prix", {}),
    # reliability is the opposite of the failure rate
    ("team reliability 0.95", {"con_mech_rate_last10": 0.05}),
    ("constructor reliability 90%", {"con_mech_rate_last10": 0.1}),
    ("reliability, last 10: 95", {"con_mech_rate_last10": 0.05}),
    # only the driver's own debut means 0 previous starts
    ("predict hamilton at the first race of 2024", {}),
    ("predict piastri at the 2023 bahrain gp, his first race", {"experience": 0}),
    ("a debutant", {"experience": 0}),
    # championship ranks: driver or team, from the words around them
    ("he is 2nd in the championship", {"drv_rank_before": 2}),
    ("3rd in the drivers' standings", {"drv_rank_before": 3}),
    ("team leading the championship", {"con_rank_before": 1}),
    ("ferrari leading the championship", {"con_rank_before": 1}),
    ("mercedes are 2nd in the standings and he is 5th in the championship",
     {"con_rank_before": 2, "drv_rank_before": 5}),
    ("leads the constructors' championship", {"con_rank_before": 1}),
    ("3 in the championship", {}),
    # "Grid: 2", "Qualifying: 4"
    ("grid: 2, qualifying: 4", {"grid_pos": 2, "quali_position": 4}),
    ("", {}),
    ("Predict Max Verstappen at the 2023 Bahrain Grand Prix. Grid slot 3, Cars on the grid 20, "
     "Qualifying position 3, Gap to fastest Q1 lap 0.4, Grid change vs. qualifying 0, "
     "Driver points share 0.8, Driver championship rank 2, Driver win share 0.3, "
     "Team points share 0.9, Team championship rank 1, Team win share 0.4, "
     "Driver podium rate, last 5 0.6, Driver average finish, last 5 0.2, "
     "Team podium rate, last 5 0.5, Team average finish, last 5 0.2, "
     "Team mechanical failure rate, last 10 0.05, Driver age 27, Previous starts 80",
     {"grid_pos": 3, "field_size": 20, "quali_position": 3, "quali_gap_pct": 0.4,
      "grid_penalty": 0, "drv_pts_share_before": 0.8, "drv_rank_before": 2,
      "drv_win_share_before": 0.3, "con_pts_share_before": 0.9, "con_rank_before": 1,
      "con_win_share_before": 0.4, "drv_podium_rate_last5": 0.6, "drv_avg_finish_last5": 0.2,
      "con_podium_rate_last5": 0.5, "con_avg_finish_last5": 0.2, "con_mech_rate_last10": 0.05,
      "driver_age": 27.0, "experience": 80}),
]


TEAMS = ("ferrari", "mercedes", "red bull", "mclaren")


@pytest.mark.parametrize("text,expected", CASES)
def test_extract_given(text, expected):
    assert extract_given(text, teams=TEAMS)[0] == expected


DATA = {"grid_pos": 2, "quali_position": 2, "grid_penalty": 0.0}     # what the race data says


@pytest.mark.parametrize("typed,expected", [
    ({"quali_position": 3, "grid_penalty": 5}, {"grid_pos": 8, "quali_position": 3, "grid_penalty": 5}),
    ({"grid_pos": 10, "grid_penalty": 3}, {"grid_pos": 10, "quali_position": 7, "grid_penalty": 3}),
    ({"grid_penalty": 5}, {"grid_pos": 7, "quali_position": 2, "grid_penalty": 5}),
    ({"grid_pos": 7}, {"grid_pos": 7, "quali_position": 2, "grid_penalty": 5}),
    ({"quali_position": 1}, {"grid_pos": 2, "quali_position": 1, "grid_penalty": 1}),
    ({}, DATA),
])
def test_reconcile_grid_keeps_the_three_consistent(typed, expected):
    values = {**DATA, **typed}
    assert reconcile_grid(values, typed) is None
    assert values == expected


def test_reconcile_grid_rejects_three_values_that_do_not_add_up():
    typed = {"grid_pos": 7, "quali_position": 2, "grid_penalty": 4}
    assert "must equal" in reconcile_grid({**DATA, **typed}, typed)


def test_reconcile_grid_leaves_an_unknown_qualifying_position_alone():
    values = {"grid_pos": 7, "quali_position": None, "grid_penalty": None}
    assert reconcile_grid(values, {"grid_pos": 7}, unknown=["quali_position", "grid_penalty"]) is None
    assert values == {"grid_pos": 7, "quali_position": None, "grid_penalty": None}


# 2021 British GP, Verstappen: qualified 2nd, won the sprint, started 1st (the sprint set the grid)
SPRINT = {"grid_pos": 1, "quali_position": 2, "grid_penalty": 0}


@pytest.mark.parametrize("typed, expected", [
    ({"grid_pos": 2}, {"grid_pos": 2, "quali_position": 2, "grid_penalty": 1}),
    ({"grid_penalty": 3}, {"grid_pos": 4, "quali_position": 2, "grid_penalty": 3}),
    ({"grid_pos": 5, "grid_penalty": 4}, {"grid_pos": 5, "quali_position": 2, "grid_penalty": 4}),
    ({"quali_position": 6}, {"grid_pos": 1, "quali_position": 6, "grid_penalty": 0}),
])
def test_reconcile_grid_on_a_sprint_weekend_uses_the_sprint_finish(typed, expected):
    values = {**SPRINT, **typed}
    assert reconcile_grid(values, typed, sprint={"position": 1}) is None
    assert values == expected


def test_reconcile_grid_on_a_sprint_weekend_rejects_a_change_that_does_not_match_the_sprint():
    typed = {"grid_pos": 5, "grid_penalty": 1}
    assert "sprint finish" in reconcile_grid({**SPRINT, **typed}, typed, sprint={"position": 1})


def test_reconcile_grid_on_a_sprint_weekend_without_a_sprint_finish_changes_nothing():
    values = {**SPRINT, "grid_pos": 5}
    assert reconcile_grid(values, {"grid_pos": 5}, sprint={"position": None}) is None
    assert values == {**SPRINT, "grid_pos": 5}
