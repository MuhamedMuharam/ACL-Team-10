import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.prediction_slots import extract_given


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
    ("constructor reliability, last 10 0.05", {"con_mech_rate_last10": 0.05}),
    ("cars on the grid 20", {"field_size": 20}),
    ("grid slot 3.5", {}),
    ("grid slot 99", {"grid_pos": 99}),
    ("predict norris at the 2024 miami grand prix", {}),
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


for case_number, (text, expected) in enumerate(CASES, 1):
    actual = extract_given(text)[0]
    if actual != expected:
        print(f"Case {case_number} failed:\n  expected: {expected}\n  actual:   {actual}")
        raise AssertionError(f"prediction slot extraction failed for case {case_number}")

print("all tests passed")
