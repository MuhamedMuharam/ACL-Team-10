"""The grounded-answer prompt shows the model only the columns that hold a value: an empty column next to a full one
(team: null beside constructor: Red Bull) reads as "the team is not in the data"."""
from llm.prompts import build_answer_prompt

PIT_ROWS = [{"race": "2022 Monaco Grand Prix", "team": None, "driver": "Sergio Pérez", "constructor": "Red Bull",
             "duration_s": "24.409"},
            {"race": "2022 Monaco Grand Prix", "team": None, "driver": "Lewis Hamilton", "constructor": "Mercedes",
             "duration_s": "24.664"}]


def context(rows):
    return build_answer_prompt("Which team made the fastest pit stop at the 2022 Monaco Grand Prix?", "pit_stops",
                               {"race": "2022 Monaco Grand Prix"}, rows, "Pit-lane time as recorded.")[1]["content"]


def test_empty_columns_are_left_out_of_the_prompt():
    text = context(PIT_ROWS)
    assert '"team"' not in text and '"constructor": "Red Bull"' in text


def test_the_rows_themselves_are_not_changed():
    rows = [dict(r) for r in PIT_ROWS]
    context(rows)
    assert rows == PIT_ROWS                                     # the trace and the log keep the full rows


def test_row_count_and_values_stay():
    text = context(PIT_ROWS)
    assert "Retrieved rows (2):" in text and '"duration_s": "24.664"' in text
