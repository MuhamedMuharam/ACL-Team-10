"""The prediction form: values edited in the form keep grid slot, qualifying position and grid change consistent."""
import os

import pytest
from streamlit.testing.v1 import AppTest

from prediction.explainer import PredictionService

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app", "streamlit_app.py")


def predict_after_editing(monkeypatch, race_id, driver_id, edits, given=None):
    """Open the prediction view, type `edits` into the form, press Predict; return the values sent to the model."""
    sent = {}

    def run(self, info, values, unknown=(), models=(), with_lime=False, call_llm=True):
        sent.update(values)
        return {"kind": "refuse", "errors": ["stub"]}

    monkeypatch.setattr(PredictionService, "run", run)
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["view"] = "Prediction"
    at.session_state["pred_req"] = {"raceId": race_id, "driverId": driver_id, "given": given or {}}
    at.run()
    for f, v in edits.items():
        next(n for n in at.number_input if n.key == f"{f}_{driver_id}_{race_id}_False").set_value(v)
    next(b for b in at.button if b.label == "Predict").click().run()
    assert not at.exception
    return {k: sent[k] for k in ("grid_pos", "quali_position", "grid_penalty")}


@pytest.mark.parametrize("race_id, edits, given, expected", [
    # 2021 British GP (sprint set the grid; Verstappen won the sprint)
    (1061, {"grid_pos": 2}, None, {"grid_pos": 2, "quali_position": 2, "grid_penalty": 1}),
    # 2023 Belgian GP (qualified 1st, started 6th)
    (1110, {"grid_pos": 10}, None, {"grid_pos": 10, "quali_position": 1, "grid_penalty": 9}),
    (1110, {"grid_penalty": 2}, None, {"grid_pos": 3, "quali_position": 1, "grid_penalty": 2}),
    # a value from the chat, then another one edited in the form
    (1110, {"quali_position": 3}, {"grid_pos": 8}, {"grid_pos": 8, "quali_position": 3, "grid_penalty": 5}),
    # nothing typed: the values from the data
    (1110, {}, None, {"grid_pos": 6, "quali_position": 1, "grid_penalty": 5}),
])
def test_edited_grid_values_stay_consistent(monkeypatch, race_id, edits, given, expected):
    assert predict_after_editing(monkeypatch, race_id, 830, edits, given) == expected
