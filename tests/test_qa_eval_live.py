"""QA evaluation scoring on the live graph (no LLM): a prediction item passes only with the right driver, race, clues and
computed inputs, or with the expected question when something is missing."""
import pytest

from app.pipeline import Assistant
from eval.qa_eval import pipeline_pass, stage_of


@pytest.fixture(scope="module")
def kg():
    from retrieval.kg import KG
    k = KG()
    try:
        k.run("RETURN 1", {})
    except Exception:
        pytest.skip("Neo4j is not running")
    return k


@pytest.fixture(scope="module")
def a(kg):
    return Assistant(kg, mode="rules", log_path=None)


def item(q, gold):
    return {"id": "t", "type": "prediction", "turns": [q], "gold": gold}


NORRIS = "Would Norris get a podium at the 2024 Dutch Grand Prix from P1?"
BEARMAN = "Can Bearman get a podium at the 2024 Saudi Arabian Grand Prix?"


@pytest.mark.parametrize("q, gold, ok", [
    (NORRIS, {"driverId": 846, "raceId": 1135, "given": {"grid_pos": 1}}, True),
    (NORRIS, {"driverId": 846, "raceId": 1135, "given": {"grid_pos": 2}}, False),          # wrong clue
    (NORRIS, {"driverId": 846, "raceId": 1135, "given": {}}, False),                       # a clue the gold does not expect
    (NORRIS, {"driverId": 1, "raceId": 1135, "given": {"grid_pos": 1}}, False),            # wrong driver
    (NORRIS, {"driverId": 846, "raceId": 1134, "given": {"grid_pos": 1}}, False),          # wrong race
    (BEARMAN, {"driverId": 860, "raceId": 1122, "given": {}, "inputs": {"experience": 0}}, True),
    (BEARMAN, {"driverId": 860, "raceId": 1122, "given": {}, "inputs": {"experience": 3}}, False),
    ("Will Lewis Hamilton get a podium?", {"missing": "Which race?"}, True),
    ("Will Lewis Hamilton get a podium?", {"missing": "Which driver"}, False),
    (BEARMAN, {"missing": "Which race?"}, False),                                          # answered, did not ask
    ("Who won the 2019 German Grand Prix?", {"driverId": 1, "raceId": 1020, "given": {}}, False),  # not a prediction
])
def test_prediction_items_pass_only_with_the_right_driver_race_clues_and_inputs_or_question(a, kg, q, gold, ok):
    rec = pipeline_pass(a, [item(q, gold)], kg)[0]
    assert rec["route_ok"] is ok, rec.get("prediction_request")
    assert (stage_of(rec) is None) is ok


def test_a_question_routed_elsewhere_is_an_intent_error(a, kg):
    rec = pipeline_pass(a, [item("Who won the 2019 German Grand Prix?", {"driverId": 1, "raceId": 1020, "given": {}})], kg)[0]
    assert stage_of(rec) == "intent"


def test_the_record_keeps_the_gold_and_its_rows(a, kg):
    it = {"id": "t", "type": "standard", "turns": ["Who won the 2019 German Grand Prix?"],
          "gold": {"template": "race_podium", "params": {"raceId": 1020}, "fields": ["driver"], "rows": 1}}
    rec = pipeline_pass(a, [it], kg)[0]
    assert rec["gold"] == it["gold"]
    assert rec["gold_rows"][0]["driver"] == "Max Verstappen"
    assert "llm_question" in rec
