"""Conversation flows from the brief: follow-ups, entity cache, clarifications, refusals, empty results.
Needs the live Neo4j graph. LLM calls are switched off (models=None): these tests check the pipeline only."""
import pytest

from preprocessing.session import Session


@pytest.fixture(scope="module")
def assistant():
    from app.pipeline import Assistant
    from retrieval.kg import KG
    k = KG()
    try:
        k.driver.verify_connectivity()
    except Exception as e:                                   # pragma: no cover
        pytest.skip(f"Neo4j not reachable: {e}")
    return Assistant(k, log_path=None)


def run(a, msgs):
    s = Session()
    return [a.handle(s, m) for m in msgs], s


def test_followups_replace_only_the_named_slot(assistant):
    t, s = run(assistant, ["How many podiums did Leclerc get in 2022?", "And in 2020?", "What about Norris?", "2021?",
                           "How many points did he score in 2019?"])
    assert t[0]["rows"][0]["podiums"] == 11
    assert t[1]["cache"]["driver"] == "Charles Leclerc" and t[1]["cache"]["seasons"] == "2020"     # season replaced
    assert t[2]["cache"]["driver"] == "Lando Norris" and t[2]["cache"]["seasons"] == "2020"        # driver replaced
    assert t[3]["cache"]["driver"] == "Lando Norris" and t[3]["cache"]["seasons"] == "2021"
    assert t[4]["params"]["driverId"] == 846 and t[4]["params"]["yearFrom"] == 2019                # "he" = Norris
    assert all(x["intent"] == "driver_performance" for x in t)


def test_out_of_domain_question_keeps_the_cache(assistant):
    t, s = run(assistant, ["How many podiums did Leclerc get in 2022?", "What is the capital of France?", "And in 2021?"])
    assert t[1]["kind"] == "refuse" and "template" not in t[1]
    assert t[1]["cache"] == t[0]["cache"]
    assert t[2]["params"]["driverId"] == 844 and t[2]["params"]["yearFrom"] == 2021


def test_ambiguous_driver_asks_then_uses_the_answer(assistant):
    t, s = run(assistant, ["How many points did Schumacher score?", "Michael", "And in 2000?"])
    assert t[0]["kind"] == "clarify" and "Ralf" in t[0]["text"] and "Mick" in t[0]["text"]
    assert t[1]["kind"] == "answer" and t[1]["params"]["driverId"] == 30
    assert t[2]["params"]["driverId"] == 30 and t[2]["params"]["yearFrom"] == 2000


def test_missing_entity_asks(assistant):
    t, _ = run(assistant, ["How reliable was the team between 2014 and 2021?"])
    assert t[0]["kind"] == "clarify"


def test_race_followup_and_brief_examples(assistant):
    t, _ = run(assistant, ["Who won the 2019 German Grand Prix?", "And in 2018?"])
    assert t[0]["rows"][0]["driver"] == "Max Verstappen" and t[1]["rows"][0]["driver"] == "Lewis Hamilton"
    t, _ = run(assistant, ["Which driver gained the most places from the grid at Monza in 2021?"])
    assert t[0]["template"] == "race_grid_gains" and t[0]["rows"][0]["driver"] == "Valtteri Bottas"
    t, _ = run(assistant, ["What was the fastest pit stop at the 2023 Qatar Grand Prix?"])
    assert t[0]["template"] == "race_fastest_stops"
    t, _ = run(assistant, ["Who finished ahead more often, Norris or Ricciardo at McLaren?"])
    assert t[0]["rows"][0]["a_ahead"] == 32 and t[0]["rows"][0]["b_ahead"] == 12


def test_empty_result_says_no_data(assistant):
    t, _ = run(assistant, ["What was the fastest pit stop at the 2005 Monaco Grand Prix?"])
    assert t[0]["kind"] == "no_data" and "no data" in t[0]["text"]
    t, _ = run(assistant, ["Who won the 2019 Martian Grand Prix?"])
    assert t[0]["kind"] == "no_data"


def test_season_after_2024_is_refused_not_answered_as_zero(assistant):
    t, _ = run(assistant, ["Which drivers changed teams between 2024 and 2025?"])
    assert t[0]["kind"] == "refuse" and "no data for 2025" in t[0]["text"]
    assert "template" not in t[0] and "prompt" not in t[0]          # no query ran and no prompt was built


def test_prediction_after_2024_or_about_weather_is_refused(assistant):
    t, _ = run(assistant, ["What are the odds Leclerc gets a podium at the 2026 Monaco GP?"])
    assert t[0]["kind"] == "refuse" and "no data for 2026" in t[0]["text"] and "predict a podium" in t[0]["text"]
    assert t[0]["cache"]["intent"] is None                          # the refusal leaves the cache untouched
    t, _ = run(assistant, ["Predict Leclerc at Monaco", "2026"])             # the reply to "Which race?"
    assert t[1]["kind"] == "refuse" and "predict a podium" in t[1]["text"]
    t, _ = run(assistant, ["What are the chances of rain at Silverstone?"])
    assert t[0]["kind"] == "refuse" and "prediction_request" not in t[0]


def test_prediction_routes_to_prediction_view(assistant):
    t, _ = run(assistant, ["Predict Norris at the 2024 Miami Grand Prix starting from P3"])
    assert t[0]["kind"] == "predict"
    req = t[0]["prediction_request"]
    assert req["driverId"] == 846 and req["given"]["grid_pos"] == 3


def test_team_narrows_ambiguous_driver():
    from preprocessing.entities import EntityExtractor
    x = EntityExtractor()
    e = x.extract("Ricciardo against Verstappen at Red Bull: who beat whom?")
    assert e.drivers == [817, 830] and not e.ambiguous and e.notes
    e = x.extract("Schumacher at Jordan")             # Michael (1991) and Ralf both drove for Jordan: still ask
    assert e.ambiguous and not e.drivers


def test_relative_year_followups(assistant=None):
    from app.pipeline import Assistant
    from preprocessing.session import Session
    from retrieval.kg import KG
    a, s = Assistant(KG(), log_path=None), Session()
    a.handle(s, "How many wins did Lewis Hamilton have at Silverstone before 2020?", models=None)
    t = a.handle(s, "what about after?", models=None)
    assert t["kind"] == "answer" and t["template"] == "driver_at_circuit"
    assert (t["params"]["yearFrom"], t["params"]["yearTo"]) == (2020, 2024)
    assert "2020-2024" in t["llm_question"]
    assert a.handle(s, "What is the weather in Maranello?", models=None)["kind"] == "refuse"
