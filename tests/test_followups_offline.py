"""Follow-up and clarification flows that need no Neo4j: a stub graph returns one row for any query.

Checks that a follow-up naming no intent keeps the cached intent and template ("What about Sainz?" after a
head-to-head stays a head-to-head; "what about Ferrari?" after a reliability question stays reliability), and that
the reply to a missing-slot question ("Which race?") continues the question that was asked.
"""
import pytest

from app.pipeline import Assistant
from preprocessing.session import Session


class StubKG:
    def run(self, cypher, params):
        return [{"x": 1}], ["x"], 1

    def run_graph(self, cypher, params):
        return [], []


@pytest.fixture(scope="module")
def a():
    return Assistant(StubKG(), mode="rules", log_path=None)


def chat(a, *msgs):
    s = Session()
    return [a.handle(s, m, models=None) for m in msgs]


def test_what_about_keeps_head_to_head(a):
    t = chat(a, "Compare Norris and Ricciardo at McLaren", "what about Sainz?")[-1]
    assert t["intent"] == "head_to_head" and t["template"] == "h2h_race"
    assert t["params"]["driverId"] == 846 and t["params"]["driverId2"] == 832          # Norris vs Sainz


def test_what_about_keeps_the_sub_template(a):
    t = chat(a, "How reliable was Williams between 2014 and 2021?", "what about ferrari?", "And between 2000 and 2005?")
    assert [x["template"] for x in t] == ["constructor_reliability"] * 3
    assert t[-1]["params"]["constructorId"] == 6 and t[-1]["params"]["yearFrom"] == 2000


def test_reply_to_missing_race_continues_the_prediction(a):
    t = chat(a, "Predict Leclerc", "at the 2024 Monaco GP")
    assert t[0]["kind"] == "clarify" and t[1]["kind"] == "predict"


def test_reply_to_missing_years_keeps_the_question(a):
    t = chat(a, "Who changed teams in 2021?", "between 2020 and 2021")
    assert t[1]["template"] == "team_changes"


def test_ordinal_answer_to_ambiguity(a):
    t = chat(a, "How many points did Schumacher score?", "the second one")[-1]
    assert t["kind"] == "answer" and t["params"]["driverId"] == 30                      # Michael (listed second)


def test_out_of_scope_keeps_cache(a):
    t = chat(a, "How many podiums did Leclerc get in 2022?", "Tell me a joke", "And in 2021?")
    assert t[1]["kind"] == "refuse" and t[2]["params"]["driverId"] == 844 and t[2]["params"]["yearFrom"] == 2021


def test_same_missing_question_is_not_asked_three_times(a):
    t = chat(a, "How reliable was the team in 2020?", "no specific team")
    assert t[0]["text"] == "Which team (constructor) do you mean?"
    assert t[1]["kind"] == "clarify" and "season-wide" in t[1]["text"]                   # guidance, not the same question


def test_new_question_during_a_clarification_is_a_new_question(a):
    t = chat(a, "Predict Leclerc", "Who won the 2023 Monaco Grand Prix?")
    assert t[1]["intent"] == "race_facts" and t[1]["template"] == "race_podium"


# ---------------------------------------------------------------- one-race / one-circuit templates (28 Nov)
@pytest.mark.parametrize("q, template, params", [
    ("Who got pole at the 2021 Monaco Grand Prix?", "race_qualifying", {"raceId": 1056, "driverId": None}),
    ("What was Leclerc's qualifying position at the 2022 Monaco Grand Prix?", "race_qualifying", {"raceId": 1080, "driverId": 844}),
    ("Where did Norris finish at the 2019 British Grand Prix?", "driver_race_result", {"driverId": 846, "raceId": 1019}),
    ("How many wins did Ferrari get at Monza?", "constructor_at_circuit", {"constructorId": 6, "circuitId": 14}),
    ("Hamilton pit stops at the 2023 Qatar Grand Prix", "race_fastest_stops", {"raceId": 1115, "driverId": 1}),
    ("How many times did each driver stop at the 2023 Qatar Grand Prix?", "race_stop_counts", {"raceId": 1115, "driverId": None}),
    ("Who was on pole most often at Monaco?", "circuit_poles", {"circuitId": 6, "driverId": None}),
    ("Who won the 1988 championship?", "season_points_table", {"yearFrom": 1988}),
])
def test_entities_reach_the_template(a, q, template, params):
    t = chat(a, q)[-1]
    assert t["template"] == template, (q, t["template"])
    assert all(t["params"].get(k) == v for k, v in params.items()), (q, t["params"])


def test_followup_keeps_the_one_race_driver(a):
    t = chat(a, "Where did Norris finish at the 2019 British Grand Prix?", "and in 2020?", "How many wins did he get in his career?")
    assert t[1]["template"] == "driver_race_result" and t[1]["params"]["driverId"] == 846 and t[1]["params"]["raceId"] == 1034
    assert t[2]["template"] == "driver_summary" and t[2]["params"]["yearFrom"] == 1950     # "career" = every season


# ---------------------------------------------------------------- entity fixes (28 Nov)
def test_typo_is_suggested_not_guessed(a):
    t = chat(a, "How many podiums did Leclarc get in 2022?", "yes")
    assert t[0]["kind"] == "clarify" and "Did you mean Charles Leclerc" in t[0]["text"]
    assert t[1]["params"]["driverId"] == 844 and t[1]["params"]["yearFrom"] == 2022


def test_typo_answer_with_another_name_keeps_the_question(a):
    t = chat(a, "Leclarc podiums 2022", "no, I mean Sainz")[-1]
    assert t["params"]["driverId"] == 832 and t["params"]["yearFrom"] == 2022


def test_name_without_apostrophe(a):
    assert chat(a, "Hamiltons wins in 2019")[-1]["params"]["driverId"] == 1


def test_renamed_race(a):
    t = chat(a, "Who won the 2021 Brazilian Grand Prix?")[-1]
    assert t["kind"] == "answer" and t["params"]["raceId"] == 1071                       # the Sao Paulo GP at Interlagos
    assert any("Sao Paulo" in n or "São Paulo" in n for n in t["entity_notes"])
    assert chat(a, "Who won the 2020 German Grand Prix?")[-1]["kind"] == "no_data"       # not mapped to the Eifel GP


def test_two_circuits_note(a):
    from preprocessing.entities import EntityExtractor
    e = a.x.extract("Monza vs Monaco races held")
    assert e.circuit == 14 and any("Two circuits" in n for n in e.notes)


# ---------------------------------------------------------------- every race of a season (28 Nov)
@pytest.mark.parametrize("q, params", [
    ("What are the results of the races in season 2023?", {"yearFrom": 2023, "driverId": None, "constructorId": None}),
    ("Who won each race in 2021?", {"yearFrom": 2021}),
    ("How many different drivers won a race in 2012?", {"yearFrom": 2012}),
    ("Which races did Ferrari win in 2019?", {"yearFrom": 2019, "constructorId": 6}),
    ("Which races did Hamilton win in 2020?", {"yearFrom": 2020, "driverId": 1}),
])
def test_season_race_winners(a, q, params):
    t = chat(a, q)[-1]
    assert t["template"] == "season_race_winners", (q, t["template"])
    assert all(t["params"].get(k) == v for k, v in params.items()), (q, t["params"])


def test_followup_narrows_an_ambiguous_name_with_the_cached_season(a):
    t = chat(a, "Which races did Hamilton win in 2020?", "What about Verstappen?")[-1]
    assert t["kind"] == "answer" and t["params"]["driverId"] == 830                     # only Max raced in 2020


def test_season_question_still_needs_a_season(a):
    t = chat(a, "Who won each race?", "2021")
    assert t[0]["kind"] == "clarify" and t[1]["template"] == "season_race_winners"


# ---------------------------------------------------------------- optional circuit / team filters (28 Nov)
@pytest.mark.parametrize("q, template, params", [
    ("How reliable was Ferrari at Monza?", "constructor_reliability", {"constructorId": 6, "circuitId": 14}),
    ("Why did Williams cars retire at Monaco?", "constructor_retirements", {"constructorId": 3, "circuitId": 6}),
    ("Norris vs Piastri at Monza", "h2h_race", {"driverId": 846, "driverId2": 857, "circuitId": 14}),
    ("How many pit stops has Lewis Hamilton made at Silverstone?", "driver_pit_summary", {"driverId": 1, "circuitId": 9}),
    ("How many wins did Hamilton get at Mercedes?", "driver_summary", {"driverId": 1, "constructorId": 131}),
    # without a circuit / team nothing changes
    ("How reliable was Williams between 2014 and 2021?", "constructor_reliability", {"constructorId": 3, "circuitId": None}),
    ("How many wins did Hamilton get in 2020?", "driver_summary", {"driverId": 1, "constructorId": None}),
])
def test_optional_filters(a, q, template, params):
    t = chat(a, q)[-1]
    assert t["template"] == template, (q, t["template"])
    assert all(t["params"].get(k) == v for k, v in params.items()), (q, t["params"])


def test_followup_keeps_the_circuit_for_reliability(a):
    t = chat(a, "How many wins did Ferrari get at Monza?", "How reliable were they?")[-1]
    assert t["template"] == "constructor_reliability" and t["params"]["circuitId"] == 14


def test_cached_team_does_not_leak_into_a_new_driver_question(a):
    t = chat(a, "How many wins did Hamilton get at Mercedes?", "How many wins did Alonso get in 2005?")[-1]
    assert t["params"]["driverId"] == 4 and t["params"]["constructorId"] is None


def test_new_head_to_head_does_not_inherit_a_cached_team(a):
    t = chat(a, "How reliable was Ferrari at Monza?", "Norris vs Piastri at Monza")[-1]
    assert t["template"] == "h2h_race" and t["params"]["constructorId"] is None and t["params"]["circuitId"] == 14
    t = chat(a, "Compare Norris and Ricciardo at McLaren", "what about Sainz?")[-1]
    assert t["params"]["constructorId"] == 1                                            # a follow-up keeps the team


def test_driver_retirements_at_a_circuit(a):
    t = chat(a, "Leclerc's retirements at Monaco")[-1]
    assert t["template"] == "driver_retirements" and t["params"]["driverId"] == 844 and t["params"]["circuitId"] == 6


def test_driver_poles_for_a_team(a):
    t = chat(a, "Hamilton's poles at Mercedes?")[-1]
    assert t["template"] == "driver_qualifying" and t["params"]["constructorId"] == 131


def test_stale_cache_entities_are_not_sent_to_the_llm(a):
    t = chat(a, "Leclerc's retirements at Monaco", "Which drivers changed teams between 2020 and 2021?")[-1]
    assert t["template"] == "team_changes" and "driver" not in t["prompt_entities"] and "Leclerc" not in t["prompt"][1]["content"]
    t = chat(a, "How many podiums did Leclerc get in 2022?", "And in 2020?")[-1]
    assert t["prompt_entities"] == {"driver": "Charles Leclerc", "seasons": "2020"}          # a follow-up keeps what it uses


def test_values_typed_before_the_race_clarification_are_kept(a):
    t = chat(a, "Predict Leclerc from P6", "at the 2024 Monaco GP")
    assert t[1]["prediction_request"]["given"] == {"grid_pos": 6}


def test_values_are_kept_over_several_clarification_turns(a):
    t = chat(a, "Predict the podium from P6", "Leclerc, aged 26", "at the 2024 Monaco GP")
    assert t[-1]["prediction_request"]["given"] == {"grid_pos": 6, "driver_age": 26.0}


def test_a_later_reply_overrides_an_earlier_value(a):
    t = chat(a, "Predict Leclerc from P6", "at the 2024 Monaco GP from P3")
    assert t[-1]["prediction_request"]["given"] == {"grid_pos": 3}


def test_values_are_kept_when_the_season_had_two_races_at_the_circuit(a):
    t = chat(a, "Predict Leclerc from P6 at Silverstone in 2020", "the 70th Anniversary Grand Prix")
    assert t[0]["kind"] == "clarify" and t[1]["kind"] == "predict"
    assert t[1]["prediction_request"]["given"] == {"grid_pos": 6}


def test_another_driver_does_not_inherit_the_pending_values(a):
    t = chat(a, "Predict Leclerc from P6", "Predict Norris at the 2024 Miami GP")
    assert t[-1]["prediction_request"]["given"] == {}


def test_a_new_question_drops_the_pending_values(a):
    t = chat(a, "Predict Leclerc from P6", "Who won the 2019 German Grand Prix?", "Predict Leclerc at the 2024 Monaco GP")
    assert t[-1]["prediction_request"]["given"] == {}


def test_a_full_race_name_alone_answers_which_race(a):
    t = chat(a, "Predict Leclerc from P6", "the 2024 Monaco Grand Prix")
    assert t[1]["kind"] == "predict" and t[1]["prediction_request"]["given"] == {"grid_pos": 6}


def test_a_question_about_a_race_is_still_a_new_question(a):
    t = chat(a, "Predict Leclerc from P6", "Who won the 2019 German Grand Prix?")
    assert t[1]["intent"] == "race_facts"
