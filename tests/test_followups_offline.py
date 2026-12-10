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


def test_future_year_reply_refuses_and_keeps_the_pending_prediction(a):
    _, refused, corrected = chat(a, "Predict Leclerc from P6", "2031?", "2024 Monaco GP")
    assert (refused["intent"], refused["kind"]) == ("out_of_scope", "refuse")
    assert "no data for 2031" in refused["text"]
    assert corrected["kind"] == "predict" and corrected["prediction_request"]["given"] == {"grid_pos": 6}


@pytest.mark.parametrize("year", [1799, 1949])
def test_race_season_below_coverage_is_refused(a, year):
    turn, = chat(a, f"Who won the {year} British GP?")
    assert (turn["kind"], turn["intent"]) == ("refuse", "out_of_scope")
    assert f"no data for {year}" in turn["text"]


def test_first_supported_season_and_birth_year(a):
    race, = chat(a, "Who won the 1950 British GP?")
    assert race["template"] == "race_podium" and race["entities"]["race"] == "1950 British Grand Prix"
    profile, = chat(a, "Was Niki Lauda born in 1949?")
    assert profile["template"] == "driver_profile" and profile["params"]["driverId"] == 182
    assert "seasons" not in profile["entities"]
    mixed = a.x.extract("How many wins did Niki Lauda, born in 1949, have in 1975?")
    assert mixed.years == [1975]


def test_pre_1950_followup_and_exclusive_bounds(a):
    _, refused, accepted = chat(a, "Who won the 1951 British GP?", "And in 1949?", "1950?")
    assert refused["kind"] == "refuse" and "1949" in refused["text"]
    assert accepted["template"] == "race_podium"
    before, = chat(a, "How many races were held at Silverstone before 1950?")
    assert before["kind"] == "refuse" and "1949" in before["text"]
    after, = chat(a, "How many races were held at Silverstone after 1949?")
    assert (after["params"]["yearFrom"], after["params"]["yearTo"]) == (1950, 2024)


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
    ("What was the slowest and fastest stop at the 2020 Austrian Grand Prix?", "race_stop_extremes", {"raceId": 1031}),
    ("What was the slowest pit stop at the 2021 British Grand Prix?", "race_stop_extremes", {"raceId": 1061, "driverId": None}),
    ("Which team had the longest pit stop at the 2024 Bahrain Grand Prix?", "race_stop_extremes", {"raceId": 1121}),
    ("What was Verstappen's slowest stop at the 2023 Qatar Grand Prix?", "race_stop_extremes", {"raceId": 1115, "driverId": 830}),
    ("Which pit stop took the most time at the 2020 Austrian Grand Prix?", "race_stop_extremes", {"raceId": 1031}),
    ("What was the worst pit stop at the 2020 Austrian Grand Prix?", "race_stop_extremes", {"raceId": 1031}),
    ("Who had the longest average stop at the 2020 Austrian Grand Prix?", "race_stop_counts", {"raceId": 1031}),   # "average" stays on counts
    ("How many times did each driver stop at the 2023 Qatar Grand Prix?", "race_stop_counts", {"raceId": 1115, "driverId": None}),
    ("Who was on pole most often at Monaco?", "circuit_poles", {"circuitId": 6, "driverId": None}),
    ("Who won the 1988 championship?", "season_points_table", {"yearFrom": 1988}),
])
def test_entities_reach_the_template(a, q, template, params):
    t = chat(a, q)[-1]
    assert t["template"] == template, (q, t["template"])
    assert all(t["params"].get(k) == v for k, v in params.items()), (q, t["params"])


@pytest.mark.parametrize("q", [
    "Which driver spent the most time in the pits at the 2023 Monaco Grand Prix?",
    "Who lost the most time in the pit lane at the 2021 Monaco Grand Prix?",
])
def test_total_pit_time_is_not_one_slowest_stop(a, q):
    assert chat(a, q)[-1]["template"] != "race_stop_extremes"         # no template sums a driver's time in the pits


@pytest.mark.parametrize("q, template", [
    ("When did Fernando Alonso make his debut?", "driver_profile"),
    ("What was Lewis Hamilton's first race?", "driver_profile"),
    ("When did Norris debut in F1?", "driver_profile"),
    ("How old was Max Verstappen when he debuted?", "driver_profile"),
    ("When did Lewis Hamilton get his first race win?", "driver_summary"),        # a first win is not the debut
    ("When did Lewis Hamilton win his first race?", "driver_summary"),
    ("How many points did Lewis Hamilton score in his first race?", "driver_summary"),  # the profile has no points
    ("How did Hamilton do in the first race of 2021?", "driver_summary"),         # a season's first race, not the debut
    ("What was Lewis Hamilton's first start for Ferrari?", "driver_summary"),     # the profile cannot narrow to a team
])
def test_debut_questions_get_the_driver_profile(a, q, template):
    t = chat(a, q)[-1]
    assert t["template"] == template, (q, t["intent"], t["template"])


@pytest.mark.parametrize("first, then, template", [
    ("What was Lewis Hamilton's first race?", "How many wins did he get in 2020?", "driver_summary"),
    ("When did Alonso debut?", "What about in 2010?", "driver_summary"),
    ("When did Alonso debut?", "And Lewis Hamilton?", "driver_profile"),
])
def test_a_followup_takes_the_debut_wording_only_when_it_asks_nothing_else(a, first, then, template):
    t = chat(a, first, then)[-1]
    assert t["template"] == template, (then, t["intent"], t["template"])


def test_followup_keeps_the_one_race_driver(a):
    t = chat(a, "Where did Norris finish at the 2019 British Grand Prix?", "and in 2020?", "How many wins did he get in his career?")
    assert t[1]["template"] == "driver_race_result" and t[1]["params"]["driverId"] == 846 and t[1]["params"]["raceId"] == 1034
    assert t[2]["template"] == "driver_summary" and t[2]["params"]["yearFrom"] == 1950     # "career" = every season


# ---------------------------------------------------------------- entity fixes (28 Nov)
@pytest.mark.parametrize("reply, driver", [("Lewis", 1), ("Duncan", 708)])
def test_shared_surname_requires_a_choice(a, reply, driver):
    first, answer = chat(a, "How many wins did Hamilton have?", reply)
    assert first["kind"] == "clarify" and "template" not in first
    assert "Lewis Hamilton" in first["text"] and "Duncan Hamilton" in first["text"]
    assert answer["template"] == "driver_summary" and answer["params"]["driverId"] == driver
    assert answer["llm_question"] == "How many wins did Hamilton have?"
    assert answer["prompt_entities"]["driver"] == f"{reply} Hamilton"


def test_team_or_season_identifies_the_driver(a):
    for question in ("How many wins did Hamilton have for HWM?", "How many wins did Hamilton have in 1952?"):
        assert chat(a, question)[0]["params"]["driverId"] == 708
    conflict = chat(a, "How many wins did Hamilton have for HWM in 2020?")[0]
    assert conflict["kind"] == "clarify" and "Duncan Hamilton" in conflict["text"]


def test_two_ambiguous_surnames_remember_both_choices_in_order(a):
    first, second, answer = chat(a, "Hamilton vs Rosberg in qualifying", "Lewis", "Nico")
    assert "Duncan Hamilton" in first["text"] and "Keke Rosberg" in second["text"]
    assert answer["template"] == "h2h_qualifying"
    assert (answer["params"]["driverId"], answer["params"]["driverId2"]) == (1, 3)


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


# ---------------------------------------------------------------- the size of the field (5 Dec)
@pytest.mark.parametrize("q", [
    "What was the size of the 2010 driver field?", "What was the field size in 2016?", "Give me the size of the 1995 field",
])
def test_size_of_the_field_gets_the_season_overview(a, q):
    t = chat(a, q)[-1]
    assert (t["intent"], t["template"]) == ("season_history", "season_overview"), q


@pytest.mark.parametrize("q", [
    "Who scored the most points in 2021?", "Who led the points in 2021?", "Who led the field in points in 2021?",
    "Who led the driver field in points in 2021?", "What was the size of the gap at the top of the 2021 standings?",
    "What was the size of the title margin over the field in 2021?",
    "What was the size of the points lead over the rest of the field in 2021?",
])
def test_points_and_standings_questions_stay_on_the_points_table(a, q):
    t = chat(a, q)[-1]
    assert (t["intent"], t["template"]) == ("season_history", "season_points_table"), q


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


@pytest.mark.parametrize("message", ["How many wins did Hamilton have in 2020 please", "Thanks", "never mind",
                                     "Thank you, great", "sorry, cheers", "hello there"])
def test_polite_words_are_not_read_as_misspelled_drivers(a, message):
    assert "Did you mean" not in chat(a, message)[0]["text"]


def test_please_after_a_race_reply_does_not_derail_the_prediction(a):
    t = chat(a, "Predict Leclerc from P6", "2024 Monaco Grand Prix please")
    assert t[1]["kind"] == "predict" and t[1]["prediction_request"]["given"] == {"grid_pos": 6}


def test_a_real_typo_is_still_suggested(a):
    assert "Did you mean Charles Leclerc" in chat(a, "How many wins did Leclarc have?")[0]["text"]


def test_an_unreachable_graph_gives_a_message_not_a_crash():
    from neo4j.exceptions import ServiceUnavailable

    class DownKG:
        def run(self, cypher, params):
            raise ServiceUnavailable("down")

    t = Assistant(DownKG(), mode="rules", log_path=None).handle(Session(), "How many podiums did Leclerc get in 2022?")
    assert t["kind"] == "no_data" and "reach the knowledge graph" in t["text"]


def test_followup_tells_the_model_what_the_rows_are_about_now(a):
    # the quoted question still says Leclerc and 2022; without the current values qwen refused a 2020 Norris row
    t = chat(a, "How many podiums did Leclerc get in 2022?", "And in 2020?", "What about Norris?")[-1]
    assert t["llm_question"] == ('What about Norris? (follow-up to the previous question: "How many podiums did Leclerc '
                                 'get in 2022?"; now about driver Lando Norris, seasons 2020)')
