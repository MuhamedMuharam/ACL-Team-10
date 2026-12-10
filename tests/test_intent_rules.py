"""Rule-based intent fixes found after the held-out evaluation (no Neo4j, no data files needed)."""
from preprocessing.intent_rules import classify


def test_classified_finishes_compared_to_entries_is_reliability():
    # held-out item 7: "compared to" used to outvote the team question and the app asked for two drivers
    for q in ["How many classified finishes did Williams manage in 2019 compared to entries?",
              "Williams classified finishes vs entries in 2019",
              "How many of Renault's entries were classified in 2018?"]:
        assert classify(q)["intent"] == "constructor_performance", q


def test_driver_comparisons_still_head_to_head():
    for q in ["Hamilton compared to Bottas at Mercedes", "Leclerc vs Sainz in qualifying", "Who finished ahead more often, Norris or Piastri?"]:
        assert classify(q)["intent"] == "head_to_head", q


def test_v8_general_patterns():
    # the patterns behind the held-out errors, checked on other wordings than the test questions
    cases = [("Who moved up through the field the most at the 2022 Austrian Grand Prix?", "qualifying_grid"),
             ("Who made the biggest gain at the 2019 German Grand Prix?", "qualifying_grid"),
             ("How large was the field of drivers in 1995?", "season_history"),
             ("How many times has Spa featured on the calendar?", "race_facts"),
             ("How did Kimi Raikkonen's races typically end?", "driver_profile"),
             ("Which laps did Verstappen lead in 2023?", "out_of_scope"),
             ("Who led the most laps at Monza in 2019?", "out_of_scope")]
    for q, want in cases:
        assert classify(q)["intent"] == want, q


def test_out_of_scope_topic_wins_over_a_prediction_word():
    # "chances" / "odds" used to outvote the weather and post-2024 patterns and open the prediction form
    for q in ["What are the chances of rain at Silverstone?",
              "How likely is a wet race at Spa?",
              "What are the odds Leclerc gets a podium at the 2026 Monaco GP?",
              "Predict Leclerc at the 2025 Monaco Grand Prix",
              "What is the probability Hamilton wins in 2027?",
              "Who will win the next race?",
              "How many tyres did Ferrari use in 2023?",
              "How fast is a Ferrari F1 car?",
              "Who won the 1949 British Grand Prix?"]:
        assert classify(q)["intent"] == "out_of_scope", q
    for q in ["What are the odds Leclerc gets a podium at the 2024 Monaco GP?",
              "Predict Norris at the 2024 Miami Grand Prix starting from P3",
              "How fast was Hamilton's quickest pit stop at the 2023 Qatar Grand Prix?"]:
        assert classify(q)["intent"] != "out_of_scope", q


def test_future_seasons_have_no_fixed_upper_cutoff():
    for year in (2025, 2030, 2031, 2100, 9999):
        assert classify(f"What are the odds Leclerc podiums at the {year} Monaco GP?")["intent"] == "out_of_scope"
    assert classify("Who topped the standings in 2024-25?")["intent"] == "out_of_scope"
    assert classify("Did Ferrari score more than 3000 points before 2024?")["intent"] != "out_of_scope"
