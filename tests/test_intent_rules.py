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
