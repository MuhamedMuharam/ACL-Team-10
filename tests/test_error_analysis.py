"""Error stages from saved results (no Neo4j, no LLM): a language-model answer that leaves a fact out or says
"no data" over rows that answer it is misread; a number or name that is not in the rows is invented."""
import pytest

from eval.error_analysis import frozen_intent_failures, load_saved, pipeline_stage, sheet_stage, stage_report, turn_stage


def turn(type_="standard", correctness=1.0, faithful=True, says_insufficient=False, error=None):
    return {"type": type_, "correctness": correctness, "faithful": faithful,
            "says_insufficient": says_insufficient, "error": error}


@pytest.mark.parametrize("t, stage", [
    (turn(), None),                                                         # right answer
    (turn(correctness=0.0, says_insufficient=True), "misread"),             # run6 ps6 qwen: "no data" over Red Bull rows
    (turn(correctness=0.5), "misread"),                                     # half the facts left out
    (turn(faithful=False), "invented"),                                     # all facts, plus a number not in the rows
    (turn(correctness=0.5, faithful=False), "misread"),                     # the first stage that went wrong
    (turn("insufficient", correctness=None, says_insufficient=True), None),  # probe refused, as it should be
    (turn("insufficient", correctness=None), "invented"),                   # probe answered from rows without the fact
], ids=["right", "false-no-data", "fact-left-out", "extra-number", "misread-first", "probe-refused", "probe-answered"])
def test_turn_stage(t, stage):
    assert turn_stage(t) == stage


NO_DATA = "The knowledge graph does not have the data to answer that."


def sheet_row(item, answer, kind="answer", auto_faithful=True, model="qwen/qwen3.8-27b"):
    return {"item": item, "model": model, "kind": kind, "answer": answer, "auto_faithful": auto_faithful}


@pytest.mark.parametrize("row, stage", [
    (sheet_row(1, "Jenson Button won 3 races in 2011."), None),
    (sheet_row(4, NO_DATA), "misread"),                                     # qwen: Ricciardo's podiums were in the rows
    (sheet_row(19, "Tsunoda reached Q3 4 times. The data does not include sessions before 1994."), None),
    (sheet_row(23, "an average of 1.39 stops; 9 stops in all", auto_faithful=False), "invented"),
    (sheet_row(4, NO_DATA, auto_faithful=False), "misread"),                # the first stage that went wrong
    ({**sheet_row(22, NO_DATA), "question": "Which team did the quickest pit stop at the 2024 Bahrain Grand Prix?"}, "query"),                                      # the rows held no constructor
    ({**sheet_row(30, "so he was 17 years old", auto_faithful=False),
      "question": "How old was Max Verstappen when he debuted?"}, "query"),  # the profile held no debut
    (sheet_row(38, "My knowledge graph covers 1950-2024.", kind="refuse"), None),
    (sheet_row(24, "2,300.8 milliseconds", auto_faithful=False, model="allam-2-7b"), "misread"),     # 23008.0 ms
    (sheet_row(24, "23 008.0 ms", auto_faithful=False, model="openai/gpt-oss-20b"), None),          # false flag
    (sheet_row(1, "Jenson Button achieved 1 win", model="allam-2-7b"), "misread"),                  # rater 2: 3 wins
    (sheet_row(40, "The model estimates 41 %.", kind="predict", auto_faithful=False), "invented"),
], ids=["right", "false-no-data", "scope-note-is-not-no-data", "extra-number", "misread-first", "query-item", "query-before-invented",
        "refusal", "read-misread", "read-false-flag", "read-missed-by-flag", "explanation-number"])
def test_sheet_stage(row, stage):
    assert sheet_stage(row) == stage


@pytest.fixture(scope="module")
def report():
    return {r["stage"]: r for r in stage_report(*load_saved(("run5", "run6")))}


def test_report_has_the_five_stages_in_order(report):
    assert list(report) == ["intent", "entities", "query", "misread", "invented"]


def test_report_counts_from_the_saved_runs_and_the_sheet(report):
    assert {s: (r["qa"], r["sheet"]) for s, r in report.items()} == {
        "intent": (0, None), "entities": (0, None), "query": (0, 4), "misread": (1, 4), "invented": (0, 3)}


def test_heldout_replay_shows_only_the_pipeline_stages():
    heldout = [{"question": "How often has Interlagos been on the calendar?", "gold": "race_facts",
                "got": "season_history", "kind": "clarify", "stage": "intent"}]
    rows = {r["stage"]: r["heldout"] for r in stage_report([], [], [], heldout)}
    assert rows == {"intent": 1, "entities": 0, "query": 0, "misread": None, "invented": None}


def test_report_examples(report):
    assert all(1 <= len(r["examples"]) <= 2 for s, r in report.items() if r["qa"] or r["sheet"])
    assert "ps6" in report["misread"]["examples"][0]                         # qwen, "no data" over Red Bull rows
    assert all(any(f"item {i}" in e for i in (21, 22, 27, 30)) for e in report["query"]["examples"])


@pytest.mark.parametrize("row", [
    {**sheet_row(22, "Red Bull made the quickest stop."), "question": "Who won the 2024 Bahrain Grand Prix?"},
    {**sheet_row(24, "Hamilton averaged 23008.0 ms.", model="allam-2-7b"), "question": "Lewis Hamilton's pit stops in 2018"},
], ids=["query-item-asks-something-else", "hand-read-answer-changed"])
def test_a_regenerated_sheet_stops_the_hand_reads(row):
    with pytest.raises(ValueError, match="read by hand"):
        sheet_stage(row)


@pytest.mark.parametrize("gold, turn, stage", [
    ("out_of_scope", {"kind": "refuse"}, None),
    ("out_of_scope", {"kind": "answer", "intent": "driver_performance"}, "intent"),
    ("race_facts", {"kind": "clarify", "intent": "season_history"}, "intent"),      # Interlagos -> "Which season?"
    ("race_facts", {"kind": "clarify", "intent": "race_facts"}, "entities"),
    ("race_facts", {"kind": "no_data", "intent": "race_facts", "template": "race_podium"}, "query"),
    ("race_facts", {"kind": "no_data", "intent": "race_facts", "template": None}, "entities"),
    ("race_facts", {"kind": "answer", "intent": "race_facts", "template": "race_podium"}, None),
], ids=["oos-refused", "oos-answered", "wrong-intent", "clarify", "no-data-with-template", "no-data-no-template", "right"])
def test_pipeline_stage(gold, turn, stage):
    assert pipeline_stage(gold, turn) == stage


def test_frozen_intent_failures_come_from_the_saved_held_out_result():
    assert frozen_intent_failures() == (7, 50)                                # report 9.4: 0.860 on 50 questions
