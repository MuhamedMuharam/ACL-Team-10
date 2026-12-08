"""Generated routing test (no Neo4j): every entity a question names must reach the query, or be explicitly declared
not applicable for that kind of answer (retrieval/router.py NOT_APPLICABLE) and then reported as unused.

Question shapes x optional team / circuit / season add-ons, so a template that silently ignores a named entity
fails here before a user finds it.
"""
import itertools
import sys
import types

import pytest

sys.modules.setdefault("openai", types.ModuleType("openai")).OpenAI = getattr(sys.modules.get("openai"), "OpenAI", object)

from app.pipeline import Assistant                     # noqa: E402
from preprocessing.session import Session              # noqa: E402
from retrieval.router import NOT_APPLICABLE, _consumed  # noqa: E402

SHAPES = [
    "How many wins did Lewis Hamilton get{t}{c}{y}?", "How many points did Lewis Hamilton score{t}{c}{y}?",
    "Show Lewis Hamilton's points for each season{t}{c}{y}", "How many points did Ferrari score{c}{y}?",
    "How reliable was Ferrari{c}{y}?", "Why did Ferrari cars retire{c}{y}?", "Lewis Hamilton vs Valtteri Bottas{t}{c}{y}",
    "Who out-qualified whom, Lewis Hamilton or Valtteri Bottas{t}{c}{y}?", "Who has the most wins at Monza{t2}{y}?",
    "How many races were held at Monza{y}?", "How many poles did Lewis Hamilton get{t}{c}{y}?",
    "Who took the most pole positions{t2}{c}{y}?", "How many pit stops did Lewis Hamilton make{t}{c}{y}?",
    "Who led the points{t2} in 2021?", "Who won each race in 2021{t2}?", "What were Lewis Hamilton's retirement reasons{t}{c}{y}?",
]
ADD_T, ADD_C, ADD_Y = ["", " for Mercedes"], ["", " at Silverstone"], ["", " in 2019", " between 2014 and 2018"]
QUESTIONS = sorted({s.format(t=t, t2=t.replace("Mercedes", "Mercedes drivers"), c=c, y=y)
                    for s in SHAPES for t, c, y in itertools.product(ADD_T, ADD_C, ADD_Y)}) + [
    "Who won the 2021 Monaco Grand Prix?", "Who got pole at the 2021 Monaco Grand Prix?",
    "Where did Lewis Hamilton finish at the 2021 Monaco Grand Prix?", "Where did Lewis Hamilton qualify for the 2021 Monaco Grand Prix?",
    "What was the fastest pit stop at the 2021 Monaco Grand Prix?", "How did Mercedes qualify at the 2021 Monaco Grand Prix?",
    "How many stops did each driver make at the 2021 Monaco Grand Prix?", "Where is Silverstone?", "Who is Lewis Hamilton?",
    "Which drivers changed teams between 2020 and 2021?", "How many drivers raced in 2021?",
]


class StubKG:
    def run(self, cypher, params):
        return [{"x": 1}], ["x"], 1

    def run_graph(self, cypher, params):
        return [], []


@pytest.fixture(scope="module")
def a():
    return Assistant(StubKG(), mode="rules", log_path=None)


@pytest.mark.parametrize("q", QUESTIONS)
def test_every_named_entity_reaches_the_query_or_is_reported(a, q):
    t = a.handle(Session(), q, models=None)
    if t["kind"] != "answer":
        return                                             # clarification / refusal: nothing was answered
    named = {"years" if e == "years" else e for e in t["entities_named"]} - {"race"}
    for e in named:
        if _consumed(e, t["template"], t["params"]):
            continue
        assert (t["template"], e) in NOT_APPLICABLE, f"{q!r}: {e} silently dropped by {t['template']}"
        assert t.get("unused_entities"), f"{q!r}: {e} not used but not reported"


def test_not_applicable_list_only_holds_real_gaps():
    """A pair on the list must really have no parameter for that entity (no stale entries)."""
    from retrieval.router import template_params
    prm = {"driver": "driverId", "constructor": "constructorId", "circuit": "circuitId", "years": "yearFrom", "driver2": "driverId2"}
    for tpl, e in NOT_APPLICABLE:
        assert prm[e] not in template_params(tpl), (tpl, e)
