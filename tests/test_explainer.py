"""Prediction explainer: saved model reproduces M1, inputs are validated, SHAP adds up, graph facts are pre-race."""
import math

import pytest

from prediction.explainer import FEATURE_SPEC, PodiumModel, PredictionService, explanation_fidelity


@pytest.fixture(scope="module")
def svc():
    try:
        from retrieval.kg import KG
        kg = KG(); kg.run("RETURN 1", {})
    except Exception:
        kg = None
    return PredictionService(kg=kg)


@pytest.fixture(scope="module")
def ver(svc):
    return svc.info(830, 1110)          # Verstappen, 2023 Belgian GP


def test_m1_probability_and_threshold(svc, ver):
    row, err = svc.m.validate(ver["defaults"], ver["unknown_defaults"])
    assert not err
    assert svc.m.probability(row) == pytest.approx(0.734655, abs=1e-6)
    assert svc.m.threshold == pytest.approx(0.241040, abs=1e-6)


def test_shap_adds_up_and_matches_m1_ranking(svc, ver):
    row, _ = svc.m.validate(ver["defaults"], ver["unknown_defaults"])
    out = svc.m.predict(row)
    assert out["shap_base"] == pytest.approx(0.155024, abs=1e-5)
    assert out["shap_check"] == pytest.approx(out["probability"], abs=1e-6)
    assert out["top_abs"] == ["grid_pos", "quali_position", "drv_podium_rate_last5"]
    assert out["shap"]["grid_pos"] == pytest.approx(0.118, abs=0.01)          # M1: +0.118 (Monte-Carlo noise ~0.004)


@pytest.mark.parametrize("field,value", [("grid_pos", 0), ("grid_pos", 40), ("quali_gap_pct", -1), ("drv_pts_share_before", 1.5),
                                         ("experience", 2.5), ("driver_age", None), ("grid_pos", "abc")])
def test_invalid_input_refused_without_probability(svc, ver, field, value):
    vals = dict(ver["defaults"]); vals[field] = value
    res = svc.run(ver, vals, [], models=[], call_llm=False)
    assert res["kind"] == "refuse" and res["errors"] and "probability" not in res


def test_unknown_only_where_m1_allows(svc, ver):
    _, err = svc.m.validate(ver["defaults"], ["quali_position"])
    assert not err
    _, err = svc.m.validate(ver["defaults"], ["grid_pos"])
    assert err


def test_grid_behind_field_refused(svc, ver):
    vals = dict(ver["defaults"]); vals["grid_pos"] = 25; vals["field_size"] = 20
    assert svc.m.validate(vals)[1]


def test_grid_pct_derived(svc, ver):
    row, _ = svc.m.validate(ver["defaults"], [])
    assert row["grid_pct"] == pytest.approx((6 - 1) / (20 - 1))


def test_graph_facts_strictly_before_race(svc, ver):
    if svc.kg is None:
        pytest.skip("Neo4j not running")
    facts = {f["template"]: f["rows"][0] for f in svc.graph_facts(ver)}
    assert facts["ctx_driver_at_circuit_before"]["wins_before"] == 2          # 2021, 2022; not the 2023 win itself
    assert facts["ctx_driver_season_before"]["races_before"] == 11            # rounds 1-11 of 2023


def test_fidelity_and_causal_flag(svc, ver):
    row, _ = svc.m.validate(ver["defaults"], [])
    out = svc.m.predict(row)
    good = "73.5% chance. His grid slot and qualifying position pushed the estimate up, as did his podium rate in the last five races."
    bad = "Starting sixth caused his podium."
    assert explanation_fidelity(good, out)["top3_mentioned"] == 1.0
    assert explanation_fidelity(good, out)["probability_stated"]
    assert not explanation_fidelity(good, out)["causal_language"]
    assert explanation_fidelity(bad, out)["causal_language"]


def test_causal_flag_ignores_negation():
    from prediction.explainer import CAUSAL
    assert not CAUSAL.search("These are what the model relies on, not causes.")
    assert CAUSAL.search("His grid slot caused the podium.")


def test_prediction_still_runs_when_the_graph_is_unreachable():
    from neo4j.exceptions import ServiceUnavailable

    class DownKG:
        def run(self, cypher, params):
            raise ServiceUnavailable("down")

    svc = PredictionService(kg=DownKG())
    info = svc.info(830, 1110)
    res = svc.run(info, info["defaults"], info["unknown_defaults"], models=[])
    assert res["kind"] == "predict" and res["facts"] == []


def test_prediction_cases_are_labelled_with_their_race(svc):
    from eval.prediction_eval import CASES
    for label, driver_id, race_id in CASES:
        race = svc.info(driver_id, race_id)["race"].replace("Grand Prix", "GP")
        assert label.endswith(race), (label, race)
