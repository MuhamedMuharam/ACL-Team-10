"""Prediction explanation evaluation: 6 real test-season cases x every model.

Cases are chosen from 2023-24 (the M1 test seasons) to cover both classes and the model's mistakes:
  TP  predicted podium, finished on the podium        FP  predicted podium, did not finish on it
  FN  predicted no podium, finished on the podium     TN  predicted no podium, did not (incl. a debutant with unknown form)

Per explanation: explanation fidelity (share of the 3 largest |SHAP| features named), probability stated, causal
wording flag, faithfulness (no number or name outside the context), latency, tokens.

Run:  .venv/bin/python -m eval.prediction_eval [--models a,b]
Writes eval/results/prediction_eval.jsonl and prediction_eval_summary.txt
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from eval import metrics as M
from llm import providers
from prediction.explainer import PredictionService, explanation_fidelity
from retrieval.kg import KG

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
CASES = [  # (label, driverId, raceId)
    ("TP Verstappen, 2023 Belgian GP", 830, 1110),
    ("FP Verstappen, 2024 Australian GP", 830, 1123),
    ("FN Gasly, 2023 Dutch GP", 842, 1111),
    ("FN Leclerc, 2024 Abu Dhabi GP", 844, 1144),
    ("TN Stroll, 2023 Saudi Arabian GP", 840, 1099),
    ("TN Bearman (debut), 2024 Saudi Arabian GP", 860, 1122),
]


def gazetteer():
    from preprocessing.entities import EntityExtractor
    x = EntityExtractor()
    return {M._n(n) for n in list(x.driver_name.values()) + list(x.constructor_name.values())}


def run(models):
    os.makedirs(RES, exist_ok=True)
    svc = PredictionService(kg=KG())
    gaz = gazetteer()
    out, rows = [], []
    path = os.path.join(RES, "prediction_eval.jsonl")
    cached = {(d["case"], d["model"]): d for d in map(json.loads, open(path, encoding="utf-8"))} if os.path.exists(path) else {}
    for label, did, rid in CASES:
        info = svc.info(did, rid)
        res = svc.run(info, info["defaults"], info["unknown_defaults"], models=[])
        assert res["kind"] == "predict", res
        ctx = json.loads(res["prompt"][1]["content"].split("Context:\n", 1)[1].rsplit("\n\nExplanation:", 1)[0])
        case = {"case": label, "driver": info["driver"], "race": info["race"], "probability": round(res["probability"], 4),
                "predicted_podium": res["predicted_podium"], "actual": info["actual"], "unknown": info["unknown_defaults"],
                "top3_shap": [(f, round(res["shap"][f], 4)) for f in res["top_abs"]]}
        print(f"{label:45} p={res['probability']:.3f} pred={'podium' if res['predicted_podium'] else 'no'} "
              f"actual=P{info['actual']['finish_position']} top3={res['top_abs']}")
        for mdl in models:
            c = cached.get((label, mdl))
            a = ({"text": c["explanation"], **{k: c[k] for k in ("error", "detail", "latency_ms", "input_tokens", "output_tokens")}}
                 if c and not c["error"] else providers.call(mdl, res["prompt"], rate_limit_retries=8, wait_s=8))   # re-score without re-calling
            text = a["text"] or ""
            fd = explanation_fidelity(text, res) if text else {}
            ok, en, nn = M.faithful(text, ctx, "", "", gaz, extra=[info["driver"], info["race"], info.get("constructor") or ""]) if text else (None, [], [])
            d = {**case, "model": mdl, "explanation": text, "error": a["error"], "detail": a.get("detail"),
                 "latency_ms": a["latency_ms"], "input_tokens": a["input_tokens"], "output_tokens": a["output_tokens"],
                 **{k: fd.get(k) for k in ("top3_mentioned", "mentioned", "probability_stated", "causal_language")},
                 "faithful": ok, "extra_numbers": en, "extra_names": nn,
                 "mentions_actual_result": bool(text) and any(w in text.lower() for w in ("actually finished", "in reality", "went on to"))}
            out.append(d)
            print(f"   {mdl:22} fid={d['top3_mentioned']} prob={d['probability_stated']} causal={d['causal_language']} "
                  f"faithful={ok} {en[:4]} {a['latency_ms']}ms {a['error'] or ''}")
    with open(os.path.join(RES, "prediction_eval.jsonl"), "w", encoding="utf-8") as f:
        for d in out:
            f.write(json.dumps(d, default=str) + "\n")
    summarize(out)


def summarize(out=None):
    if out is None:
        out = [json.loads(l) for l in open(os.path.join(RES, "prediction_eval.jsonl"), encoding="utf-8")]
    d = pd.DataFrame(out)
    ok = d[d["error"].isna()]
    cases = d.drop_duplicates("case")[["case", "probability", "predicted_podium", "actual", "unknown", "top3_shap"]]
    g = ok.groupby("model")
    s = pd.DataFrame({
        "explanations": d.groupby("model").size(),
        "api_errors": d.groupby("model")["error"].apply(lambda x: x.notna().sum()),
        "fidelity_top3": g["top3_mentioned"].mean().round(3),
        "probability_stated": g["probability_stated"].mean().round(3),
        "causal_language": g["causal_language"].mean().round(3),
        "faithfulness": g["faithful"].apply(lambda x: x.astype(float).mean()).round(3),
        "mentions_actual": g["mentions_actual_result"].mean().round(3),
        "mean_latency_ms": g["latency_ms"].mean().round(0),
        "mean_input_tokens": g["input_tokens"].mean().round(0),
        "mean_output_tokens": g["output_tokens"].mean().round(0),
    })
    text = "\n".join(["Prediction explanation evaluation", "", "cases", cases.to_string(index=False), "",
                      "per model", s.to_string(), "",
                      "fidelity_top3 = share of the 3 largest |SHAP| features the explanation names; causal_language = share",
                      "of explanations flagged for causal wording (lower is better); faithfulness = no number/name outside the context."])
    open(os.path.join(RES, "prediction_eval_summary.txt"), "w", encoding="utf-8").write(text + "\n")
    print(text)
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(providers.models()))
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    summarize() if a.summarize else run(a.models.split(","))
