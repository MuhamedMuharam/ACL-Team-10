"""Qualitative sheet: 4 questions x 10 intents (from the held-out intent set) x every model.

Each question goes through the deployed pipeline; answer questions get every model's answer, prediction questions
get every model's explanation (chat-mode defaults), out-of-scope questions get the refusal (same for all models).
The sheet leaves the human columns empty: two raters fill fluency 1-5 and a causal-wording yes/no for each row.
Automatic columns (faithful, causal flag) are there to compare with the raters.

Run:  .venv/bin/python -m eval.qualitative_sheet [--models a,b] [--zero-shot]
Writes eval/results/qualitative_sheet.csv (for the raters) and qualitative_sheet.md, and prints the sheet.
"""
import argparse
import json
import os

import pandas as pd

from app.pipeline import Assistant
from eval import metrics as M
from llm import providers
from prediction.explainer import PredictionService, explanation_fidelity
from preprocessing.session import Session
from retrieval.kg import KG

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
PER_INTENT = 4


def questions():
    h = pd.read_csv(os.path.join(HERE, "testsets", "intent_heldout.csv"))
    return h.groupby("intent", sort=False).head(PER_INTENT).reset_index(drop=True)


def run(models, few_shot=True):
    os.makedirs(RES, exist_ok=True)
    kg = KG()
    a = Assistant(kg, log_path=None)
    svc = PredictionService(kg=kg, builder=None)
    gaz = {M._n(n) for n in list(a.x.driver_name.values()) + list(a.x.constructor_name.values())}
    qs = questions()
    rows = []
    for i, q in qs.iterrows():
        t = a.handle(Session(), q["question"], models=None, few_shot=few_shot)
        base = {"item": i + 1, "intent": q["intent"], "question": q["question"], "kind": t["kind"],
                "routed_intent": t.get("intent"), "template": t.get("template")}
        if t["kind"] == "answer":
            for mdl in models:
                r = providers.call(mdl, t["prompt"], rate_limit_retries=8, wait_s=8)
                text = r["text"] or f"[{providers.API_ERROR}] " + t["fallback"]
                ok, en, nn = M.faithful(text, t["rows"], q["question"], t["scope"], gaz, extra=[json.dumps(t["entities"])])
                rows.append({**base, "model": mdl, "answer": text, "auto_faithful": ok, "auto_causal": None})
        elif t["kind"] == "predict":
            req = t["prediction_request"]
            info = svc.info(req["driverId"], req["raceId"])
            vals = {**info["defaults"], **req.get("given", {})}
            res = svc.run(info, vals, [k for k in info["unknown_defaults"] if k not in req.get("given", {})], models=[])
            for mdl in models:
                if res["kind"] != "predict":
                    rows.append({**base, "model": mdl, "answer": "Refused: " + "; ".join(res["errors"]), "auto_faithful": None, "auto_causal": None})
                    continue
                r = providers.call(mdl, res["prompt"], rate_limit_retries=8, wait_s=8)
                text = r["text"] or f"[{providers.API_ERROR}] " + res["fallback"]
                fd = explanation_fidelity(text, res)
                rows.append({**base, "model": mdl, "answer": f"p={res['probability']:.3f} ({'podium' if res['predicted_podium'] else 'no podium'}). " + text,
                             "auto_faithful": None, "auto_causal": fd["causal_language"]})
        else:                                   # refuse / clarify / no_data: no LLM involved, one row per model for the raters
            for mdl in models:
                rows.append({**base, "model": mdl, "answer": t["text"], "auto_faithful": None, "auto_causal": None})
        print(f"{i + 1:2} {q['intent']:24} {t['kind']:8} {q['question'][:70]}")
    d = pd.DataFrame(rows)
    for c in ("rater1_fluency_1to5", "rater2_fluency_1to5", "rater1_causal_yes_no", "rater2_causal_yes_no", "notes"):
        d[c] = ""
    d.to_csv(os.path.join(RES, "qualitative_sheet.csv"), index=False)
    md = ["# Qualitative sheet", "", f"{len(qs)} questions ({PER_INTENT} per intent, held-out set) x {len(models)} models, "
          f"{'few' if few_shot else 'zero'}-shot. Fluency 1-5 and causal wording are rated by two people in qualitative_sheet.csv.", ""]
    for (item, question, intent, kind), g in d.groupby(["item", "question", "intent", "kind"], sort=False):
        md.append(f"## {item}. {question}\n\n*intent {intent} → {kind}*\n")
        for _, r in g.iterrows():
            md.append(f"- **{r['model']}**: {str(r['answer']).replace(chr(10), ' ')}")
        md.append("")
    open(os.path.join(RES, "qualitative_sheet.md"), "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(providers.models()))
    ap.add_argument("--zero-shot", action="store_true")
    a = ap.parse_args()
    run(a.models.split(","), few_shot=not a.zero_shot)
