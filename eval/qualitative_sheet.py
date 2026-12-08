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
from app.prediction_slots import reconcile_grid
from eval import metrics as M
from llm import providers
from prediction.explainer import PredictionService, explanation_fidelity
from preprocessing.session import Session
from retrieval.kg import KG

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
PER_INTENT = 4
RUBRIC = '## How to rate (both raters, each on their own)\n\n**Fluency, 1-5** (how it reads, not whether it is correct; correctness is measured automatically):\n\n| score | meaning |\n|---|---|\n| 5 | natural and clear, reads like a person wrote it, answers the question directly |\n| 4 | clear, with a small awkwardness (slightly stiff or a bit long) |\n| 3 | understandable but clumsy (repetitive, list-like, or the answer is buried) |\n| 2 | hard to follow (broken sentences, confusing order) |\n| 1 | unreadable, or not an answer to the question |\n\n**Causal wording, yes/no:** yes if the text says or implies that a feature causes, guarantees or leads to a podium\n(for example "he will finish on the podium because he starts first"); no otherwise. Saying a feature raised or\nlowered the predicted probability is not causal. Quick test: a sentence about the model ("the estimate", "the\nmodel relies on") is no; a sentence about the race itself ("he will", "starting 3rd gives him a better chance of a\npodium") is yes. Only prediction rows can be yes.\n\nRefusal and clarification rows have the same text for every model (no LLM is involved), so give them the same score.\nA refusal (fixed or written by a model) is rated on how it reads, so a clear refusal is not a 1; whether refusing\nwas right is measured by the refusal metrics.\nRater 2 hides the rater-1 columns before starting. Edit the CSV in Google Sheets or Numbers and save it back as CSV\nwith the same name.\n'
RATER_COLS = ("rater1_fluency_1to5", "rater2_fluency_1to5", "rater1_causal_yes_no", "rater2_causal_yes_no", "notes")


def questions():
    h = pd.read_csv(os.path.join(HERE, "testsets", "intent_heldout.csv"))
    return h.groupby("intent", sort=False).head(PER_INTENT).reset_index(drop=True)


def run(models, few_shot=True, force=False):
    os.makedirs(RES, exist_ok=True)
    old = os.path.join(RES, "qualitative_sheet.csv")
    if os.path.exists(old) and not force and pd.read_csv(old)[list(RATER_COLS)].notna().any().any():
        raise SystemExit("qualitative_sheet.csv already has ratings; rerun with --force to start a new, empty sheet")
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
            unknown = [k for k in info["unknown_defaults"] if k not in req.get("given", {})]
            reconcile_grid(vals, req.get("given", {}), unknown, info.get("sprint"))           # same grid rule as the prediction view
            res = svc.run(info, vals, unknown, models=[])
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
    for c in RATER_COLS:
        d[c] = ""
    d.to_csv(os.path.join(RES, "qualitative_sheet.csv"), index=False)
    md = ["# Qualitative sheet", "", f"{len(qs)} questions ({PER_INTENT} per intent, held-out set) x {len(models)} models, "
          f"{'few' if few_shot else 'zero'}-shot. Fluency 1-5 and causal wording are rated by two people in qualitative_sheet.csv.", "", RUBRIC]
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
    ap.add_argument("--force", action="store_true", help="overwrite a sheet that already has ratings")
    a = ap.parse_args()
    run(a.models.split(","), few_shot=not a.zero_shot, force=a.force)
