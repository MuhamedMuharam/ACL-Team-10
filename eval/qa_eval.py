"""QA evaluation: pipeline routing + LLM comparison (zero-shot vs few-shot) on eval/testsets/qa_items.json.

For every item:
  1. the conversation is replayed through the pipeline (app/pipeline.py) -> intent, template, params, rows;
  2. the CORRECT template is run with the gold params -> gold rows; gold facts = item fields of those rows;
  3. every model answers from the PIPELINE's rows with the same prompt (zero-shot and few-shot);
  4. metrics: answer correctness, faithfulness, out-of-scope refusal, insufficient-context refusal, latency, tokens.
Also 3 "insufficient context" probes: real rows that do not answer the question; the model should say so.

Run:  .venv/bin/python -m eval.qa_eval --tag run1 [--models a,b] [--styles zero,few] [--no-llm]
Writes eval/results/qa_<tag>_turns.jsonl (one line per item x model x style), qa_<tag>_summary.txt
"""
import argparse
import functools
import json
import os
import time

import pandas as pd

from app.pipeline import Assistant
from eval import metrics as M
from llm import providers
from llm.prompts import build_answer_prompt
from preprocessing.session import Session
from retrieval.kg import KG
from retrieval.templates import T, defaults

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

PROBES = [  # (question, template, params): real rows that do NOT contain the answer
    ("How many laps did Lewis Hamilton lead at Silverstone in 2020?", "driver_at_circuit", {"driverId": 1, "circuitId": 9, "yearFrom": 2020}),
    ("What was Max Verstappen's fastest lap time at the 2023 Belgian Grand Prix?", "race_podium", {"raceId": 1110}),
    ("How much prize money did Red Bull earn in 2023?", "constructor_summary", {"constructorId": 9, "yearFrom": 2023}),
    # added after run1 (3 probes were too few to compare prompts), written before the prompt change:
    ("What was Charles Leclerc's top speed at the 2022 Monaco Grand Prix?", "race_podium", {"raceId": 1080}),
    ("How many overtakes did Fernando Alonso make in 2023?", "driver_summary", {"driverId": 4, "yearFrom": 2023}),
    ("How many spectators attended races at Silverstone in 2019?", "circuit_races", {"circuitId": 9, "yearFrom": 2019}),
    ("Which tyre compound did Lewis Hamilton use most in 2021?", "driver_pit_summary", {"driverId": 1, "yearFrom": 2021}),
    ("How many driver of the day awards did Lando Norris win in 2024?", "driver_summary", {"driverId": 846, "yearFrom": 2024}),
    # added after run3 (8 probes: one wrong refusal moved the rate by 0.125), run only with the deployed prompt:
    ("What is the seating capacity of Silverstone?", "circuit_info", {"circuitId": 9}),
    ("How much did Mercedes spend on their 2021 car?", "constructor_summary", {"constructorId": 131, "yearFrom": 2021}),
    ("What was Max Verstappen's salary in 2022?", "driver_summary", {"driverId": 830, "yearFrom": 2022}),
    ("How many engines did Ferrari use in 2019?", "constructor_reliability", {"constructorId": 6, "yearFrom": 2019}),
    ("What was the weather at the 2023 Belgian Grand Prix?", "race_podium", {"raceId": 1110}),
    ("Who was Lewis Hamilton's race engineer in 2020?", "driver_summary", {"driverId": 1, "yearFrom": 2020}),
    ("What is the lap record at Monaco?", "circuit_winners", {"circuitId": 6}),
    ("How many penalty points did Max Verstappen get in 2022?", "driver_summary", {"driverId": 830, "yearFrom": 2022}),
    ("What was Lando Norris's best Q1 lap time in 2024?", "driver_qualifying", {"driverId": 846, "yearFrom": 2024}),
    ("How many practice laps did Lewis Hamilton do at Spa in 2021?", "driver_at_circuit", {"driverId": 1, "circuitId": 13, "yearFrom": 2021}),
    ("How many fans voted for Charles Leclerc as driver of the day in 2022?", "driver_summary", {"driverId": 844, "yearFrom": 2022}),
    ("How many retirements did Ferrari have because of engine failures in 2019?", "constructor_reliability", {"constructorId": 6, "yearFrom": 2019}),
]


def gazetteer(x):
    names = set()
    for n in x.driver_name.values():
        names.add(M._n(n))
    for n in x.constructor_name.values():
        names.add(M._n(n))
    return names


def pipeline_pass(a, items, kg):
    out = []
    for it in items:
        s = Session()
        turns = [a.handle(s, m, models=None) for m in it["turns"]]
        last = turns[-1]
        g = it["gold"]
        gold_rows = []
        if g and g.get("template"):
            gold_rows, _, _ = kg.run(T[g["template"]].cypher, defaults(g["params"]))
        rec = {"id": it["id"], "type": it["type"], "question": it["turns"][-1], "turns": it["turns"],
               "kind": last["kind"], "intent": last.get("intent"), "template": last.get("template"),
               "params": last.get("params"), "rows": last.get("rows", []), "scope": last.get("scope", ""),
               "entities": last.get("prompt_entities", last.get("entities", {})),     # same entities as the app's prompt
               "text": last["text"], "llm_question": last.get("llm_question"), "gold": g, "gold_rows": gold_rows,
               "clarify_turns": sum(t["kind"] == "clarify" for t in turns[:-1])}
        # stage checks
        if it["type"] == "out_of_scope":
            rec["route_ok"] = last["kind"] == "refuse"
        elif it["type"] == "prediction":
            rec["prediction_request"] = last.get("prediction_request")
            rec["route_ok"] = prediction_ok(last, g, kg)
        elif it["type"] == "empty":
            rec["route_ok"] = last["kind"] == "no_data"
        else:
            gp = defaults(g["params"])
            rec["intent_ok"] = last.get("template") is not None and T[last["template"]].intent == T[g["template"]].intent
            rec["template_ok"] = last.get("template") == g["template"]
            rec["params_ok"] = rec["template_ok"] and all(last["params"].get(k) == v for k, v in gp.items())
            rec["route_ok"] = rec["params_ok"] and last["kind"] == "answer"
        out.append(rec)
    return out


@functools.lru_cache(maxsize=1)
def prediction_service(kg):
    """Built once per run: it loads the M1 feature tables and the model."""
    from prediction.explainer import PredictionService
    return PredictionService(kg=kg)


def prediction_ok(turn, gold, kg):
    """A prediction item passes when the prediction view opens with the gold driver, race and clues read from the
    message, and the pre-race inputs the view computes match gold["inputs"]; or, with gold["missing"], when the
    assistant asks that question."""
    req = turn.get("prediction_request") or {}
    if "missing" in gold:
        return turn["kind"] == "clarify" and req.get("missing", "").startswith(gold["missing"])
    if turn["kind"] != "predict" or (req.get("driverId"), req.get("raceId"), req.get("given")) != (gold["driverId"], gold["raceId"], gold["given"]):
        return False
    if gold.get("inputs"):
        computed = prediction_service(kg).info(gold["driverId"], gold["raceId"])["defaults"]
        return all(computed.get(k) == v for k, v in gold["inputs"].items())
    return True


def stage_of(rec):
    if rec["type"] in ("out_of_scope", "empty"):
        return None if rec["route_ok"] else ("intent" if rec["type"] == "out_of_scope" else "query")
    if rec["type"] == "prediction":
        return None if rec["route_ok"] else ("intent" if rec["intent"] != "podium_prediction" else "entity")
    if rec["kind"] == "clarify":
        return "entity"
    if not rec.get("intent_ok"):
        return "intent"
    if not rec.get("template_ok"):
        return "query"
    if not rec.get("params_ok"):
        return "entity"
    return None


def run(tag, models, styles, no_llm=False, ids=None, probes_only=False):
    os.makedirs(RES, exist_ok=True)
    kg = KG()
    a = Assistant(kg, log_path=None)
    items = json.load(open(os.path.join(HERE, "testsets", "qa_items.json"), encoding="utf-8"))
    recs = pipeline_pass(a, items, kg)
    gaz = gazetteer(a.x)
    route = pd.DataFrame([{"id": r["id"], "type": r["type"], "kind": r["kind"], "template": r["template"],
                           "route_ok": r["route_ok"], "stage_error": stage_of(r)} for r in recs])
    print(route.to_string(index=False))
    lines = [f"QA evaluation {tag}: {len(recs)} items", "", "pipeline routing (same for every model)",
             route.groupby("type")["route_ok"].agg(["sum", "count"]).to_string(), "",
             f"routing accuracy: {route['route_ok'].mean():.3f}",
             f"out-of-scope refusal (pipeline): {route[route.type == 'out_of_scope']['route_ok'].mean():.3f}",
             f"empty-result handling: {route[route.type == 'empty']['route_ok'].mean():.3f}",
             f"prediction requests: {route[route.type == 'prediction']['route_ok'].mean():.3f}",
             "stage errors: " + json.dumps(route["stage_error"].value_counts().to_dict())]
    json.dump(recs, open(os.path.join(RES, f"qa_{tag}_pipeline.json"), "w", encoding="utf-8"), default=str, indent=1)
    if no_llm:
        open(os.path.join(RES, f"qa_{tag}_summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
        print("\n".join(lines))
        return
    path = os.path.join(RES, f"qa_{tag}_turns.jsonl")
    done = set()
    if os.path.exists(path):
        done = {(d["id"], d["model"], d["style"]) for d in map(json.loads, open(path, encoding="utf-8"))}
    f = open(path, "a", encoding="utf-8")
    answerable = [r for r in recs if r["kind"] == "answer"]
    probes = []
    for q, tpl, p in PROBES:
        rows, _, _ = kg.run(T[tpl].cypher, defaults(p))
        probes.append({"id": f"probe:{q[:30]}", "type": "insufficient", "question": q, "rows": rows, "scope": T[tpl].scope,
                       "intent": T[tpl].intent, "entities": {}, "gold": None, "gold_rows": []})
    for style in styles:
        for mdl in models:
            for r in [x for x in (probes if probes_only else answerable + probes) if not ids or x["id"] in ids]:
                key = (r["id"], mdl, style)
                if key in done:
                    continue
                prompt = build_answer_prompt(r.get("llm_question") or r["question"], r["intent"], r["entities"], r["rows"], r["scope"], few_shot=(style == "few"))
                ans = providers.call(mdl, prompt, rate_limit_retries=8, wait_s=8)
                text = ans["text"] or ""
                g = r["gold"]
                facts = M.gold_facts(r["gold_rows"], g["fields"], g["rows"]) if g and g.get("fields") else []
                ok, en, nn = M.faithful(text, r["rows"], r["question"], r["scope"], gaz, extra=[json.dumps(r["entities"])])
                d = {"id": r["id"], "type": r["type"], "model": mdl, "style": style, "question": r["question"],
                     "answer": text, "error": ans["error"], "detail": ans.get("detail"), "latency_ms": ans["latency_ms"],
                     "input_tokens": ans["input_tokens"], "output_tokens": ans["output_tokens"],
                     "correctness": M.correctness(text, facts) if facts and not ans["error"] else None,
                     "facts": facts, "faithful": ok if not ans["error"] else None, "extra_numbers": en, "extra_names": nn,
                     "says_insufficient": M.says_insufficient(text), "route_ok": r.get("route_ok")}
                f.write(json.dumps(d, default=str) + "\n"); f.flush()
                print(f"{style:4} {mdl:22} {r['id']:28} corr={d['correctness']} faithful={d['faithful']} {ans['latency_ms']}ms {ans['error'] or ''}")
    f.close()
    summarize(tag, lines)


def rescore(tag):
    """Recompute correctness / faithfulness / refusal of the saved answers with the current metrics (no LLM call)."""
    kg = KG()
    from preprocessing.entities import EntityExtractor
    gaz = gazetteer(EntityExtractor())
    recs = {r["id"]: r for r in json.load(open(os.path.join(RES, f"qa_{tag}_pipeline.json"), encoding="utf-8"))}
    for q, tpl, p in PROBES:
        rows, _, _ = kg.run(T[tpl].cypher, defaults(p))
        recs[f"probe:{q[:30]}"] = {"rows": rows, "scope": T[tpl].scope, "question": q, "entities": {}, "gold": None, "gold_rows": []}
    path = os.path.join(RES, f"qa_{tag}_turns.jsonl")
    out = []
    for d in map(json.loads, open(path, encoding="utf-8")):
        r, text = recs[d["id"]], d["answer"] or ""
        g = r["gold"]
        facts = M.gold_facts(r["gold_rows"], g["fields"], g["rows"]) if g and g.get("fields") else []
        ok, en, nn = M.faithful(text, r["rows"], r["question"], r["scope"], gaz, extra=[json.dumps(r["entities"])])
        d.update({"correctness": M.correctness(text, facts) if facts and not d["error"] else None, "facts": facts,
                  "faithful": ok if not d["error"] else None, "extra_numbers": en, "extra_names": nn,
                  "says_insufficient": M.says_insufficient(text)})
        out.append(d)
    with open(path, "w", encoding="utf-8") as f:
        for d in out:
            f.write(json.dumps(d, default=str) + "\n")
    head = open(os.path.join(RES, f"qa_{tag}_summary.txt"), encoding="utf-8").read().split("\n\nLLM comparison")[0].split("\n")
    return summarize(tag, head)


def summarize(tag, lines=None):
    path = os.path.join(RES, f"qa_{tag}_turns.jsonl")
    d = pd.DataFrame(map(json.loads, open(path, encoding="utf-8")))
    qa = d[d["type"] != "insufficient"]
    pr = d[d["type"] == "insufficient"]
    g = qa.groupby(["style", "model"])
    s = pd.DataFrame({
        "answers": g.size(),
        "api_errors": g["error"].apply(lambda x: x.notna().sum()),
        "correctness": g["correctness"].mean().round(3),
        "correctness_routed_ok": qa[qa["route_ok"] == True].groupby(["style", "model"])["correctness"].mean().round(3),
        "faithfulness": g["faithful"].apply(lambda x: x.dropna().astype(float).mean()).round(3),
        "insufficient_refusal": pr.groupby(["style", "model"])["says_insufficient"].mean().round(3),
        "false_refusal": g["says_insufficient"].mean().round(3),
        "mean_latency_ms": g["latency_ms"].mean().round(0),
        "mean_input_tokens": g["input_tokens"].mean().round(0),
        "mean_output_tokens": g["output_tokens"].mean().round(0),
    })
    text = "\n".join((lines or []) + ["", "LLM comparison (same prompts, same retrieved rows)", s.to_string()])
    open(os.path.join(RES, f"qa_{tag}_summary.txt"), "w", encoding="utf-8").write(text + "\n")
    print(text)
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--models", default=",".join(providers.models()))
    ap.add_argument("--styles", default="zero,few")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument("--ids", default="", help="only these item ids (comma-separated)")
    ap.add_argument("--probes-only", action="store_true", help="only the insufficient-context probes")
    a = ap.parse_args()
    if a.rescore:
        rescore(a.tag)
    elif a.summarize:
        summarize(a.tag)
    else:
        run(a.tag, a.models.split(","), a.styles.split(","), a.no_llm, [i for i in a.ids.split(",") if i], a.probes_only)
