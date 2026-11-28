"""Error analysis by stage: intent -> entity -> query -> generation.

Sources (all produced by the other eval scripts, or recomputed here without any LLM call):
  intent / entity / query : the 50-question held-out intent set replayed through the deployed pipeline
                            (no gold parameters there, so a stage error is the FIRST stage that went wrong),
                            plus the routing stage errors of the QA items (qa_<tag>_pipeline.json)
  generation              : qa_<tag>_turns.jsonl  (answers with missing gold facts, extra numbers/names,
                            false "no data" on answerable items, missed refusals on the insufficient probes)

Run:  .venv/bin/python -m eval.error_analysis --tag run1
Writes eval/results/error_analysis_<tag>.txt
"""
import argparse
import json
import os
from collections import Counter

import pandas as pd

from app.pipeline import Assistant
from preprocessing.session import Session
from retrieval.kg import KG

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def pipeline_stage(gold_intent, t):
    """First stage that went wrong for one held-out question (None = answered / refused as it should)."""
    k = t["kind"]
    if gold_intent == "out_of_scope":
        return None if k == "refuse" else "intent"
    if k == "refuse" or (t.get("intent") and t["intent"] != gold_intent):
        return "intent"
    if k == "clarify":
        return "entity"
    if k == "no_data":
        return "query" if t.get("template") else "entity"
    return None


def run(tag):
    out = []
    a = Assistant(KG(), log_path=None)
    h = pd.read_csv(os.path.join(HERE, "testsets", "intent_heldout.csv"))
    rows = []
    for _, q in h.iterrows():
        t = a.handle(Session(), q["question"], models=None)
        rows.append({"question": q["question"], "gold": q["intent"], "got": t.get("intent"), "kind": t["kind"],
                     "stage": pipeline_stage(q["intent"], t), "text": t["text"][:110]})
    d = pd.DataFrame(rows)
    out += [f"Error analysis ({tag})", "", "1. Held-out intent set (50 questions) through the deployed pipeline",
            f"   first failing stage: {json.dumps(d['stage'].value_counts().to_dict())}  (ok: {d['stage'].isna().sum()}/50)", ""]
    for stage in ("intent", "entity", "query"):
        for _, r in d[d["stage"] == stage].iterrows():
            out.append(f"   [{stage}] {r['question']}  (gold {r['gold']}, got {r['got']} / {r['kind']}): {r['text']}")
    out.append("")

    p = os.path.join(RES, f"qa_{tag}_pipeline.json")
    if os.path.exists(p):
        recs = json.load(open(p, encoding="utf-8"))
        st = Counter()
        for r in recs:
            from eval.qa_eval import stage_of
            st[stage_of(r)] += 1
        out += [f"2. QA items ({len(recs)}) routing", f"   stage errors: {json.dumps({str(k): v for k, v in st.items()})}", ""]

    p = os.path.join(RES, f"qa_{tag}_turns.jsonl")
    if os.path.exists(p):
        g = pd.DataFrame(map(json.loads, open(p, encoding="utf-8")))
        qa = g[(g["type"] != "insufficient") & g["error"].isna()].copy()
        qa["missing_fact"] = qa["correctness"].fillna(1) < 1
        qa["unfaithful"] = qa["faithful"] == False                                  # noqa: E712
        qa["false_refusal"] = qa["says_insufficient"]
        pr = g[(g["type"] == "insufficient") & g["error"].isna()]
        tab = qa.groupby(["style", "model"]).agg(answers=("id", "size"), missing_fact=("missing_fact", "sum"),
                                                 unfaithful=("unfaithful", "sum"), false_refusal=("false_refusal", "sum"))
        tab["missed_insufficient"] = pr.groupby(["style", "model"])["says_insufficient"].apply(lambda x: (~x.astype(bool)).sum())
        out += ["3. Generation stage (pipeline rows were right; the LLM answer was not)", tab.to_string(), ""]
        kinds = Counter()
        for _, r in qa[qa["unfaithful"]].iterrows():
            kinds["extra number"] += bool(r["extra_numbers"])
            kinds["extra name"] += bool(r["extra_names"])
        out += [f"   unfaithful answers by cause: {dict(kinds)}", "", "   examples (first 12):"]
        bad = qa[qa["missing_fact"] | qa["unfaithful"] | qa["false_refusal"]]
        for _, r in bad.head(12).iterrows():
            why = []
            if r["missing_fact"]: why.append(f"missing facts (correctness {r['correctness']:.2f})")
            if r["unfaithful"]: why.append(f"extra {r['extra_numbers'] or ''}{r['extra_names'] or ''}")
            if r["false_refusal"]: why.append("said no data")
            out.append(f"   - {r['style']}/{r['model']} {r['id']}: {'; '.join(why)} :: {str(r['answer'])[:160]!r}")
    text = "\n".join(out)
    open(os.path.join(RES, f"error_analysis_{tag}.txt"), "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run1")
    run(ap.parse_args().tag)
