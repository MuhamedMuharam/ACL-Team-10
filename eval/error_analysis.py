"""Error analysis by the five error stages: intent, entities, query, the model misread the facts, the model
invented something. Each failure counts once, at the first stage that went wrong. No model calls: it reads saved
results and replays the held-out intent set through the deployed pipeline (Neo4j, rules only).

Sources:
  QA set       qa_<tag>_pipeline.json (routing, one record per question; a later tag replaces an earlier one)
               qa_<tag>_turns.jsonl   (model answers: facts left out, "no data" over rows that answer it,
                                       numbers or names not in the rows, insufficient-context probes answered)
  rating sheet qualitative_sheet.csv  (160 rows: 40 held-out questions x 4 models, made before the template fixes)
  held-out     intent_heldout.csv     (50 questions through the deployed pipeline; no gold parameters, so only
                                       intent, entities and query)

Run:  .venv/bin/python -m eval.error_analysis [--tags run5,run6]
Writes eval/results/error_analysis_stages.txt
"""
import argparse
import json
import os

import pandas as pd

from eval.qa_eval import stage_of

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
STAGES = ("intent", "entities", "query", "misread", "invented")
STAGE_NAMES = {"intent": "intent", "entities": "entities", "query": "query (template or parameters)",
               "misread": "the model misread the facts", "invented": "the model invented something"}
EXAMPLES = 2
REFUSAL = "the knowledge graph does not have the data"   # the refusal sentence the answer prompt prescribes (llm/prompts.py)

QUERY_ITEMS = {  # rating-sheet items whose template rows cannot hold the fact asked for (read by hand)
    21: "race_fastest_stops lists the fastest stops only, not the slowest",
    22: "race_fastest_stops rows did not name the constructor",
    27: "season_points_table cannot give the size of the field",
    30: "driver_profile rows held no debut, so no age at debut",
}

READ_BY_HAND = {  # rating-sheet rows checked against their rows, where the automatic flags are wrong or miss
    (1, "allam-2-7b"): ("misread", "says 1 win; the rows say 3 (rater 2's note)"),
    (24, "allam-2-7b"): ("misread", "gives the 23008.0 ms average as 2,300.8 ms"),
    (24, "openai/gpt-oss-20b"): (None, "false flag: '23 008.0' is 23008.0 with a thin-space separator"),
    (29, "allam-2-7b"): (None, "false flag: 'October 5' is the 1992-10-05 in the rows"),
}


def sheet_stage(row):
    """Stage of one rating-sheet row (qualitative_sheet.csv): None when nothing went wrong."""
    if int(row["item"]) in QUERY_ITEMS:
        return "query"
    if (int(row["item"]), row["model"]) in READ_BY_HAND:
        return READ_BY_HAND[int(row["item"]), row["model"]][0]
    if row["kind"] == "answer" and str(row["answer"]).strip().lower().startswith(REFUSAL):
        return "misread"
    return "invented" if row["auto_faithful"] is False else None


def turn_stage(t):
    """Language-model stage of one saved answer (qa_<tag>_turns.jsonl): None when it is right."""
    if t["type"] == "insufficient":
        return None if t["says_insufficient"] else "invented"
    if t["says_insufficient"] or (t["correctness"] if t["correctness"] is not None else 1) < 1:
        return "misread"
    return None if t["faithful"] else "invented"


def pipeline_stage(gold_intent, t):
    """First stage that went wrong for one held-out question (None = answered / refused as it should)."""
    k = t["kind"]
    if gold_intent == "out_of_scope":
        return None if k == "refuse" else "intent"
    if k == "refuse" or (t.get("intent") and t["intent"] != gold_intent):
        return "intent"
    if k == "clarify":
        return "entities"
    if k == "no_data":
        return "query" if t.get("template") else "entities"
    return None


def load_saved(tags):
    """(QA routing records, model answers, rating-sheet rows) from the saved result files."""
    recs = {}
    turns = []
    for tag in tags:
        for r in json.load(open(os.path.join(RES, f"qa_{tag}_pipeline.json"), encoding="utf-8")):
            recs[r["id"]] = {**r, "tag": tag}
        with open(os.path.join(RES, f"qa_{tag}_turns.jsonl"), encoding="utf-8") as f:
            turns += [{**t, "tag": tag} for t in map(json.loads, f) if not t["error"]]
    sheet = pd.read_csv(os.path.join(RES, "qualitative_sheet.csv"))
    sheet = sheet.astype(object).where(sheet.notna(), None).to_dict("records")
    return list(recs.values()), turns, sheet


def _short(text, n=110):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n - 1] + "…"


def _model(m):
    return m.split("/")[-1]


def stage_report(recs, turns, sheet, heldout=None):
    """One row per error stage: counts per source (None = the source cannot show that stage) and up to
    EXAMPLES examples, QA set first, one per question."""
    out = []
    for stage in STAGES:
        ex, seen = [], set()

        def add(key, text):
            if key not in seen and len(ex) < EXAMPLES:
                seen.add(key)
                ex.append(text)

        if stage in ("intent", "entities", "query"):
            bad = [r for r in recs if {"entity": "entities"}.get(stage_of(r), stage_of(r)) == stage]
            qa = len(bad)
            for r in bad:
                add(r["id"], f"{r['tag']} {r['id']}: \"{_short(r['question'])}\" -> {r['kind']} {r['template'] or ''}")
        else:
            bad = [t for t in turns if turn_stage(t) == stage]
            qa = len(bad)
            for t in bad:
                add(t["id"], f"{t['tag']} {_model(t['model'])} {t['id']}: \"{_short(t['question'])}\" -> \"{_short(t['answer'])}\"")
        h = None
        if heldout is not None:
            hb = [q for q in heldout if q["stage"] == stage]
            h = len(hb)
            for q in hb:
                add(q["question"], f"held-out: \"{_short(q['question'])}\" (gold {q['gold']}, got {q['got']} / {q['kind']})")
        sh = None
        if stage in ("query", "misread", "invented"):
            sb = [r for r in sheet if sheet_stage(r) == stage]
            items = sorted({int(r["item"]) for r in sb})
            sh = len(items) if stage == "query" else len(sb)
            for r in sb:
                i = int(r["item"])
                if stage == "query":
                    add(i, f"sheet item {i}: \"{_short(r['question'])}\" ({QUERY_ITEMS[i]})")
                else:
                    add(i, f"sheet item {i} {_model(r['model'])}: \"{_short(r['question'])}\" -> \"{_short(r['answer'])}\"")
        out.append({"stage": stage, "qa": qa, "sheet": sh, "heldout": h, "examples": ex})
    return out


def format_report(rows, tags, recs, turns, sheet, heldout=None):
    models = sorted({_model(t["model"]) for t in turns})
    lines = ["Error analysis by stage (no model calls; each failure counted once, at the first stage that went wrong)", "",
             f"QA set ({'+'.join(tags)}): {len(recs)} questions routed; {len(turns)} model answers ({', '.join(models)}),"
             " insufficient-context probes included",
             f"rating sheet: {len(sheet)} rows ({len({r['item'] for r in sheet})} held-out questions x"
             f" {len({r['model'] for r in sheet})} models), answered before the template fixes; query counts questions,"
             " the model stages count answers",
             f"held-out replay: {len(heldout)} questions through the deployed pipeline" if heldout is not None
             else "held-out replay: not run", "",
             f"{'stage':32} {'QA set':>7} {'sheet':>6} {'held-out':>9}"]
    for r in rows:
        cells = ["-" if v is None else str(v) for v in (r["qa"], r["sheet"], r["heldout"])]
        lines.append(f"{STAGE_NAMES[r['stage']]:32} {cells[0]:>7} {cells[1]:>6} {cells[2]:>9}")
    lines.append("")
    for r in rows:
        lines.append(f"{STAGE_NAMES[r['stage']]}:")
        lines += [f"  - {e}" for e in r["examples"]] or ["  (none)"]
    lines += ["", "rating-sheet items whose rows cannot hold the fact (query):"]
    lines += [f"  {i}: {why}" for i, why in QUERY_ITEMS.items()]
    lines += ["", "rating-sheet rows read by hand (the automatic flag is wrong or misses):"]
    lines += [f"  {i} {_model(m)}: {stage or 'right'}, {why}" for (i, m), (stage, why) in READ_BY_HAND.items()]
    return "\n".join(lines) + "\n"


def heldout_replay():
    from app.pipeline import Assistant
    from preprocessing.session import Session
    from retrieval.kg import KG
    a = Assistant(KG(), log_path=None)
    h = pd.read_csv(os.path.join(HERE, "testsets", "intent_heldout.csv"))
    out = []
    for _, q in h.iterrows():
        t = a.handle(Session(), q["question"], models=None)
        out.append({"question": q["question"], "gold": q["intent"], "got": t.get("intent"), "kind": t["kind"],
                    "stage": pipeline_stage(q["intent"], t)})
    return out


def run(tags):
    recs, turns, sheet = load_saved(tags)
    heldout = heldout_replay()
    text = format_report(stage_report(recs, turns, sheet, heldout), tags, recs, turns, sheet, heldout)
    with open(os.path.join(RES, "error_analysis_stages.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="run5,run6")
    run(ap.parse_args().tags.split(","))
