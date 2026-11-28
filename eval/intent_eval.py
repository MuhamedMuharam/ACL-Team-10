"""Intent classification evaluation: accuracy and confusion matrix for the rule-based and the embedding classifier.

Run:  .venv/bin/python -m eval.intent_eval [--sets intent_labelled,intent_heldout] [--tag v2] [--only rules]
Writes eval/results/intent_<set>_<classifier>_<tag>.txt and .csv (per-question predictions).
"""
import argparse
import os

import pandas as pd

from preprocessing.entities import EntityExtractor
from preprocessing.intent_rules import classify as rule_classify

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = ["driver_performance", "constructor_performance", "head_to_head", "race_facts", "qualifying_grid",
          "pit_stops", "season_history", "driver_profile", "podium_prediction", "out_of_scope"]
ABBR = {"driver_performance": "DP", "constructor_performance": "CP", "head_to_head": "H2H", "race_facts": "RF",
        "qualifying_grid": "QG", "pit_stops": "PS", "season_history": "SH", "driver_profile": "PROF",
        "podium_prediction": "PRED", "out_of_scope": "OOS", "REPHRASE": "ASK"}


def confusion(df):
    cols = LABELS + ["REPHRASE"]
    cm = pd.crosstab(df["intent"], df["pred"].fillna("REPHRASE")).reindex(index=LABELS, columns=cols, fill_value=0)
    cm.index = [ABBR[i] for i in cm.index]
    cm.columns = [ABBR[c] for c in cm.columns]
    return cm


def report(df, title):
    acc = (df["pred"] == df["intent"]).mean()
    asked = df["pred"].isna().mean()
    per = df.assign(ok=df["pred"] == df["intent"]).groupby("intent")["ok"].mean().reindex(LABELS)
    lines = [title, f"n = {len(df)} | accuracy = {acc:.3f} | asked to rephrase = {asked:.3f}", "",
             "confusion matrix (rows = true intent, columns = predicted; ASK = asked the user to rephrase)",
             confusion(df).to_string(), "", "per-intent accuracy", per.round(3).to_string(), "",
             "errors:"] + [f"  [{r.intent} -> {r.pred}] {r.question}" for r in df[df["pred"] != df["intent"]].itertuples()]
    return "\n".join(lines), acc


def run(sets, tag, only=None):
    x = EntityExtractor()
    out_dir = os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)
    clfs = {}
    if only in (None, "rules"):
        clfs["rules"] = lambda q: rule_classify(q, x.extract(q))["intent"]
    if only in (None, "embedding"):
        from preprocessing.intent_embed import EmbeddingIntentClassifier
        emb = EmbeddingIntentClassifier()
        clfs["embedding"] = lambda q: emb.classify(q, x.extract(q))["intent"]
    if only in (None, "hybrid"):
        from preprocessing.intent import IntentClassifier
        hyb = IntentClassifier(x, "hybrid", embedder=emb if only is None else None)
        clfs["hybrid (deployed)"] = lambda q: hyb.classify(q, x.extract(q))["intent"]
    summary = []
    for s in sets:
        df = pd.read_csv(os.path.join(HERE, "testsets", f"{s}.csv"))
        for name, f in clfs.items():
            d = df.assign(pred=[f(q) for q in df["question"]])
            text, acc = report(d, f"{name} classifier on {s} ({tag})")
            print(text, "\n")
            fn = name.split()[0]
            open(os.path.join(out_dir, f"intent_{s}_{fn}_{tag}.txt"), "w", encoding="utf-8").write(text + "\n")
            d.to_csv(os.path.join(out_dir, f"intent_{s}_{fn}_{tag}.csv"), index=False)
            summary.append({"set": s, "classifier": name, "tag": tag, "n": len(d), "accuracy": round(acc, 3),
                            "asked_to_rephrase": round(d["pred"].isna().mean(), 3)})
    print(pd.DataFrame(summary).to_string(index=False))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="intent_labelled")
    ap.add_argument("--tag", default="current")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    run(a.sets.split(","), a.tag, a.only)
