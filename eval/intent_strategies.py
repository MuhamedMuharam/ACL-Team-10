"""Which way of combining the two intent classifiers is best? Same questions, same predictions, several strategies.

Run after eval/intent_eval.py (it reads the per-question embedding predictions it saved):
    python -m eval.intent_eval --sets intent_labelled,intent_heldout --tag final
    python -m eval.intent_strategies
Thresholds are chosen on the labelled set only; the held-out set is the fair comparison. "WRONG" = routed with
confidence to the wrong intent (worse than asking the user to rephrase). McNemar compares two strategies on the
questions where exactly one of them is right.
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def _none(v):
    """None for 'asked to rephrase' whatever pandas made of it (pandas 3 turns None into NaN in string columns)."""
    return None if v is None or (isinstance(v, float) and v != v) else v
from math import comb
from preprocessing.entities import EntityExtractor
from preprocessing.intent_rules import classify
x = EntityExtractor()

def load(s):
    df = pd.read_csv(os.path.join(HERE, "testsets", f"intent_{s}.csv"))
    emb = pd.read_csv(os.path.join(HERE, "results", f"intent_intent_{s}_embedding_final.csv"))
    assert list(emb.question) == list(df.question), "test set changed since the last intent_eval run: re-run it"
    df["emb"] = pd.Series([_none(v) for v in emb["pred"]], index=df.index, dtype=object)
    r = [classify(q, x.extract(q)) for q in df.question]
    df["rule"] = pd.Series([_none(o["intent"]) for o in r], index=df.index, dtype=object)
    df["rule_score"] = [o["score"] for o in r]
    df["rule_cue"] = [bool(o["matched"]) and o["intent"] not in (None,) for o in r]
    return df

def strategies(df, thr=None):
    R, E = [_none(v) for v in df["rule"]], [_none(v) for v in df["emb"]]
    out = {
      "A rules only": R,
      "B embedding only": E,
      "C rules -> embedding (deployed)": [r if r is not None else e for r, e in zip(R, E)],
      "D embedding -> rules": [e if e is not None else r for r, e in zip(R, E)],
      "E agree, else ask": [r if r == e else (e if r is None else (r if e is None else None)) for r, e in zip(R, E)],
    }
    if thr is not None:
        out[f"F rules if score>={thr}, else embedding (else rules)"] = [
            r if (r is not None and (sc >= thr or r == "out_of_scope")) else (e if e is not None else r)
            for r, e, sc in zip(R, E, df["rule_score"])]
    return out

def score(df, pred):
    pred = pd.Series([_none(v) for v in pred], index=df.index, dtype=object)
    ok = (pred == df.intent); ask = pred.isna()
    return ok.mean(), ask.mean(), (~ok & ~ask).mean(), ok

lab, held = load("labelled"), load("heldout")
# choose F's threshold on the LABELLED set only
best = max([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], key=lambda t: score(lab, strategies(lab, t)[list(strategies(lab, t))[-1]])[0])
print(f"F threshold chosen on the labelled set: {best}\n")
res = {}
for name, d in [("labelled (60, used while writing the rules)", lab), ("held-out (50, fair)", held)]:
    print(name); print(f"  {'strategy':52} {'acc':>6} {'asked':>6} {'WRONG':>6}")
    for k, p in strategies(d, best).items():
        a, s_, w, ok = score(d, p); print(f"  {k:52} {a:6.3f} {s_:6.3f} {w:6.3f}")
        if d is held: res[k] = ok
    print()

def mcnemar(a, b):
    b01 = int((a & ~b).sum()); b10 = int((~a & b).sum()); n = b01 + b10
    p = sum(comb(n, k) for k in range(0, min(b01, b10) + 1)) / 2 ** n * 2 if n else 1.0
    return b01, b10, min(p, 1.0)
C = res["C rules -> embedding (deployed)"]
for k in ["A rules only", "B embedding only", "D embedding -> rules"]:
    b01, b10, p = mcnemar(C, res[k]); print(f"held-out, deployed vs {k}: deployed right/other wrong = {b01}, other right/deployed wrong = {b10}, exact McNemar p = {p:.2f}")
print("\nheld-out errors of the deployed hybrid:")
pc = [_none(v) for v in strategies(held)["C rules -> embedding (deployed)"]]
for q, t, p_, r, e in zip(held.question, held.intent, pc, map(_none, held.rule), map(_none, held.emb)):
    if p_ != t: print(f"  [{t} -> {p_}] rules={r} emb={e} | {q}")
print("\nhow often the hybrid actually uses the embedding (rules had no cue):", f"labelled {sum(_none(v) is None for v in lab.rule)}/60, held-out {sum(_none(v) is None for v in held.rule)}/50")

print("\nG: hybrid, but ASK when a weak rule (score < t) disagrees with the embedding")
def G(d, t):
    return [None if (r not in (None, "out_of_scope") and e is not None and r != e and sc < t) else (r if r is not None else e)
            for r, e, sc in zip(map(_none, d.rule), map(_none, d.emb), d.rule_score)]
for t in [2.0, 2.5, 3.0, 3.5, 4.0, 5.0]:
    la = score(lab, G(lab, t)); he = score(held, G(held, t))
    print(f"  t={t}: labelled acc {la[0]:.3f} asked {la[1]:.3f} wrong {la[2]:.3f} | held-out acc {he[0]:.3f} asked {he[1]:.3f} wrong {he[2]:.3f}")
print("rule scores of the 3 'embedding was right' errors:", [round(s,2) for q,s in zip(held.question, held.rule_score) if q.startswith(("How many classified","How often has Interlagos","Which country does Kevin"))])
