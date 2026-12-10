"""Embedding-similarity intent classifier.

Model: BAAI/bge-small-en-v1.5 (sentence-transformers). Small (33M parameters, 384-dim), fast on CPU, and
strong on short-sentence similarity benchmarks (MTEB) for its size, which suits one-line chat questions.

  0. Entity mentions are replaced by placeholders first (EntityExtractor.mask: DRIVER, TEAM, CIRCUIT, RACE,
     YEAR), so the similarity reflects what is asked, not who it is about. Without masking, leave-one-out
     accuracy on the examples was 0.333 at the thresholds chosen for it by the same rule, vs 0.678 with masking
     (eval/results/embedding_thresholds_loo_nomask.txt and embedding_thresholds_loo.txt).
  1. The example phrasings of each in-domain intent (intent_examples.py) are embedded once (normalised).
  2. A message is embedded and compared by cosine similarity; an intent's score = mean of its top-3 example
     similarities (more stable than a single nearest example).
  3. Decision:
       best < MIN_SCORE                      -> ask the user to rephrase (intent None, reason "low")
       best - second < MARGIN                -> ask the user to rephrase (reason "margin")
       otherwise                             -> best intent
  4. Out of scope is NEVER decided by similarity: there are no out-of-scope examples. A message is out of scope
     only through the explicit out-of-scope rule (intent_rules.OOS patterns / no F1 signal). A low similarity
     alone leads to "please rephrase", not to a refusal.

MIN_SCORE and MARGIN were chosen by leave-one-out over the EXAMPLES only (tune_thresholds()), never on the
evaluation sets.
"""
import re

import numpy as np

from preprocessing.entities import season_outside_coverage
from preprocessing.intent_examples import EXAMPLES
from preprocessing.intent_rules import F1_WORDS, OOS

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MIN_SCORE = 0.72
MARGIN = 0.01
TOP_K = 3


class EmbeddingIntentClassifier:
    def __init__(self, model_name=MODEL_NAME, min_score=MIN_SCORE, margin=MARGIN, extractor=None, mask=True):
        from sentence_transformers import SentenceTransformer
        from preprocessing.entities import EntityExtractor
        self.model = SentenceTransformer(model_name)
        self.x = extractor or EntityExtractor()
        self.prep = self.x.mask if mask else (lambda s: s)
        self.min_score, self.margin = min_score, margin
        self.labels, texts = [], []
        for intent, exs in EXAMPLES.items():
            self.labels += [intent] * len(exs)
            texts += exs
        self.texts = texts
        self.labels = np.array(self.labels)
        # the 90 example phrasings, embedded once at start-up (matrix 90 x 384). normalize_embeddings=True scales every
        # vector to length 1, so a plain dot product between two of them IS their cosine similarity (see scores()).
        self.E = self.model.encode([self.prep(t) for t in texts], normalize_embeddings=True, show_progress_bar=False)

    def scores(self, text, exclude=None):
        """Score of every intent for one message: cosine similarity to each example, top-3 mean per intent."""
        # the message (entities masked first), embedded and normalised to length 1 like the examples
        v = self.model.encode([self.prep(text)], normalize_embeddings=True, show_progress_bar=False)[0]
        # COSINE SIMILARITY: cos(a, b) = a.b / (|a| |b|) and |a| = |b| = 1, so it is the dot product. One matrix
        # product gives the similarity of the message to all 90 examples at once (same values as
        # sklearn.metrics.pairwise.cosine_similarity(self.E, v[None]) from Lab 6, without normalising twice).
        sims = self.E @ v
        if exclude is not None:                      # leave-one-out tuning: an example must not match itself
            sims = sims.copy(); sims[exclude] = -1
        out = {}
        for intent in EXAMPLES:
            # an intent's score = mean of its 3 most similar examples (steadier than the single nearest example)
            s = np.sort(sims[self.labels == intent])[::-1][:TOP_K]
            out[intent] = float(s.mean())
        return out

    def decide(self, sc):
        """Best intent, or None (ask to rephrase) if its score is below MIN_SCORE or within MARGIN of the second."""
        ranked = sorted(sc.items(), key=lambda kv: -kv[1])
        (b, bs), (_, ss) = ranked[0], ranked[1]
        if bs < self.min_score:
            return None, "low"
        if bs - ss < self.margin:
            return None, "margin"
        return b, "ok"

    def classify(self, text, ents=None):
        t = text.lower()
        sc = self.scores(text)
        if season_outside_coverage(t, ents) is not None:
            return {"intent": "out_of_scope", "reason": "season outside coverage", "scores": sc}
        oos_hit = [p for p in OOS if re.search(p, t)]
        has_f1 = bool(re.search(F1_WORDS, t)) or (ents is not None and (ents.drivers or ents.constructor is not None or
                                                                        ents.circuit is not None or ents.race_name or ents.ambiguous))
        intent, reason = self.decide(sc)
        # explicit out-of-scope rule (not similarity): out-of-scope pattern, or no F1 signal at all
        if (oos_hit and intent != "podium_prediction") or (not has_f1 and ents is not None and ents.year_from is None and not ents.pronoun):
            return {"intent": "out_of_scope", "reason": "oos rule", "scores": sc}
        return {"intent": intent, "reason": reason, "scores": sc}


def tune_thresholds(clf, grid_min=(0.66, 0.68, 0.70, 0.72, 0.74, 0.76, 0.78, 0.80),
                    grid_margin=(0.0, 0.005, 0.01, 0.015, 0.02, 0.03)):
    """Leave-one-out on the example phrasings (each example classified with itself removed).
    Rule: the best accuracy among settings with a real margin (>= 0.01), because asking to rephrase is better
    than routing to the wrong template. Returns the chosen setting and the full table."""
    loo = [clf.scores(t, exclude=i) for i, t in enumerate(clf.texts)]
    rows = []
    for m in grid_min:
        for g in grid_margin:
            clf.min_score, clf.margin = m, g
            preds = [clf.decide(s)[0] for s in loo]
            acc = float(np.mean([p == l for p, l in zip(preds, clf.labels)]))
            asked = float(np.mean([p is None for p in preds]))
            rows.append({"min_score": m, "margin": g, "loo_accuracy": round(acc, 3), "loo_asked": round(asked, 3),
                         "loo_wrong": round(1 - acc - asked, 3)})
    best = max((r for r in rows if r["margin"] >= 0.01), key=lambda r: (r["loo_accuracy"], -r["loo_wrong"], r["min_score"]))  # ties: the stricter minimum
    clf.min_score, clf.margin = MIN_SCORE, MARGIN
    return best, rows


if __name__ == "__main__":
    import sys
    c = EmbeddingIntentClassifier(mask="--no-mask" not in sys.argv)
    import os
    import pandas as pd
    best, rows = tune_thresholds(c)
    print("chosen:", best)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval", "results",
                       "embedding_thresholds_loo" + ("" if "--no-mask" not in sys.argv else "_nomask") + ".txt")
    open(out, "w", encoding="utf-8").write(f"leave-one-out over {len(c.texts)} example phrasings, model {MODEL_NAME}, "
                         f"masking={'--no-mask' not in sys.argv}\nchosen: {best}\n\n" + pd.DataFrame(rows).to_string(index=False) + "\n")
