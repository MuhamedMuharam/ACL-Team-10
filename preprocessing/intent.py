"""The deployed intent classifier: rules first, embedding similarity as the fallback.

Why (eval/results/intent_*_final.txt): on the held-out set, written after the rules were frozen (five questions
later reworded so they do not resemble the classifier examples), the rules alone and the embedding classifier
alone both reach 0.820. The rules' misses are mostly "no cue" (they ask), the embedding's misses are mostly
confident wrong routes. Rules first + embedding only when no rule pattern fires reaches 0.860 held-out and 0.983
on the labelled set. (Held-out 0.880 after the v7 rule fix and 1.000 after v8, intent_*_v7/v8.txt; not fair
scores, since those fixes came after seeing the failures. A fresh set of 20 scores 1.000 before and after v8.) Out of scope still comes only from the explicit rule, never from similarity.
"""
from preprocessing.intent_rules import classify as rule_classify


class IntentClassifier:
    def __init__(self, extractor, mode="hybrid", embedder=None):
        self.mode = mode
        self.emb = None
        if mode in ("hybrid", "embedding"):
            from preprocessing.intent_embed import EmbeddingIntentClassifier
            self.emb = embedder or EmbeddingIntentClassifier(extractor=extractor)

    def classify(self, text, ents):
        r = rule_classify(text, ents)
        if self.mode == "rules":
            return {"intent": r["intent"], "method": "rules", "rules": r}
        if self.mode == "embedding":
            e = self.emb.classify(text, ents)
            return {"intent": e["intent"], "method": "embedding", "embedding": e, "reason": e["reason"]}
        if r["intent"] is not None:
            return {"intent": r["intent"], "method": "rules", "rules": r}
        e = self.emb.classify(text, ents)
        return {"intent": e["intent"], "method": "embedding", "rules": r, "embedding": e, "reason": e["reason"]}
