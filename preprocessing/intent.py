"""The deployed intent classifier: rules first, embedding similarity as the fallback.

Why (eval/results/intent_*_final.txt): on the held-out set, written after the rules were frozen (five questions
later reworded so they do not resemble the classifier examples), the rules alone and the embedding classifier
alone both reach 0.820. The rules' misses are mostly "no cue" (they ask), the embedding's misses are mostly
confident wrong routes. Rules first + embedding only when no rule pattern fires reaches 0.860 held-out and 0.983
on the labelled set. (0.880 held-out after the v7 rule fix, intent_*_v7.txt; not a fair score, since that fix
came after seeing the failure.) Out of scope still comes only from the explicit rule, never from similarity.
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
