"""Session entity cache and follow-up handling.

The cache holds the last identified slots: intent, driver, driver2, constructor, circuit, race_name, raceId,
yearFrom, yearTo. A new message replaces ONLY the slots it names:
  "And in 2020?"                          -> years replaced, driver/team kept
  "What about Norris?"                    -> driver replaced, season kept
  "2021?" / "How many points did he score in 2019?"  -> cached driver reused
  an out-of-domain question               -> cache left untouched
A message with no intent cue keeps the cached intent (follow-up).
"""
import copy
import re

SLOTS = ["intent", "driver", "driver2", "constructor", "circuit", "race_name", "raceId", "yearFrom", "yearTo"]
FOLLOWUP = re.compile(r"^\s*(and|what about|how about|same (for|but)|now|then|also|ok|okay|what if)\b|^\s*(19|20)\d{2}\s*\??\s*$", re.I)


class Session:
    def __init__(self):
        self.cache = {s: None for s in SLOTS}
        self.pending = None            # clarification waiting for an answer: {"kind", "message", "mention", "candidates"}
        self.history = []              # chat turns for the UI

    def snapshot(self):
        return copy.deepcopy(self.cache)

    def merge(self, ents, intent, is_followup):
        """New slot values = cache, with only the slots this message names replaced. Returns (slots, replaced)."""
        s = dict(self.cache)
        replaced = []
        if ents.drivers:
            if intent == "head_to_head" and len(ents.drivers) == 1 and s.get("driver") and s.get("driver2") and is_followup:
                s["driver2"] = ents.drivers[0]; replaced.append("driver2")          # "what about Sainz?" in a h2h
            else:
                s["driver"] = ents.drivers[0]; replaced.append("driver")
                if len(ents.drivers) > 1:
                    s["driver2"] = ents.drivers[1]; replaced.append("driver2")
                elif intent == "head_to_head" and not is_followup:
                    s["driver2"] = None
        if ents.constructor is not None:
            s["constructor"] = ents.constructor; replaced.append("constructor")
        if ents.circuit is not None:
            s["circuit"] = ents.circuit; replaced.append("circuit")
            if not ents.race_name:
                s["race_name"] = None; s["raceId"] = None
        if ents.race_name:
            s["race_name"] = ents.race_name; replaced.append("race")
            if ents.circuit is None:
                s["circuit"] = None
        if ents.year_from is not None:
            s["yearFrom"], s["yearTo"] = ents.year_from, ents.year_to; replaced.append("years")
        # a new (non follow-up) question that names a driver/team but no race does not inherit the cached race
        if not is_followup and ({"driver", "constructor"} & set(replaced)) and not ({"race", "circuit"} & set(replaced)):
            s["circuit"] = None; s["race_name"] = None; s["raceId"] = None
        # a new driver/team in a new (non follow-up) question about a different intent drops stale scope
        if not is_followup and intent != self.cache.get("intent") and intent is not None:
            for k in ["yearFrom", "yearTo"]:
                if "years" not in replaced:
                    s[k] = None
            if "circuit" not in replaced and "race" not in replaced:
                s["circuit"] = None; s["race_name"] = None; s["raceId"] = None
            if intent != "head_to_head" and "driver2" not in replaced:
                s["driver2"] = None
            # a new head-to-head question does not inherit a cached team either ("Ferrari at Monza" -> "Norris vs Piastri
            # at Monza" must not look for them at Ferrari); the template already keeps only races in the same team
            if intent != "constructor_performance" and "constructor" not in replaced:
                s["constructor"] = None
        s["intent"] = intent
        return s, replaced

    def commit(self, slots):
        for k in SLOTS:
            self.cache[k] = slots.get(k)


def is_followup(text, ents, intent_found, cache):
    """A follow-up: the cache has an intent and the message has no intent cue of its own, or starts like one."""
    if cache.get("intent") in (None, "out_of_scope"):
        return False
    if FOLLOWUP.search(text):
        return True
    if ents.pronoun and not ents.drivers and ents.constructor is None and (cache.get("driver") or cache.get("constructor") is not None):
        return True                                    # "how many poles did he get?", "how reliable were they?" (the cached subject)
    if intent_found is None and (ents.named_slots() or ents.pronoun or ents.ambiguous):
        return True
    return False
