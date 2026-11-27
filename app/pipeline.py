"""One chat turn through the whole pipeline: entities -> intent -> cache/follow-up -> router -> Cypher -> LLM.

Assistant(kg).handle(message, models=[...]) returns a Turn dict that the Streamlit app renders and the logger
writes (logs/turns.jsonl):
  kind: "answer" | "clarify" | "refuse" | "no_data" | "predict"
  message, intent, method, entities, cache (after the turn), template, cypher, params, rows, evidence,
  answers: [{model, text, latency_ms, input_tokens, output_tokens, error}], fallback, prompt
"""
import json
import os
import re
import time
from datetime import datetime

from llm import providers
from llm.fallback import NO_DATA, direct_reading
from llm.prompts import build_answer_prompt
from preprocessing.entities import YEAR_MAX, YEAR_MIN, EntityExtractor
from preprocessing.intent import IntentClassifier
from preprocessing.intent_rules import classify as rule_classify
from preprocessing.session import Session, is_followup
from retrieval.router import route
from retrieval.templates import T

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(REPO, "logs", "turns.jsonl")
REFUSAL = ("I don't have the knowledge to answer that. I can only answer Formula 1 questions that the knowledge graph "
           "covers (results, points, wins, podiums, qualifying, grid, pit stops, standings, circuits, teams, drivers, "
           "1950-2024), or predict a podium finish.")


def log_turn(turn, path=LOG):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(turn, default=str, ensure_ascii=False) + "\n")


class Assistant:
    def __init__(self, kg, extractor=None, classifier=None, mode="hybrid", log_path=LOG):
        self.kg = kg
        self.x = extractor or EntityExtractor()
        self.clf = classifier or IntentClassifier(self.x, mode)
        self.log_path = log_path

    # ------------------------------------------------------------------ helpers
    def entity_view(self, slots):
        x = self.x
        v = {}
        if slots.get("driver"): v["driver"] = x.driver_name[slots["driver"]]
        if slots.get("driver2"): v["driver2"] = x.driver_name[slots["driver2"]]
        if slots.get("constructor") is not None: v["constructor"] = x.constructor_name[slots["constructor"]]
        if slots.get("circuit") is not None: v["circuit"] = x.circuit_name[slots["circuit"]]
        if slots.get("race_name"): v["race"] = slots["race_name"].title()
        if slots.get("raceId") is not None:
            r = x.races[x.races["raceId"] == slots["raceId"]].iloc[0]
            v["race"] = f"{r['year']} {r['name']}"
        if slots.get("yearFrom") is not None:
            v["seasons"] = str(slots["yearFrom"]) if slots["yearFrom"] == slots.get("yearTo") else f"{slots['yearFrom']}-{slots['yearTo']}"
        return v

    def cache_view(self, session):
        return {"intent": session.cache.get("intent"), **self.entity_view(session.cache)}

    def _clarify_ambiguous(self, session, message, m):
        opts = [self.x.describe(m.type, i) for i in m.candidates]
        session.pending = {"kind": "ambiguous", "message": message, "mention": m.text, "type": m.type, "candidates": m.candidates}
        return f"'{m.text.title()}' matches more than one {m.type}: " + ", ".join(opts[:-1]) + f" or {opts[-1]}. Which one do you mean?"

    def _resolve_pending(self, session, reply):
        """Try to read the user's reply as an answer to the pending clarification."""
        p = session.pending
        if p["kind"] != "ambiguous":
            return None
        r = reply.lower().strip()
        names = {i: self.x.describe(p["type"], i).lower() for i in p["candidates"]}
        m = re.fullmatch(r"\s*(\d)\s*\.?", r)
        if m and 1 <= int(m.group(1)) <= len(p["candidates"]):
            return p["candidates"][int(m.group(1)) - 1]
        hits = [i for i, n in names.items() if any(w in n.split() for w in re.findall(r"[a-z]+", r) if w not in p["mention"].split())]
        if len(hits) == 1:
            return hits[0]
        ents = self.x.extract(reply)
        ids = ents.drivers if p["type"] == "driver" else ([ents.constructor] if p["type"] == "constructor" else [ents.circuit])
        ids = [i for i in ids if i in p["candidates"]]
        return ids[0] if len(ids) == 1 else None

    # ------------------------------------------------------------------ main
    def handle(self, session: Session, message, models=None, few_shot=True, call_llm=True):
        t0 = time.perf_counter()
        turn = {"time": datetime.now().isoformat(timespec="seconds"), "message": message, "cache_before": self.cache_view(session)}
        forced = {}
        if session.pending:
            pick = self._resolve_pending(session, message)
            if pick is not None:
                forced[session.pending["mention"]] = pick
                turn["clarification_answer"] = self.x.describe(session.pending["type"], pick)
                message_to_parse = session.pending["message"]
                session.pending = None
            else:
                session.pending = None
                message_to_parse = message
        else:
            message_to_parse = message
        turn["parsed_message"] = message_to_parse

        ents = self.x.extract(message_to_parse)
        for m in list(ents.ambiguous):
            if m.text in forced:
                ents.ambiguous.remove(m)
                if m.type == "driver":
                    ents.drivers.append(forced[m.text])
                elif m.type == "constructor":
                    ents.constructor = forced[m.text]
                else:
                    ents.circuit = forced[m.text]
        rules = rule_classify(message_to_parse, ents)
        follow = is_followup(message_to_parse, ents, rules["intent"], session.cache)
        if follow and ents.year_from is None:
            self._relative_years(message_to_parse, ents, session.cache)
        no_f1_only = rules["intent"] == "out_of_scope" and rules["matched"] == [("out_of_scope", "no F1 signal")]
        if follow and session.cache.get("intent") and (rules["intent"] is None or no_f1_only):
            # no intent cue of its own ("And in 2020?", "What about Norris?"): keep the cached intent
            c = {"intent": session.cache["intent"], "method": "follow-up (cached intent)"}
        else:
            c = self.clf.classify(message_to_parse, ents)
        intent, method = c["intent"], c["method"]
        turn.update({"intent": intent, "method": method, "followup": follow, "entity_notes": ents.notes,
                     "entities_named": sorted(ents.named_slots())})

        if intent == "out_of_scope":
            return self._finish(turn, session, "refuse", REFUSAL, t0)            # cache untouched, no trace
        if intent is None:
            reason = c.get("reason")
            msg = ("I'm not sure what you are asking. Could you rephrase it? For example: 'How many wins did Hamilton "
                   "have at Silverstone before 2020?'")
            turn["reason"] = reason
            return self._finish(turn, session, "clarify", msg, t0)
        if ents.unknown_race and intent not in ("out_of_scope",):
            return self._finish(turn, session, "no_data", f"The knowledge graph has no race called the '{ents.unknown_race.title()}'.", t0)
        if ents.ambiguous:
            return self._finish(turn, session, "clarify", self._clarify_ambiguous(session, message_to_parse, ents.ambiguous[0]), t0)

        slots, replaced = session.merge(ents, intent, follow)
        if ents.pronoun and not ents.drivers and not slots.get("driver") and intent not in ("constructor_performance",):
            return self._finish(turn, session, "clarify", "Which driver do you mean?", t0)
        # race id from (race name or circuit) + a single season
        if slots.get("yearFrom") is not None and slots.get("yearFrom") == slots.get("yearTo") and (slots.get("race_name") or
                                                                                                  (slots.get("circuit") is not None and intent in ("pit_stops", "qualifying_grid", "race_facts", "podium_prediction"))):
            rid, cands = self.x.resolve_race(slots.get("race_name"), slots["yearFrom"],
                                             None if slots.get("race_name") else slots.get("circuit"))
            if rid is None and len(cands) > 1:
                opts = ", ".join(f"{c_['year']} {c_['name']}" for c_ in cands)
                return self._finish(turn, session, "clarify", f"There were {len(cands)} races there that season: {opts}. Which one?", t0)
            slots["raceId"] = rid
            if rid is None and slots.get("race_name"):
                session.commit(slots)
                turn["entities"] = self.entity_view(slots)
                return self._finish(turn, session, "no_data", f"The knowledge graph has no {slots['race_name'].title()} in {slots['yearFrom']}.", t0)
        elif ents.year_from is not None or ents.race_name or ents.circuit is not None:
            slots["raceId"] = None
        turn["entities"] = self.entity_view(slots)
        turn["replaced_slots"] = replaced

        if intent == "podium_prediction":
            session.commit(slots)
            req = self.prediction_request(message_to_parse, slots)
            turn["prediction_request"] = req
            if req.get("missing"):
                return self._finish(turn, session, "clarify", req["missing"], t0)
            return self._finish(turn, session, "predict", "Opening the prediction view with the details from your message.", t0)

        r = route(intent, {**slots, "_named": set(replaced)}, message_to_parse)
        if "missing" in r:
            session.commit(slots)
            return self._finish(turn, session, "clarify", r["question"], t0)
        session.commit(slots)
        tpl = T[r["template"]]
        rows, cols, ms = self.kg.run(tpl.cypher, r["params"])
        turn.update({"template": tpl.name, "cypher": tpl.cypher.strip(), "params": r["params"], "rows": rows,
                     "columns": cols, "cypher_ms": round(ms), "scope": tpl.scope})
        if tpl.evidence and rows:
            nodes, edges = self.kg.run_graph(tpl.evidence, r["params"])
            turn["evidence"] = {"cypher": tpl.evidence.strip(), "nodes": nodes, "edges": edges}
        if not rows:
            return self._finish(turn, session, "no_data", NO_DATA, t0)
        turn["fallback"] = direct_reading(rows, tpl.scope)
        question = message
        prev = getattr(session, "last_question", None)
        if turn.get("followup") and prev:           # "And in 2018?" alone does not say what is asked
            question = f'{message} (follow-up to the previous question: "{prev}"' + \
                (f'; now covering {slots["yearFrom"]}-{slots["yearTo"]})' if any("relative to the previous" in n for n in ents.notes) else ")")
        session.last_question = question if not turn.get("followup") else prev
        turn["llm_question"] = question
        prompt = build_answer_prompt(question, intent, turn["entities"], rows, tpl.scope, few_shot=few_shot)
        turn["prompt"] = prompt
        turn["answers"] = []
        for mdl in (models or []):
            a = providers.call(mdl, prompt) if call_llm else {"text": None, "model": mdl, "error": providers.API_ERROR}
            turn["answers"].append(a)
        return self._finish(turn, session, "answer", turn["fallback"], t0)

    @staticmethod
    def _relative_years(text, ents, cache):
        """'What about after?' / 'and before that?' -> the years after / before the cached range."""
        t = text.lower()
        lo, hi = cache.get("yearFrom"), cache.get("yearTo")
        if re.search(r"\b(after|since)\b(\s+(that|then))?", t) and hi is not None and hi < YEAR_MAX:
            ents.year_from, ents.year_to = hi + 1, YEAR_MAX
        elif re.search(r"\b(before|earlier)\b(\s+(that|then))?", t) and lo is not None and lo > YEAR_MIN:
            ents.year_from, ents.year_to = YEAR_MIN, lo - 1
        else:
            return
        ents.notes.append(f"'{text.strip()}' read as {ents.year_from}-{ents.year_to}, relative to the previous question.")

    def prediction_request(self, text, slots):
        """Driver + race for the prediction view, plus any pre-race values the user gave in the message."""
        if not slots.get("driver"):
            return {"missing": "Which driver should I predict?"}
        if slots.get("raceId") is None:
            return {"missing": "Which race? Please give the Grand Prix and the year, e.g. 'the 2024 Miami Grand Prix'."}
        t = text.lower()
        given = {}
        m = re.search(r"\b(?:from|starting|starts|start|grid(?: slot| position)?|on the grid in)\s*(?:p|position\s*)?(\d{1,2})(?:st|nd|rd|th)?\b", t) \
            or re.search(r"\bp(\d{1,2})\b.*\b(start|grid)", t)
        if m:
            given["grid_pos"] = int(m.group(1))
        if re.search(r"\b(from|on) pole\b", t):
            given["grid_pos"] = 1
            given.setdefault("quali_position", 1)
        m = re.search(r"\bqualif\w*\s*(?:p|in\s*)?(\d{1,2})(?:st|nd|rd|th)?\b", t)
        if m:
            given["quali_position"] = int(m.group(1))
        return {"driverId": slots["driver"], "raceId": slots["raceId"], "given": given}

    def _finish(self, turn, session, kind, text, t0):
        turn["kind"] = kind
        turn["text"] = text
        turn["cache"] = self.cache_view(session)
        turn["total_ms"] = round((time.perf_counter() - t0) * 1000)
        if self.log_path:
            log_turn(turn, self.log_path)
        return turn
