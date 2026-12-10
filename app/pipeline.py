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

from neo4j.exceptions import DriverError, Neo4jError

from app.prediction_slots import extract_given
from llm import providers
from llm.fallback import NO_DATA, direct_reading
from llm.prompts import build_answer_prompt
from preprocessing.entities import YEAR_MAX, YEAR_MIN, EntityExtractor, season_outside_coverage
from preprocessing.intent import IntentClassifier
from preprocessing.intent_rules import classify as rule_classify
from preprocessing.session import Session, is_followup
from retrieval.router import route
from retrieval.templates import T

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(REPO, "logs", "turns.jsonl")
STILL_MISSING = ("{ask} I need it for this kind of question. If you meant a whole season or every race, I can answer "
                 "season-wide questions such as 'Who led the points in 2023?' or 'How many races were in the 2023 season?', "
                 "or one race at a time, such as 'Who won the 2023 Monaco Grand Prix?'.")
KG_DOWN = "I can't reach the knowledge graph right now, so I can't answer that. Please try again in a moment."
REFUSAL = ("I don't have the knowledge to answer that. I can only answer Formula 1 questions that the knowledge graph "
           "covers (results, points, wins, podiums, qualifying, grid, pit stops, standings, circuits, teams, drivers, "
           "1950-2024), or predict a podium finish.")


def log_turn(turn, path=LOG):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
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
        session.pending = {"kind": "ambiguous", "message": message, "mention": m.text, "start": m.start,
                           "type": m.type, "candidates": m.candidates}
        if m.note.startswith("typo"):                                  # "Leclarc" -> "Did you mean Charles Leclerc?"
            session.pending["typo"] = True
            return f"I couldn't find '{m.text.title()}'. Did you mean " + " or ".join(opts) + "?"
        return f"'{m.text.title()}' matches more than one {m.type}: " + ", ".join(opts[:-1]) + f" or {opts[-1]}. Which one do you mean?"

    def _resolve_pending(self, session, reply):
        """Try to read the user's reply as an answer to the pending clarification."""
        p = session.pending
        if p["kind"] != "ambiguous":
            return None
        r = reply.lower().strip()
        if len(p["candidates"]) == 1 and re.fullmatch(r"(yes|yeah|yep|yup|y|correct|right|exactly|sure|ok|okay)\W*", r):
            return p["candidates"][0]                                  # "Did you mean Charles Leclerc?" -> "yes"
        names = {i: self.x.describe(p["type"], i).lower() for i in p["candidates"]}
        m = re.fullmatch(r"\s*(\d)\s*\.?", r)
        if m and 1 <= int(m.group(1)) <= len(p["candidates"]):
            return p["candidates"][int(m.group(1)) - 1]
        ords = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "last": len(p["candidates"]) - 1}
        o = [v for k, v in ords.items() if re.search(rf"\b{k}\b", r)]
        if len(o) == 1 and o[0] < len(p["candidates"]):
            return p["candidates"][o[0]]
        hits = [i for i, n in names.items() if any(w in n.split() for w in re.findall(r"[a-z]+", r) if w not in p["mention"].split())]
        if len(hits) == 1:
            return hits[0]
        ents = self.x.extract(reply)
        ids = ents.drivers if p["type"] == "driver" else ([ents.constructor] if p["type"] == "constructor" else [ents.circuit])
        if p.get("typo") and len(ids) == 1 and ids[0] is not None:
            return ids[0]                                              # "Did you mean Leclerc?" -> "no, I mean Sainz"
        ids = [i for i in ids if i in p["candidates"]]
        return ids[0] if len(ids) == 1 else None

    @staticmethod
    def _only_names_a_race(text, ents):
        """"the 2024 Monaco Grand Prix" on its own: the words "Grand Prix" are not a question about that race."""
        return bool(ents.race_name) and not re.search(
            r"\?|\b(who|what|where|when|which|why|how|did|does|was|were|is|are|show|list|tell|give|results?|winners?|won|podium)\b",
            text, re.I)

    # ------------------------------------------------------------------ main
    def handle(self, session: Session, message, models=None, few_shot=False, call_llm=True):
        t0 = time.perf_counter()
        turn = {"time": datetime.now().isoformat(timespec="seconds"), "message": message, "cache_before": self.cache_view(session)}
        forced = {}
        answering_slot = bool(session.pending and session.pending.get("kind") == "missing")
        asked_for = session.pending.get("message") if answering_slot else None
        asked_before = session.pending.get("question") if answering_slot else None
        pending_given = session.pending.get("given", {}) if session.pending else {}   # values typed before we asked
        pick = None
        ents = self.x.extract(message)
        if session.pending and season_outside_coverage(message, ents) is None:
            pick = self._resolve_pending(session, message)
            if pick is not None:
                forced = dict(session.pending.get("choices", {}))
                forced[session.pending["start"]] = (session.pending["type"], pick)
                turn["clarification_answer"] = self.x.describe(session.pending["type"], pick)
                message_to_parse = session.pending["message"]
                ents = self.x.extract(message_to_parse, forced)
                session.pending = None
            else:
                session.pending = None
                message_to_parse = message
        else:
            message_to_parse = message
        turn["parsed_message"] = message_to_parse

        rules = rule_classify(message_to_parse, ents)
        # a reply to "Which race?" continues that question, unless it names a different intent itself (a new question)
        continuing = answering_slot and session.cache.get("intent") not in (None, "out_of_scope") and \
            rules["intent"] != "out_of_scope" and (rules["intent"] in (None, session.cache.get("intent")) or not rules["matched"]
                                                   or self._only_names_a_race(message_to_parse, ents))
        if not continuing:
            asked_for = asked_before = None
        self._asked_before = asked_before
        # values typed earlier belong to this request only if the reply continues it and names no other driver
        other_driver = bool(ents.drivers) and session.cache.get("driver") not in (None, ents.drivers[0])
        carried = pending_given if pick is not None or (continuing and not other_driver) else {}
        follow = is_followup(message_to_parse, ents, rules["intent"], session.cache) or continuing
        if follow and ents.year_from is None:
            self._relative_years(message_to_parse, ents, session.cache)
        no_f1_only = rules["intent"] == "out_of_scope" and rules["matched"] == [("out_of_scope", "no F1 signal")]
        no_cue = rules["intent"] not in (None, "out_of_scope") and not rules["matched"]   # only entity bonuses, no keyword
        if follow and session.cache.get("intent") and (rules["intent"] is None or no_f1_only or no_cue or continuing):
            # no intent cue of its own ("And in 2020?", "What about Norris?"): keep the cached intent
            c = {"intent": session.cache["intent"], "method": "follow-up (cached intent)"}
        else:
            c = self.clf.classify(message_to_parse, ents)
        intent, method = c["intent"], c["method"]
        turn.update({"intent": intent, "method": method, "followup": follow, "entity_notes": ents.notes,
                     "entities_named": sorted(ents.named_slots())})

        if intent == "out_of_scope":
            year = season_outside_coverage(message_to_parse, ents)
            # "2026" as the reply to "Which race?" of a prediction request is a prediction request too
            asks_prediction = re.search(r"\b(predict\w*|chances?|odds|probability|likel\w*|forecast)\b", message_to_parse, re.I) \
                or (answering_slot and session.cache.get("intent") == "podium_prediction")
            example = (f"I can predict a podium for a race from {YEAR_MIN} to {YEAR_MAX}, for example 'Predict Leclerc at the 2024 "
                       "Monaco Grand Prix'.") if asks_prediction else \
                f"Try a season from {YEAR_MIN} to {YEAR_MAX}, for example 'How many podiums did Leclerc get in 2022?'"
            text = (f"My knowledge graph covers {YEAR_MIN}-{YEAR_MAX}, so I have no data for {year}. "
                    + example) if year is not None else REFUSAL
            return self._finish(turn, session, "refuse", text, t0)                # cache untouched, no trace
        if follow and ents.ambiguous and ents.year_from is None and session.cache.get("yearFrom") is not None:
            years = (session.cache["yearFrom"], session.cache["yearTo"])
            ents = self.x.extract(message_to_parse, forced, cached_years=years)
            turn.update(entity_notes=ents.notes, entities_named=sorted(ents.named_slots()))
        if ents.unknown_race and intent not in ("out_of_scope",):
            return self._finish(turn, session, "no_data", f"The knowledge graph has no race called the '{ents.unknown_race.title()}'.", t0)
        if ents.ambiguous:
            ask = self._clarify_ambiguous(session, message_to_parse, ents.ambiguous[0])
            session.pending["choices"] = forced
            if intent == "podium_prediction":
                session.pending["given"] = {**carried, **self.prediction_given(message_to_parse)}
            return self._finish(turn, session, "clarify", ask, t0)

        if intent is None:
            turn["reason"] = c.get("reason")
            msg = ("I'm not sure what you are asking. Could you rephrase it? For example: 'How many wins did Lewis "
                   "Hamilton have at Silverstone before 2020?'")
            return self._finish(turn, session, "clarify", msg, t0)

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
                ask = f"There were {len(cands)} races there that season: {opts}. Which one?"
                if intent == "podium_prediction":          # remember the request, so the reply completes it
                    session.commit(slots)
                    return self._ask_missing(turn, session, message_to_parse, ask, t0,
                                             {**carried, **self.prediction_given(message_to_parse)})
                return self._finish(turn, session, "clarify", ask, t0)
            if rid is None and slots.get("race_name") and not cands:
                # renamed race: "2021 Brazilian GP" was the Sao Paulo GP at the same circuit (note shown in the trace)
                rid, note = self.x.resolve_renamed_race(slots["race_name"], slots["yearFrom"])
                if rid is not None:
                    ents.notes.append(note)
                    slots["race_name"] = self.x.races.loc[self.x.races["raceId"] == rid, "key"].iloc[0]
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
            req = self.prediction_request(message_to_parse, slots, carried)
            turn["prediction_request"] = req
            if req.get("missing"):
                return self._ask_missing(turn, session, asked_for or message_to_parse, req["missing"], t0, req["given"])
            return self._finish(turn, session, "predict", "Opening the prediction view with the details from your message.", t0)

        route_text = message_to_parse
        if asked_for:
            route_text = asked_for + " " + message_to_parse              # the reply fills the slot of the question we asked about
        elif follow and getattr(session, "last_question", None):
            route_text = session.last_question + " " + message_to_parse     # "what about Ferrari?" keeps the reliability template
        r = route(intent, {**slots, "_named": set(replaced), "_followup": follow,
                           "_last_template": getattr(session, "last_template", None),
                           "_last_params": getattr(session, "last_params", None)}, route_text)
        if "missing" in r:
            session.commit(slots)
            return self._ask_missing(turn, session, asked_for or message_to_parse, r["question"], t0)
        session.commit(slots)
        session.last_template, session.last_params = r["template"], r["params"]
        tpl = T[r["template"]]
        scope = tpl.scope
        if r.get("unused"):
            # an entity the question named but this kind of answer cannot be restricted to: say so in the trace and
            # in the scope line, never drop it silently (retrieval/router.py NOT_APPLICABLE)
            labels = [f"{k} {v}" for k, v in self.entity_view(slots).items()
                      if {"seasons": "years"}.get(k, k) in r["unused"]]
            turn["unused_entities"] = labels
            if labels:
                scope = scope + " These figures are not restricted to: " + "; ".join(labels) + "."
        try:
            rows, cols, ms = self.kg.run(tpl.cypher, r["params"])
        except (DriverError, Neo4jError) as e:
            turn["error"] = f"{type(e).__name__}: {e}"                 # logged; the user sees a plain message
            return self._finish(turn, session, "no_data", KG_DOWN, t0)
        turn.update({"template": tpl.name, "cypher": tpl.cypher.strip(), "params": r["params"], "rows": rows,
                     "columns": cols, "cypher_ms": round(ms), "scope": scope})
        if tpl.evidence and rows:
            nodes, edges = self.kg.run_graph(tpl.evidence, r["params"])
            turn["evidence"] = {"cypher": tpl.evidence.strip(), "nodes": nodes, "edges": edges}
        if not rows:
            return self._finish(turn, session, "no_data", NO_DATA, t0)
        turn["fallback"] = direct_reading(rows, scope)
        turn["prompt_entities"] = self._prompt_entities(turn["entities"], r["params"], set(replaced))
        question = message_to_parse  # a reply such as "Duncan" completes the original question
        prev = getattr(session, "last_question", None)
        if turn.get("followup") and prev:           # "And in 2018?" alone does not say what is asked
            # the quoted question may name an earlier driver or year, so also say what the rows are about now
            now = ", ".join(f"{k} {v}" for k, v in turn["prompt_entities"].items())
            question = f'{message_to_parse} (follow-up to the previous question: "{prev}"' + (f"; now about {now})" if now else ")")
        session.last_question = asked_for if asked_for else (question if not turn.get("followup") else prev)
        turn["llm_question"] = question
        prompt = build_answer_prompt(question, intent, turn["prompt_entities"], rows, scope, few_shot=few_shot)
        turn["prompt"] = prompt
        turn["answers"] = []
        for mdl in (models or []):
            a = providers.call(mdl, prompt) if call_llm else {"text": None, "model": mdl, "error": providers.API_ERROR}
            turn["answers"].append(a)
        return self._finish(turn, session, "answer", turn["fallback"], t0)

    @staticmethod
    def _prompt_entities(entities, params, named):
        """Entities for the LLM: those this question named, or that the query used. A slot left in the cache by an
        earlier question and not used now ("Leclerc" after "Which drivers changed teams in 2020-2021?") is not sent,
        so the model does not look for it in rows that are not about it. Named-but-unused entities stay, so the
        model can still say the context does not cover them."""
        used = {"driver": params.get("driverId"), "driver2": params.get("driverId2"), "constructor": params.get("constructorId"),
                "circuit": params.get("circuitId"), "race": params.get("raceId"),
                "seasons": params.get("yearFrom") if (params.get("yearFrom"), params.get("yearTo")) != (YEAR_MIN, YEAR_MAX) else None}
        said = {"years": "seasons"}
        named = {said.get(n, n) for n in named}
        return {k: v for k, v in entities.items() if k in named or used.get(k) is not None}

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

    def prediction_request(self, text, slots, carried=None):
        """Driver + race for the prediction view, plus any pre-race values the user gave in this message or in the
        earlier messages of the same request (`carried`; a value typed again replaces the earlier one)."""
        given = {**(carried or {}), **self.prediction_given(text)}
        if not slots.get("driver"):
            return {"missing": "Which driver should I predict?", "given": given}
        if slots.get("raceId") is None:
            return {"missing": "Which race? Please give the Grand Prix and the year, e.g. 'the 2024 Miami Grand Prix'.",
                    "given": given}
        return {"driverId": slots["driver"], "raceId": slots["raceId"], "given": given}

    def prediction_given(self, text):
        """The pre-race values typed in one message."""
        if not hasattr(self, "_team_words"):     # team names and aliases, so "Ferrari leading the championship" is a team rank
            self._team_words = tuple(sorted({p for p, ids in self.x.phrases.items() if any(t == "constructor" for t, _ in ids)},
                                            key=len, reverse=True))
        given, rest = extract_given(text, teams=self._team_words)
        t = rest
        m = re.search(r"\b(?:from|starting|starts|start|grid(?: slot| position)?|on the grid in)\s*(?:p|position\s*)?(\d{1,2})(?:st|nd|rd|th)?\b", t) \
            or re.search(r"\bp(\d{1,2})\b.*\b(start|grid)", t)
        if m and "grid_pos" not in given:
            given["grid_pos"] = int(m.group(1))
        if re.search(r"\b(from|on) pole\b", t):
            given.setdefault("grid_pos", 1)
            given.setdefault("quali_position", 1)
        m = re.search(r"\bqualif\w*\s*(?:p|in\s*)?(\d{1,2})(?:st|nd|rd|th)?\b", t)
        if m and "quali_position" not in given:
            given["quali_position"] = int(m.group(1))
        return given

    def _ask_missing(self, turn, session, question_text, ask, t0, given=None):
        """Ask for a missing entity. If the reply to the same question still does not give it ("no specific driver"),
        do not ask a third time: say what kind of question can be answered instead."""
        if getattr(self, "_asked_before", None) == ask:
            # keep the question pending: a later reply that gives the entity still continues it
            session.pending = {"kind": "missing", "message": question_text, "question": ask, "given": given or {}}
            return self._finish(turn, session, "clarify", STILL_MISSING.format(ask=ask), t0)
        session.pending = {"kind": "missing", "message": question_text, "question": ask, "given": given or {}}
        return self._finish(turn, session, "clarify", ask, t0)

    def _finish(self, turn, session, kind, text, t0):
        turn["kind"] = kind
        turn["text"] = text
        turn["cache"] = self.cache_view(session)
        turn["total_ms"] = round((time.perf_counter() - t0) * 1000)
        if self.log_path:
            log_turn(turn, self.log_path)
        return turn
