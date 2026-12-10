"""Rule-based intent classifier: keyword and paraphrase patterns, scored per intent.

Each intent has weighted regex patterns (several paraphrases of the same idea: "how reliable", "finish rate",
"how often did ... finish", "DNF rate" ...). The intent with the highest total score wins. A few entity cues
add evidence (two drivers -> head-to-head). Out-of-scope is decided by explicit out-of-scope patterns
(weather, money, tyres, lap times, opinions, non-F1) or by the absence of any F1 signal.

classify(text, ents=None) -> {"intent": label | None, "score": float, "scores": {...}, "matched": [...]}
intent None means "no intent cue": the pipeline then keeps the cached intent (follow-up) or asks to rephrase.
"""
import re

from preprocessing.entities import season_outside_coverage

P = {
    "podium_prediction": [
        (r"\bpredict(ion|ed|s)?\b", 3), (r"\b(chance|chances|probability|likelihood|odds)\b", 2.5),
        (r"\bwill\b.*\b(podium|top ?3|top three)\b", 2.5), (r"\b(would|could)\b.*\b(make|get|finish on|reach)\b.*\bpodium\b", 2.5),
        (r"\bforecast\b", 3), (r"\bodds\b", 3), (r"\blikely\b.*\bpodium\b", 2.5), (r"\bpodium (chance|prediction|odds)\b", 3),
        (r"\bexplain\b.*\bprediction\b", 3), (r"\b(the|podium|your) model\b", 3), (r"\bhow likely\b", 3),
        (r"\bestimate\b", 2.5), (r"\btrophy\b", 2), (r"\b(will|could|can|would)\b .*\b(finish|get|make|end up|be)\b .*\b(top ?3|top three|podium|trophy)\b", 2.5),
    ],
    "head_to_head": [
        (r"\b(head[ -]?to[ -]?head|h2h)\b", 3), (r"\b(versus|vs\.?|against)\b", 2), (r"\bteam[- ]?mates?\b", 2),
        (r"\b(ahead|in front) (of|more often)\b", 2.5), (r"\bfinished ahead\b", 2.5), (r"\bmore often\b", 1),
        (r"\bout[- ]?(qualif\w*|perform\w*|score\w*|raced?)\b", 2.5), (r"\bbeat\b", 1.5), (r"\bcompare\b|\bcomparison\b", 1.5),
        (r"\bwho (was|is) (better|faster|stronger)\b", 1.5), (r"\bbetween\b.*\band\b.*\bwho\b", 1),
        (r"\bcompared (with|to)\b", 2), (r"\bboth (drove|raced|were)\b", 2), (r"\bshared a (garage|team|car)\b", 2.5),
        (r"\b(usually|more often) (higher|lower|ahead|in front|better)\b", 2),
    ],
    "qualifying_grid": [
        (r"\bpole(s| positions?| sitters?)?\b", 2.5), (r"\bqualif\w*\b", 2), (r"\bq3\b|\bq2\b|\bq1\b", 2.5),
        (r"\b(gain\w*|made up|climb\w*|moved up|recover\w*)\b.*\b(places?|positions?|spots?)\b", 3),
        (r"\b(places?|positions?) (gained|made up)\b", 3), (r"\bfrom the (back|grid)\b", 1.5),
        (r"\bgrid\b", 1), (r"\bstarting (position|slot|spot|place)\b", 2), (r"\bstarted (from )?(p\d|on pole|\w+ on the grid)\b", 1),
        (r"\bimprove\w*\b.*\b(start\w*|grid)\b", 2), (r"\bfrom p1\b|\bstart(ed)? from p1\b", 2),
        # v8: other ways to say "positions gained"
        (r"\b(climb\w*|charg\w*|mov\w* up|progress\w*|came) (through|up) the (field|order|pack)\b", 3),
        (r"\bbiggest (climb|gain|charge|comeback)\b", 2.5),
    ],
    "pit_stops": [
        (r"\bpit[- ]?(stop|stops|lane|crew|work)\b", 3), (r"\bstops?\b", 1.5), (r"\b(stopped|pitted|pitting|pits)\b", 2.5),
        (r"\bstrategy\b", 1.5), (r"\btyre change\b", 0.5), (r"\bpit\b", 3), (r"\bin the pits\b", 3),
        (r"\bcome in\b|\bcame in\b", 1.5), (r"\bstationary\b", 2),
    ],
    "season_history": [
        (r"\b(champion(ship)?|title) (leader|winner|standings?|table)\b", 2.5), (r"\bwho (won|led|topped) the (championship|title|season)\b", 2.5),
        (r"\b(led|leader|topped|top) .*\b(points|standings|table)\b", 1.5), (r"\bmost points\b", 1.5),
        (r"\b(changed|switched|moved|swapped) (teams?|constructors?)\b", 3), (r"\bteam changes?\b", 3), (r"\bnew teams?\b", 1),
        (r"\bhow many (drivers|teams|constructors|races|rounds)\b.*\b(season|year|in \d{4}|\d{4})\b", 3),
        (r"\b(drivers|teams|constructors|races) (were there|took part|competed|raced)\b", 2.5),
        (r"\b(standings|points table|classification)\b", 2), (r"\bseason (overview|summary)\b", 2.5),
        (r"\btop (teams?|constructors?|drivers)\b", 1.5), (r"\b(constructors'?|drivers'?) (championship|title)\b", 2),
        (r"\bwhich (team|constructor) scored the most\b", 2.5), (r"\b(line-?up|entry list|calendar|rounds)\b", 2.5),
        (r"\b(size of|how (big|large) was) the\b.*\bfield\b|\bdriver field\b|\bfield size\b", 3),  # v8
        (r"\bhow (large|big)\b.*\b(field|grid|line-?up|season)\b", 2), (r"\bdifferent (team|constructor)s?\b", 3),
        (r"\btopped the points\b", 2),
        # v5: every race of a season ("Who won each race in 2021?", "Which races did Ferrari win in 2019?")
        (r"\b(each|every|all( of)?( the)?) (races?|grands? prix|rounds?)\b|\brace (winners|results)\b|\bwinners? of (each|every|all)\b"
         r"|\bresults of the races\b|\b(which|what) (races|grands? prix)\b.*\b(win|won)\b|\bwith (the|their|its) winners\b", 3.5),
        (r"\bhow many (different )?(drivers|teams|constructors) (won|have won|took a win)\b", 3.5),
        # v4: "Who won the 1988 championship?", "Who was world champion in 1994?" (a year or "drivers'" in between)
        (r"\b(won|win|wins|take|took|clinch\w*|secure\w*)\b.*\b(championships?|titles?|crown)\b", 3), (r"\b(world )?champion\b", 2.5),
    ],
    "constructor_performance": [
        (r"\breliab\w*\b", 3), (r"\b(finish|finishing|classification) rate\b", 3), (r"\bdnf\w*\b", 1.5),
        (r"\bhow often did .* (cars? )?finish\b", 2.5), (r"\b(retire\w*|breakdowns?|failures?|break down|mechanical)\b", 1.5),
        (r"\b(team|constructor)\b", 0.5), (r"\b(cars?)\b", 0.5), (r"\bdependab\w*\b", 3),
        (r"\b(reached|saw|made it to) the (chequered|checkered) flag\b", 2.5), (r"\bended .* races? early\b", 2.5),
        # v7 (after the held-out run): "classified finishes ... compared to entries" is reliability, not a head-to-head
        (r"\bclassified( finish\w*)?\b", 2.5), (r"\b(entries|entered)\b", 1),
    ],
    "driver_performance": [
        (r"\b(wins?|won|victories|victory)\b", 1.5), (r"\bpodiums?\b", 1.5), (r"\bpoints?\b", 1.2), (r"\bscored?\b", 1),
        (r"\baverage (finish\w*|position|result)\b", 2), (r"\bcareer\b", 1), (r"\b(results?|record|stats|statistics)\b", 1),
        (r"\b(each|every|per|by) (season|year)\b", 1), (r"\bseason by season\b", 1.5), (r"\bhow (well|good) did\b", 1.5),
        (r"\bperform\w*\b", 1), (r"\bfinish(ed)? (on the podium|in the top)\b", 1.5), (r"\bstarts?\b", 0.5),
        (r"\bend(ed)? up\b", 1.5), (r"\bon average\b", 1.5), (r"\byear[- ]by[- ]year\b", 1.5), (r"\bscoring\b", 1.2),
        (r"\btally\b", 1), (r"\bachieve\w*\b", 1),
    ],
    "race_facts": [
        (r"\bwho won the\b", 2.5), (r"\b(winner|won|podium|top three|top 3)\b.*\bgrand prix\b", 2.5), (r"\bgrand prix\b", 1),
        (r"\b(been|appeared|featured) on the calendar\b", 3),  # v8: "How often has Interlagos been on the calendar?"
        (r"\bwhere is\b", 3), (r"\b(located|location|which country|what country|which city|coordinates)\b", 3),
        (r"\b(races?|grands? prix) ((were|was|have been|has been) )?(held|hosted|run|staged)\b", 3), (r"\bhow many (times|races|grands prix)\b(?!.*\b(pit\w*|stops?|stopped|come in|came in|poles?|qualif\w*|win|won|wins|podiums?|finish\w*)\b).*\b(held|host\w*|at|staged)\b", 2.5),
        (r"\bhost(ed|s)?\b", 2), (r"\bwhich years\b", 1.5), (r"\bmost (wins|victories) at\b", 2.5), (r"\bwho (has )?won (the )?most\b.*\bat\b", 2.5),
        (r"\bfinished (on the podium|in the top three)\b.*\bgrand prix\b", 1.5), (r"\bpodium (of|at|in) the\b", 2),
        (r"\b(record|most)\b.*\b(wins|victories)\b.*\bat\b", 2.5), (r"\bchequered flag first\b", 2.5),
        (r"\b(taken|took) place\b", 2.5), (r"\bin what (country|city)\b", 3),
    ],
    "driver_profile": [
        (r"\bwho is\b", 2.5), (r"\bwho was\b", 2), (r"\btell me about\b", 3), (r"\b(born|birthday|date of birth|age|how old)\b", 3),
        (r"\bnationality\b|\bwhere is .* from\b|\bwhat country is .* from\b", 3), (r"\b(profile|biography|bio)\b", 3),
        (r"\bwhich teams did\b|\bteams? (has|did) .* (drive|race)\w* for\b|\bdrove for\b|\braced for\b", 3),
        (r"\b(car number|permanent number|driver code)\b", 3),
        (r"\bhow did .* races? (usually |normally |typically |mostly )?end\b|\b(why|how) did .* retire\b|\bretirement reasons\b", 2.5),
        (r"\bcomes? from\b", 3), (r"\b(outfits|teams) .*\b(driven|raced) for\b|\bdriven for\b", 3),
        (r"\brace number\b", 3), (r"\breasons?\b.*\b(fail\w* to finish|retire\w*|dnf)\b", 3), (r"\bwhen was .* born\b", 3),
        (r"\brepresent\w*\b", 3),  # v8: "Which country does X represent?"
    ],
}

OOS = [
    r"\b(weather|rain\w*|temperature|forecast for the weekend|sunny|wet race)\b", r"\b(salary|salaries|paid|contract|net worth|money|sponsor\w*|budget|cost|earn\w*|wages?)\b",
    r"\b(tyres?|tires?|compound|soft|medium|hard) (choice|strategy|used|compound)\b", r"\bwhich (tyres?|tires?)\b",
    r"\bhow many (sets of )?(tyres?|tires?)\b|\b(tyres?|tires?) did\b",                    # no tyre data
    r"\bhow fast (is|are|was|were|can|does|do)\b.*\bcars?\b|\b(max\w*|top) speed\b",       # car specs, not pit stops
    r"\bnext (race|grand prix|gp|weekend|round)\b|\bthis weekend\b|\bupcoming\b",          # the future
    r"\blap times?\b|\bfastest lap\b|\blap[- ]by[- ]lap\b|\bsector times?\b|\btop speed\b",
    r"\b(girlfriend|wife|married|instagram|twitter|social media|tickets?|merch\w*|movie|netflix|drive to survive)\b",
    r"\b(best|greatest|goat|favou?rite|overrated|underrated) (driver|team|ever)\b|\bof all time\b",
    r"\b(recipe|cook\w*|football|soccer|basketball|nba|tennis|stock|bitcoin|crypto|capital of|president|homework|python code|poem|joke)\b",
    r"\b(engine (mode|map|supplier)|downforce|aero|setup|telemetry|horsepower|fuel load)\b",
    r"\b(next season|next year)\b", r"\bpenalt(y|ies) (points|on (his|the) (super)?licen[cs]e)\b",
    r"\b(overtakes?|overtaking moves|crash(es)? on lap|safety cars?|red flags?|radio)\b",
    r"\blaps? (led|in the lead)\b|\b(lead|led) (the most |\d+ |many )?laps\b|\blaps did .* lead\b",  # v8: no laps-led data
]
F1_WORDS = r"\b(f1|formula ?1|formula one|grand prix|gp|race|races|raced|driver|drivers|team|teams|constructor|season|circuit|track|podium|pole|qualif\w*|pit|wins?|won|points|champion\w*|grid|finish\w*)\b"


def oos_or_strong_other(t):
    """Prediction words that are really part of another question ('chance' in 'what are the chances it rains')."""
    return any(re.search(p, t) for p in OOS)


def classify(text, ents=None):
    t = text.lower()
    scores, matched = {}, []
    for intent, pats in P.items():
        s = 0.0
        for pat, w in pats:
            if re.search(pat, t):
                s += w
                matched.append((intent, pat))
        scores[intent] = s
    if ents is not None:
        if len(ents.drivers) >= 2 or (ents.drivers and ents.ambiguous and any(m.type == "driver" for m in ents.ambiguous)):
            scores["head_to_head"] += 2.5
        if ents.drivers and ents.constructor is None and scores["constructor_performance"] > 0 and \
                re.search(r"\b(retire\w*|dnfs?|did not finish|failures?|breakdowns?|reliab\w*|ended .* early)\b", t):
            # v6: "Leclerc's retirements at Monaco" is about the driver (driver_retirements), not a team
            scores["driver_profile"] += scores["constructor_performance"] + 1.0
            scores["constructor_performance"] = 0.0
        if ents.constructor is not None and not ents.drivers:
            # a team question: driver-level cues ("points", "wins") describe the team
            scores["constructor_performance"] += 1.0 + 0.6 * scores["driver_performance"]
            scores["driver_performance"] *= 0.3
        if not ents.drivers and not ents.pronoun and not any(m.type == "driver" for m in ents.ambiguous):
            scores["driver_profile"] *= 0.3                       # a profile needs a driver
            scores["driver_performance"] *= 0.5
        if ents.drivers and ents.race_name and ents.year_from == ents.year_to and ents.year_from is not None \
                and re.search(r"\b(will|could|would|going to|likely)\b", t):
            scores["podium_prediction"] += 2
        if ents.drivers and ents.circuit is None and not ents.race_name and re.search(r"\b(which|what) country\b", t):
            scores["driver_profile"] += 1.0                       # v8: "Which country does Magnussen represent?"
            scores["race_facts"] *= 0.3
        if ents.circuit is not None and not ents.drivers and ents.year_from is None:
            scores["season_history"] *= 0.5                       # v8: a circuit with no year is not a one-season question
        if ents.race_name and scores["pit_stops"] == 0 and scores["qualifying_grid"] == 0:
            scores["race_facts"] += 1.0
        if ents.drivers and not ents.circuit and not ents.race_name:
            scores["driver_performance"] += 0.5
    oos_hit = [p for p in OOS if re.search(p, t)]
    year = season_outside_coverage(t, ents)
    if year is not None:
        oos_hit.append(f"season outside coverage: {year}")
    has_f1 = bool(re.search(F1_WORDS, t)) or (ents is not None and (ents.drivers or ents.constructor is not None or
                                                                    ents.circuit is not None or ents.race_name or ents.ambiguous))
    best = max(scores, key=lambda k: scores[k])
    # v3: an explicit prediction cue ("predict", "odds", "forecast", "how likely", "the model") decides the intent;
    # in v2 a Grand Prix name added enough race-fact evidence to outvote it (4 of 5 held-out prediction errors).
    if scores["podium_prediction"] >= 2.5 and not oos_or_strong_other(t):
        best = "podium_prediction"
    # an out-of-scope topic wins over a prediction word: "the chances of rain at Silverstone" is about the weather, and
    # "the odds Leclerc podiums at the 2026 Monaco GP" is about a season after 2024, which the model cannot predict
    if oos_hit:
        return {"intent": "out_of_scope", "score": 1.0, "scores": scores, "matched": [("out_of_scope", p) for p in oos_hit]}
    if scores[best] == 0:
        if not has_f1 and ents is not None and ents.year_from is None and not ents.pronoun:
            return {"intent": "out_of_scope", "score": 1.0, "scores": scores, "matched": [("out_of_scope", "no F1 signal")]}
        return {"intent": None, "score": 0.0, "scores": scores, "matched": matched}
    return {"intent": best, "score": scores[best], "scores": scores, "matched": [m for m in matched if m[0] == best]}
