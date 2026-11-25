"""Rule-based intent classifier: keyword and paraphrase patterns, scored per intent.

Each intent has weighted regex patterns (several paraphrases of the same idea: "how reliable", "finish rate",
"how often did ... finish", "DNF rate" ...). The intent with the highest total score wins. A few entity cues
add evidence (two drivers -> head-to-head). Out-of-scope is decided by explicit out-of-scope patterns
(weather, money, tyres, lap times, opinions, non-F1) or by the absence of any F1 signal.

classify(text, ents=None) -> {"intent": label | None, "score": float, "scores": {...}, "matched": [...]}
intent None means "no intent cue": the pipeline then keeps the cached intent (follow-up) or asks to rephrase.
"""
import re

P = {
    "podium_prediction": [
        (r"\bpredict(ion|ed|s)?\b", 3), (r"\b(chance|chances|probability|likelihood|odds)\b", 2.5),
        (r"\bwill\b.*\b(podium|top ?3|top three)\b", 2.5), (r"\b(would|could)\b.*\b(make|get|finish on|reach)\b.*\bpodium\b", 2.5),
        (r"\bforecast\b", 2.5), (r"\blikely\b.*\bpodium\b", 2.5), (r"\bpodium (chance|prediction|odds)\b", 3),
        (r"\bexplain\b.*\bprediction\b", 3), (r"\bmodel\b.*\b(say|think|give)\b", 2),
    ],
    "head_to_head": [
        (r"\b(head[ -]?to[ -]?head|h2h)\b", 3), (r"\b(versus|vs\.?|against)\b", 2), (r"\bteam[- ]?mates?\b", 2),
        (r"\b(ahead|in front) (of|more often)\b", 2.5), (r"\bfinished ahead\b", 2.5), (r"\bmore often\b", 1),
        (r"\bout[- ]?(qualif\w*|perform\w*|score\w*|raced?)\b", 2.5), (r"\bbeat\b", 1.5), (r"\bcompare\b|\bcomparison\b", 1.5),
        (r"\bwho (was|is) (better|faster|stronger)\b", 1.5), (r"\bbetween\b.*\band\b.*\bwho\b", 1),
    ],
    "qualifying_grid": [
        (r"\bpole(s| positions?| sitters?)?\b", 2.5), (r"\bqualif\w*\b", 2), (r"\bq3\b|\bq2\b|\bq1\b", 2.5),
        (r"\b(gain\w*|made up|climb\w*|moved up|recover\w*)\b.*\b(places?|positions?|spots?)\b", 3),
        (r"\b(places?|positions?) (gained|made up)\b", 3), (r"\bfrom the (back|grid)\b", 1.5),
        (r"\bgrid\b", 1), (r"\bstarting position\b", 1.5), (r"\bstarted (from )?(p\d|on pole|\w+ on the grid)\b", 1),
    ],
    "pit_stops": [
        (r"\bpit[- ]?(stop|stops|lane|crew|work)\b", 3), (r"\bstops?\b", 1.5), (r"\b(stopped|pitted|pitting|pits)\b", 2.5),
        (r"\bstrategy\b", 1.5), (r"\btyre change\b", 0.5),
    ],
    "season_history": [
        (r"\b(champion(ship)?|title) (leader|winner|standings?|table)\b", 2.5), (r"\bwho (won|led|topped) the (championship|title|season)\b", 2.5),
        (r"\b(led|leader|topped|top) .*\b(points|standings|table)\b", 1.5), (r"\bmost points\b", 1.5),
        (r"\b(changed|switched|moved|swapped) (teams?|constructors?)\b", 3), (r"\bteam changes?\b", 3), (r"\bnew teams?\b", 1),
        (r"\bhow many (drivers|teams|constructors|races|rounds)\b.*\b(season|year|in \d{4}|\d{4})\b", 3),
        (r"\b(drivers|teams|constructors|races) (were there|took part|competed|raced)\b", 2.5),
        (r"\b(standings|points table|classification)\b", 2), (r"\bseason (overview|summary)\b", 2.5),
        (r"\btop (teams?|constructors?|drivers)\b", 1.5), (r"\b(constructors'?|drivers'?) (championship|title)\b", 2),
        (r"\bwhich (team|constructor) scored the most\b", 2.5),
    ],
    "constructor_performance": [
        (r"\breliab\w*\b", 3), (r"\b(finish|finishing|classification) rate\b", 3), (r"\bdnf\w*\b", 1.5),
        (r"\bhow often did .* (cars? )?finish\b", 2.5), (r"\b(retire\w*|breakdowns?|failures?|break down|mechanical)\b", 1.5),
        (r"\b(team|constructor)\b", 0.5), (r"\b(cars?)\b", 0.5),
    ],
    "driver_performance": [
        (r"\b(wins?|won|victories|victory)\b", 1.5), (r"\bpodiums?\b", 1.5), (r"\bpoints?\b", 1.2), (r"\bscored?\b", 1),
        (r"\baverage (finish\w*|position|result)\b", 2), (r"\bcareer\b", 1), (r"\b(results?|record|stats|statistics)\b", 1),
        (r"\b(each|every|per|by) (season|year)\b", 1), (r"\bseason by season\b", 1.5), (r"\bhow (well|good) did\b", 1.5),
        (r"\bperform\w*\b", 1), (r"\bfinish(ed)? (on the podium|in the top)\b", 1.5), (r"\bstarts?\b", 0.5),
    ],
    "race_facts": [
        (r"\bwho won the\b", 2.5), (r"\b(winner|won|podium|top three|top 3)\b.*\bgrand prix\b", 2.5), (r"\bgrand prix\b", 1),
        (r"\bwhere is\b", 3), (r"\b(located|location|which country|what country|which city|coordinates)\b", 3),
        (r"\b(races?|grands? prix) (held|hosted|run|staged)\b", 3), (r"\bhow many (times|races|grands prix)\b.*\b(held|host\w*|at|staged)\b", 2.5),
        (r"\bhost(ed|s)?\b", 2), (r"\bwhich years\b", 1.5), (r"\bmost (wins|victories) at\b", 2.5), (r"\bwho (has )?won (the )?most\b.*\bat\b", 2.5),
        (r"\bfinished (on the podium|in the top three)\b.*\bgrand prix\b", 1.5), (r"\bpodium (of|at|in) the\b", 2),
    ],
    "driver_profile": [
        (r"\bwho is\b", 2.5), (r"\bwho was\b", 2), (r"\btell me about\b", 3), (r"\b(born|birthday|date of birth|age|how old)\b", 3),
        (r"\bnationality\b|\bwhere is .* from\b|\bwhat country is .* from\b", 3), (r"\b(profile|biography|bio)\b", 3),
        (r"\bwhich teams did\b|\bteams? (has|did) .* (drive|race)\w* for\b|\bdrove for\b|\braced for\b", 3),
        (r"\b(car number|permanent number|driver code)\b", 3),
        (r"\bhow did .* races end\b|\b(why|how) did .* retire\b|\bretirement reasons\b", 2.5),
    ],
}

OOS = [
    r"\b(weather|rain\w*|temperature|forecast for the weekend|sunny|wet race)\b", r"\b(salary|salaries|paid|contract|net worth|money|sponsor\w*|budget|cost)\b",
    r"\b(tyres?|tires?|compound|soft|medium|hard) (choice|strategy|used|compound)\b", r"\bwhich (tyres?|tires?)\b",
    r"\blap times?\b|\bfastest lap\b|\blap[- ]by[- ]lap\b|\bsector times?\b|\btop speed\b",
    r"\b(girlfriend|wife|married|instagram|twitter|social media|tickets?|merch\w*|movie|netflix|drive to survive)\b",
    r"\b(best|greatest|goat|favou?rite|overrated|underrated) (driver|team|ever)\b|\bof all time\b",
    r"\b(recipe|cook\w*|football|soccer|basketball|nba|tennis|stock|bitcoin|crypto|capital of|president|homework|python code|poem|joke)\b",
    r"\b(engine (mode|map|supplier)|downforce|aero|setup|telemetry|horsepower|fuel load)\b",
    r"\b(2025|2026|2027|2028|2029|2030|next season|next year)\b", r"\bpenalt(y|ies) (points|on (his|the) (super)?licen[cs]e)\b",
    r"\b(overtakes?|overtaking moves|crash(es)? on lap|safety cars?|red flags?|radio)\b",
]
F1_WORDS = r"\b(f1|formula ?1|formula one|grand prix|gp|race|races|raced|driver|drivers|team|teams|constructor|season|circuit|track|podium|pole|qualif\w*|pit|wins?|won|points|champion\w*|grid|finish\w*)\b"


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
            scores["head_to_head"] += 1.5
        if ents.constructor is not None and not ents.drivers:
            scores["constructor_performance"] += 1.0
        if ents.race_name and scores["pit_stops"] == 0 and scores["qualifying_grid"] == 0:
            scores["race_facts"] += 1.0
        if ents.drivers and not ents.circuit and not ents.race_name:
            scores["driver_performance"] += 0.5
    oos_hit = [p for p in OOS if re.search(p, t)]
    has_f1 = bool(re.search(F1_WORDS, t)) or (ents is not None and (ents.drivers or ents.constructor is not None or
                                                                    ents.circuit is not None or ents.race_name or ents.ambiguous))
    best = max(scores, key=lambda k: scores[k])
    if oos_hit and scores["podium_prediction"] < 2.5:
        return {"intent": "out_of_scope", "score": 1.0, "scores": scores, "matched": [("out_of_scope", p) for p in oos_hit]}
    if scores[best] == 0:
        if not has_f1 and ents is not None and ents.year_from is None and not ents.pronoun:
            return {"intent": "out_of_scope", "score": 1.0, "scores": scores, "matched": [("out_of_scope", "no F1 signal")]}
        return {"intent": None, "score": 0.0, "scores": scores, "matched": matched}
    return {"intent": best, "score": scores[best], "scores": scores, "matched": [m for m in matched if m[0] == best]}
