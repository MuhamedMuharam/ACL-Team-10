"""Grounded-answer and explanation prompts: persona, context, task.

build_answer_prompt(...)       question answering from retrieved rows (zero-shot or few-shot)
build_explanation_prompt(...)  podium-prediction explanation from SHAP values + pre-race graph facts
"""
import json

PERSONA = ("You are PitWall, a Formula 1 statistics assistant for fans. You answer from a Formula 1 knowledge graph "
           "(Ergast data, 1950-2024). You are friendly and brief, and you never state a number or a name that the "
           "data below does not contain.")

TASK = """Task:
1. Answer the user's question using ONLY the rows in the context. Do not use your own Formula 1 knowledge.
2. Quote every number exactly as it appears in the rows (same digits, no rounding, no unit changes).
3. Do not add any count, name, team, year or comparison that is not in the rows. If you are unsure, leave it out.
4. State the scope of the figures in one short clause, using the "scope" line (what the data covers and excludes).
5. Before answering, check that a column in the rows measures exactly what the question asks for. A related
   figure of a different kind is not an answer. If no column matches, say "The knowledge graph does not have the
   data to answer that." and stop; do not offer the related figure as if it answered the question.
6. Answer in 1-3 conversational sentences. No lists, no headings, no preamble."""

FEW_SHOT = [
    {"question": "How many podiums did Charles Leclerc get in 2022?", "intent": "driver_performance",
     "entities": {"driver": "Charles Leclerc", "season": "2022"},
     "scope": "Grand Prix results only (sprint races are not in the graph).",
     "rows": [{"driver": "Charles Leclerc", "first_season": 2022, "last_season": 2022, "race_entries": 22, "points": 291.0,
               "wins": 3, "podiums": 11, "avg_finish_order": 5.5}],
     "answer": "Charles Leclerc finished on the podium 11 times in 2022, including 3 wins, from 22 race entries. "
               "These figures count Grand Prix results only, not sprint races."},
    {"question": "Who finished ahead more often, Norris or Ricciardo at McLaren?", "intent": "head_to_head",
     "entities": {"driver_a": "Lando Norris", "driver_b": "Daniel Ricciardo", "constructor": "McLaren"},
     "scope": "Only races where both drove for the same team; 'ahead' compares the final classification order.",
     "rows": [{"driver_a": "Lando Norris", "driver_b": "Daniel Ricciardo", "constructor": "McLaren", "shared_races": 44,
               "a_ahead": 32, "b_ahead": 12, "first_year": 2021, "last_year": 2022}],
     "answer": "Lando Norris finished ahead more often: 32 times against Daniel Ricciardo's 12 in their 44 shared races "
               "at McLaren (2021-2022), comparing the final classification order."},
    {"question": "How many laps did Verstappen lead at the 2021 Abu Dhabi Grand Prix?", "intent": "race_facts",
     "entities": {"race": "2021 Abu Dhabi Grand Prix"}, "scope": "Final classification order (positionOrder) of that race.",
     "rows": [{"race": "2021 Abu Dhabi Grand Prix", "date": "2021-12-12", "circuit": "Yas Marina Circuit", "position": 1,
               "driver": "Max Verstappen", "constructor": "Red Bull", "points": 26.0},
              {"race": "2021 Abu Dhabi Grand Prix", "date": "2021-12-12", "circuit": "Yas Marina Circuit", "position": 2,
               "driver": "Lewis Hamilton", "constructor": "Mercedes", "points": 18.0},
              {"race": "2021 Abu Dhabi Grand Prix", "date": "2021-12-12", "circuit": "Yas Marina Circuit", "position": 3,
               "driver": "Carlos Sainz", "constructor": "Ferrari", "points": 15.0}],
     "answer": "The knowledge graph does not have the data to answer that: the rows give the 2021 Abu Dhabi Grand Prix "
               "podium, not laps led."},
]


def _context(question, intent, entities, rows, scope):
    shown = [{k: v for k, v in r.items() if v is not None} for r in rows]   # an empty column reads as missing data
    return (f"Question: {question}\nDetected intent: {intent}\nExtracted entities: {json.dumps(entities, ensure_ascii=False)}\n"
            f"Scope: {scope}\nRetrieved rows ({len(rows)}): {json.dumps(shown, ensure_ascii=False, default=str)}")


def build_answer_prompt(question, intent, entities, rows, scope, few_shot=False):
    """Returns chat messages [system, user]."""
    system = PERSONA + "\n\n" + TASK
    if few_shot:
        ex = "\n\n".join(f"Example {i + 1}\n{_context(e['question'], e['intent'], e['entities'], e['rows'], e['scope'])}\n"
                         f"Answer: {e['answer']}" for i, e in enumerate(FEW_SHOT))
        system += "\n\nWorked examples (format and grounding only; their facts are NOT context for the real question):\n\n" + ex
    user = "Context:\n" + _context(question, intent, entities, rows, scope) + "\n\nAnswer:"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


EXPLAIN_TASK = """Task: explain this podium prediction to a non-technical Formula 1 fan in 4-6 sentences.
1. Give the probability and the predicted class exactly as written in the context.
2. Say which features pushed the probability UP and which pushed it DOWN, with roughly how much (use the
   contribution numbers, in percentage points, from the context).
3. A contribution is how much the model RELIES on a feature for this prediction. Never say a feature causes,
   leads to, guarantees or makes a podium happen. Use words like "pushed the estimate up", "the model leans on".
4. You may mention the global importance (which features matter most for this model overall) and the pre-race
   facts from the knowledge graph, but only as given. They are from races before this one.
5. Do not invent any feature, value or fact that is not in the context. Do not mention the actual race result."""


def build_explanation_prompt(driver, race, probability, threshold, predicted, features, top_pos, top_neg, global_imp, facts):
    system = PERSONA + "\n\n" + EXPLAIN_TASK
    ctx = {
        "driver": driver, "race": race, "podium_probability": round(probability, 3),
        "decision_threshold": round(threshold, 3), "predicted_class": "podium" if predicted else "not podium",
        "feature_values": features,
        "strongest_positive_contributions_pp": top_pos, "strongest_negative_contributions_pp": top_neg,
        "global_importance_m1": global_imp, "pre_race_graph_facts": facts,
    }
    user = "Context:\n" + json.dumps(ctx, ensure_ascii=False, default=str, indent=1) + "\n\nExplanation:"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
