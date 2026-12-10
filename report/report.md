# Milestone 3 Report — PitWall, a Graph-RAG Formula 1 Assistant

**ACL Team 10** · Branch `Milestone3` · Formula 1 data 1950–2024

PitWall answers Formula 1 questions from the Milestone 2 Neo4j knowledge graph and explains podium predictions from
the saved Milestone 1 model. The knowledge graph and the podium model supply every fact; the language model only
turns those facts into sentences. Every number in this report comes from a file in `eval/results/`, named next to it.

---

## Contents

1. [System overview](#1-system-overview)
2. [System architecture](#2-system-architecture)
3. [Input preprocessing: intents and entities](#3-input-preprocessing-intents-and-entities)
4. [Question types, templates and examples](#4-question-types-templates-and-examples)
5. [LLM layer](#5-llm-layer)
6. [Podium prediction explainer](#6-podium-prediction-explainer)
7. [User interface and logging](#7-user-interface-and-logging)
8. [Test sets](#8-test-sets)
9. [Intent comparison](#9-intent-comparison)
10. [LLM comparison](#10-llm-comparison)
11. [Qualitative sheet](#11-qualitative-sheet)
12. [Error analysis by stage](#12-error-analysis-by-stage)
13. [Before and after](#13-before-and-after)
14. [Improvements: problems we hit and how we fixed them](#14-improvements-problems-we-hit-and-how-we-fixed-them)
15. [Remaining limitations](#15-remaining-limitations)
16. [Reproducing the results](#16-reproducing-the-results)
17. [Requirement checklist](#17-requirement-checklist)

---

## 1. System overview

The assistant has two capabilities.

1. **Grounded question answering.** "How many wins did Hamilton have at Silverstone before 2020?" → the system
   extracts the entities (Lewis Hamilton, Silverstone, 1950–2019), classifies the intent (`driver_performance`),
   runs the matching parameterised Cypher template (`driver_at_circuit`) and passes only the returned rows to two
   language models, whose answers are shown side by side.
2. **Prediction explainer.** "Predict Verstappen at the 2023 Belgian Grand Prix" → the prediction view opens with the
   18 pre-race features filled from the data before that race (or entered manually). The saved Milestone 1 logistic
   regression returns the podium probability and class; SHAP (and optionally LIME) is computed live for that row;
   a language model explains the result from the SHAP output, the M1 global importance and pre-race facts from the
   graph.

Design rules we kept throughout:

* The **graph schema is unchanged** (labels Driver, Constructor, Circuit, Season, Status, Race, Result, Qualifying,
  PitStop; relationships AT_CIRCUIT, IN_SEASON, FOR_RACE, BY_DRIVER, FOR_CONSTRUCTOR, HAS_STATUS). Milestone 3 only
  reads the graph (51,113 nodes, 163,510 relationships).
* Features the graph does not hold (standings, form, age) are computed from the **Milestone 1 CSVs with the M1
  leakage rules**; the graph is not extended.
* The model is **never retrained** in the app: `models/podium_lr.joblib` (pipeline + preprocessing) is loaded from file.
* The LLM **never writes Cypher, never picks the intent and never sees anything but the retrieved rows**.

---

## 2. System architecture

```mermaid
flowchart TD
    U[User message] --> E["Entity extraction<br/>preprocessing/entities.py<br/>drivers, team, circuit, race, years"]
    E --> I["Intent classification (hybrid)<br/>rules first, embedding fallback<br/>preprocessing/intent*.py"]
    I --> S["Session cache + follow-ups<br/>preprocessing/session.py"]
    S -->|out_of_scope| R0["Fixed refusal<br/>no trace, cache untouched"]
    S -->|missing / ambiguous entity| Q["Clarifying question<br/>(same chat thread)"]
    S -->|answerable intent| RT["Router<br/>retrieval/router.py<br/>template + parameters"]
    S -->|podium_prediction| PV

    subgraph KG["Shared Neo4j knowledge graph (Milestone 2, unchanged)"]
        N[("Driver, Constructor, Circuit, Season, Race,<br/>Result, Qualifying, PitStop, Status")]
    end

    RT --> CY["33 parameterised Cypher templates<br/>retrieval/templates.py"]
    CY --> N
    N --> ROWS["Rows + scope + evidence subgraph"]
    ROWS -->|no rows| ND["'The knowledge graph does not have the data'"]
    ROWS --> P["Prompt: persona + context + task<br/>llm/prompts.py"]
    P --> L1["LLM A (Groq)"]
    P --> L2["LLM B (Groq)"]
    L1 & L2 -->|call fails| FB["'API connection error'<br/>+ direct reading of the rows"]
    L1 & L2 --> CH["Chat view: two answers side by side<br/>+ retrieval trace + entity cache"]

    subgraph PRED["Prediction path"]
        PV["Prediction view<br/>chat-filled (gray) or manual input"] --> F["Pre-race features<br/>prediction/prerace_features.py<br/>(M1 CSVs, strictly before the race)"]
        F --> M["Saved M1 logistic regression<br/>threshold 0.241"]
        M --> SH["Live SHAP / LIME"]
        CTX["3 ctx_* Cypher templates<br/>facts strictly before the race date"] --> N
        SH --> EP["Explanation prompt"]
        CTX --> EP
        EP --> EX["LLM explanation + SHAP plot<br/>+ actual finish for comparison"]
    end
```

Every turn is logged to `logs/turns.jsonl` (message, intent, entities, template, Cypher, parameters, rows, prompt,
answers, model, latency, token counts) and every prediction to `logs/predictions.jsonl`.

Reading order of the code follows one question: `app/streamlit_app.py` → `app/pipeline.py` → `preprocessing/` →
`retrieval/router.py` → `retrieval/templates.py` → `llm/prompts.py` → `llm/providers.py`. Predictions:
`app/pipeline.py` → `prediction/explainer.py` → `prediction/prerace_features.py`.

---

## 3. Input preprocessing: intents and entities

### 3.1 Entity extraction (`preprocessing/entities.py`)

Gazetteers built from the same CSVs as the graph, so every match carries the graph id the templates need
(`driverId`, `constructorId`, `circuitId`, `raceId`).

| entity | accepted forms |
|---|---|
| driver | full name, surname, driverRef, nicknames ("Checo", "Kimi"); plural without apostrophe ("Hamiltons wins") |
| constructor | name, constructorRef, compact alias ("redbull", "astonmartin"), aliases ("mercedes amg", "merc", "rbr", "vcarb") |
| circuit | name, circuitRef, city/location ("Monza", "Spa", "Austin"), aliases ("COTA", "Interlagos") |
| race | "<name> Grand Prix" / "GP" + a year; renamed races map to the race held at that circuit ("2021 Brazilian GP" → São Paulo GP, with a note) |
| seasons | "in 2021", "2014-2021", "2014-21", "between … and …", "before 2020", "since 2015", "after 2015", "in his career" (1950–2024) |

**Ambiguous names.** The extractor checks driver entries for the named team and season together. “Hamilton at HWM”
identifies Duncan. Just “Hamilton” prompts for Lewis or Duncan. When the supplied context fits no candidate, the app
also asks. A reply resumes the original question and preserves any earlier choices in a driver comparison. **Typos** within a similarity of 0.84
("Leclarc") produce "Did you mean Charles Leclerc?" and are never silently guessed. **Missing entities**: the router
knows which parameters each template needs and the app asks for the missing one, remembering the original question.

### 3.2 Intent classification

Two approaches, compared on the same labelled set (section 9):

* **Rule-based** (`preprocessing/intent_rules.py`): weighted regex patterns per intent, several paraphrases per idea
  ("how reliable", "finish rate", "dependable", "reached the chequered flag"), plus entity evidence (two drivers →
  head-to-head; a team and no driver → constructor question; an explicit prediction cue wins, except over an
  out-of-scope topic). Out-of-scope patterns (weather, salary, tyres, lap times, car specs, laps led, the next race,
  2025+, before 1950, non-F1) and "no F1 word or entity" give `out_of_scope`.
* **Embedding similarity** (`preprocessing/intent_embed.py`): `BAAI/bge-small-en-v1.5`; entities are masked first
  ("who won the YEAR RACE"); 10 example phrasings per in-domain intent are embedded once; the score of an intent is the
  mean cosine similarity of its top-3 examples. If the best score is below **0.72** or less than **0.01** ahead of the
  second intent, the user is asked to rephrase. Thresholds were tuned by leave-one-out on the examples only.
  **There are no out-of-scope examples**, so similarity alone can never mark a message out of scope.
* **Deployed: hybrid** (`preprocessing/intent.py`): rules first, embedding only when no rule pattern fires.

**Follow-ups** (`session.is_followup`): a message that starts like a follow-up ("And…", "What about…", "2021?"), uses a
pronoun with a cached subject, or names only entities keeps the cached intent when it has no intent cue of its own.

### 3.3 Session cache

The cache keeps intent, driver(s), team, circuit, race and years. A follow-up replaces only the slots it names:
"And in 2020?" replaces the season, "What about Norris?" replaces the driver, "How many points did he score in 2019?"
reuses the cached driver. An out-of-scope message does not touch the cache. The cache is shown in the sidebar.

---

## 4. Question types, templates and examples

10 intents: the 7 rows of the brief's table, **`driver_profile` as our extra intent**, `podium_prediction` and
`out_of_scope`. The example results are the real rows returned by the template in the run6 routing evaluation, after
the template fixes of section 14.1 (`eval/results/qa_run6_pipeline.json`, the same rows as the current code; prediction:
`prediction_eval_summary.txt`).

| intent | entities needed (+ optional) | example question | template → parameters | result of the template |
|---|---|---|---|---|
| driver_performance | driver (+ team, circuit, years) | How many podiums did Leclerc get in 2022? | `driver_summary` {driverId 844, 2022} | 22 entries, 291 points, 3 wins, **11 podiums**, average finish 5.5 |
| constructor_performance | team (+ circuit, years) | How reliable was Williams between 2014 and 2021? | `constructor_reliability` {constructorId 3, 2014–2021} | 320 entries, 266 classified, reliability **0.8313** |
| head_to_head | two drivers (+ team, years, circuit) | Who finished ahead more often, Norris or Ricciardo at McLaren? | `h2h_race` {846, 817, McLaren} | 44 shared races: Norris ahead **32**, Ricciardo 12 (2021–2022) |
| race_facts | race + year, or circuit | Who won the 2019 German Grand Prix? | `race_podium` {raceId 1020} | **Max Verstappen** (Red Bull), Sebastian Vettel (Ferrari), Daniil Kvyat (Toro Rosso) |
| qualifying_grid | driver, season or race | Which driver gained the most places from the grid at Monza in 2021? | `race_grid_gains` {raceId 1065} | **Valtteri Bottas**: grid 19 → finish 3, +16 places |
| pit_stops | race + year, or driver | What was the fastest pit stop at the 2023 Qatar Grand Prix? | `race_fastest_stops` {raceId 1115} | **Oscar Piastri (McLaren), 27.489 s** (stop 3, lap 43); top 5 listed, each with its constructor |
| season_history | season (two for team changes) | Which drivers changed teams between 2020 and 2021? | `team_changes` {2020, 2021} | 2020 → 2021, **6 drivers**: Sainz (McLaren → Ferrari), Ricciardo (Renault → McLaren), Ocon, Stroll, Vettel, Pérez … |
| driver_profile (ours) | driver | Who is Charles Leclerc? | `driver_profile` {driverId 844} | Monegasque, born 1997-10-16, code LEC, #16, Sauber 2018, Ferrari 2019–2024; debut 2018 Australian Grand Prix (2018-03-25), aged 20 |
| podium_prediction | driver + race + year (+ grid, qualifying …) | Predict Verstappen at the 2023 Belgian Grand Prix | prediction view + 3 `ctx_*` templates | P(podium) **0.735** ≥ 0.241 → podium (actual: won) |
| out_of_scope | none | What will the weather be at Silverstone next week? | none | "I don't have the knowledge to answer that…" (no trace, cache unchanged) |

Each intent handles different questions, not paraphrases of one (for example driver_performance covers season
totals, career totals, per-season tables, a circuit record and a single race result).

### 4.1 The 33 Cypher templates (`retrieval/templates.py`)

Every template is a fixed Cypher string with `$parameters` (graph ids and years from the extractor, never user text),
follows the M2 relationship directions, returns named columns and ends with an aggregation or `LIMIT`. Every optional
filter the schema supports is accepted (`$x IS NULL OR …`); a named entity that a template cannot use is reported as
unused instead of being dropped silently (`tests/test_routing_coverage.py`). Every template was matched against the
same computation in pandas on the raw CSVs (`retrieval/pandas_reference.py`, `tests/test_templates_live.py`).

| intent | template | hops | required | new vs M2 |
|---|---|---|---|---|
| driver_performance | driver_summary | 3 | driver | ✓ |
| | driver_by_season | 3 | driver | ✓ |
| | driver_at_circuit | 3 | driver, circuit | (M2) |
| | driver_race_result | 2 | driver, race | ✓ |
| constructor_performance | constructor_summary | 3 | team | ✓ |
| | constructor_reliability | 2 | team | (M2) |
| | constructor_retirements | 2 | team | ✓ |
| | constructor_at_circuit | 3 | team, circuit | ✓ |
| head_to_head | h2h_race | 4 | two drivers | (M2) |
| | h2h_qualifying | 4 | two drivers | ✓ |
| race_facts | race_podium | 2 | race | ✓ |
| | circuit_races | 1 | circuit | ✓ |
| | circuit_info | 0 | circuit | ✓ |
| | circuit_winners | 3 | circuit | ✓ |
| qualifying_grid | driver_qualifying | 3 | driver | ✓ |
| | season_poles | 3 | season | ✓ |
| | race_grid_gains | 2 | race | ✓ |
| | race_qualifying | 2 | race | ✓ |
| | circuit_poles | 3 | circuit | ✓ |
| pit_stops | race_fastest_stops | 2 | race | ✓ |
| | race_stop_extremes | 2 | race | ✓ |
| | race_stop_counts | 2 | race | ✓ |
| | driver_pit_summary | 3 | driver | ✓ |
| season_history | season_points_table | 3 | season | (M2) |
| | season_constructor_table | 3 | season | ✓ |
| | season_overview | 3 | season | ✓ |
| | team_changes | 3 | two seasons | (M2) |
| | season_race_winners | 3 | season | ✓ |
| driver_profile | driver_profile | 2 | driver | ✓ |
| | driver_retirements | 2 | driver | ✓ |
| podium_prediction | ctx_driver_at_circuit_before | 3 | driver, circuit, date | ✓ |
| | ctx_constructor_reliability_before | 2 | team, date, season | ✓ |
| | ctx_driver_season_before | 3 | driver, date, season | ✓ |

Brief requirements: **≥ 3 types with 2+ hops** (all 8 answerable intents have one; 31 of 33 templates); **≥ 2 types
with more than one entity** (head-to-head, driver at a circuit, driver + race, team + circuit, team changes);
**≥ 6 new vs the five M2 queries** (28 of 33 templates are new).

Example (`driver_at_circuit`, Result → Race → Circuit plus Result → Status):

```cypher
MATCH (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId}),
      (r)-[:HAS_STATUS]->(st:Status)
WHERE ra.year >= $yearFrom AND ra.year <= $yearTo AND NOT st.status IN ['Did not qualify', 'Did not prequalify', 'Withdrew']
  AND ($constructorId IS NULL OR EXISTS { (r)-[:FOR_CONSTRUCTOR]->(:Constructor {constructorId: $constructorId}) })
WITH d, c, count(DISTINCT ra) AS starts, sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS wins, ...
RETURN d.forename + ' ' + d.surname AS driver, c.circuit_name AS circuit, ... LIMIT 1
```

**Empty results**: a query that returns no rows gives "The knowledge graph has no data for that question." The
language model is not asked to fill the gap. An unknown race name gives "The knowledge graph has no race called …".

---

## 5. LLM layer

### 5.1 Grounded-answer prompt (`llm/prompts.py`)

* **Persona**: "You are PitWall, a Formula 1 statistics assistant for fans … you never state a number or a name that
  the data below does not contain."
* **Context**: the question, the detected intent, the extracted entities, a scope line (what the figures cover and
  exclude, for example "Grand Prix results only, sprint races are not in the graph") and the retrieved rows. Columns
  with no value are left out of the rows the model sees (the trace and the log keep them), so an empty `team` column
  next to `constructor` does not read as missing data; this was added after run6.
* **Task**: answer only from the rows; quote numbers exactly; add no count, name, team, year or comparison that is not
  in the rows; state the scope in one clause; **check that a column measures exactly what is asked, otherwise say the
  knowledge graph does not have the data** (rule 5, added as our improvement, section 13); 1–3 conversational sentences.
* **Few-shot variant**: the same prompt plus three worked examples (a driver total, a head-to-head, and a question the
  rows cannot answer), marked as format examples whose facts are not context.

A follow-up is passed to the model together with the question it follows (for "And in 2018?" the model also sees
"Who won the 2019 German Grand Prix?"), so it knows what is being asked. It is also told what the rows are about now
("now about race 2018 German Grand Prix"), because the quoted question can name an earlier driver or season (section 14,
item 24).

### 5.2 Models (Groq free tier)

| model | family | size |
|---|---|---|
| allam-2-7b | SDAIA (ALLaM) | 7B |
| openai/gpt-oss-20b | OpenAI open-weight | 20B |
| qwen/qwen3.8-27b | Alibaba (Qwen) | 27B |
| openai/gpt-oss-120b | OpenAI open-weight | 120B |

The API key is read from the `GROQ_API_KEY` environment variable or `llm_config.txt` (git-ignored). If a call fails,
the column shows only "API connection error" and the direct reading of the rows (`llm/fallback.py`). A per-minute
rate limit is retried twice (after 3 s and 6 s); a per-day limit is not retried.

**Deployed**: qwen3.8-27b and gpt-oss-120b side by side, zero-shot (section 10). Any two of the four can be chosen in
the sidebar, and few-shot can be switched on.

---

## 6. Podium prediction explainer

### 6.1 Input

* **Chat mode**: a message routed to `podium_prediction` opens the prediction view automatically. Driver and race come
  from the message; the 18 features are computed from the data before that race and shown in gray; values typed in
  the chat ("from P6", "qualified 3rd") replace them. Every value can be edited before pressing Predict. Values typed
  before the assistant had to ask for the driver or race are kept for that request. The driver list is the cleaned
  grid the features are built from (M1 D6). Edited grid values are kept consistent: grid change = grid slot −
  qualifying position, or − **sprint finish** on the 2021–22 weekends where the sprint set the grid (M1 D15).
* **Manual mode**: every feature must be entered. Each has a type, unit, help text and a valid range justified from the
  data (the 1950–2024 minimum and maximum in `models/model_meta.json`, for example grid slot 1–34); "unknown" is
  allowed only where M1 allowed a missing value. A missing or out-of-range value is refused with a message and **no
  probability is shown**.

### 6.2 Pre-race features (`prediction/prerace_features.py`)

The 18 M1 features for one driver and one race, from the M1 CSVs with the M1 rules: grid and qualifying from the
race's own grid and qualifying session; championship standings **after the previous race** (at a season opener, the
previous season's final table); form (podium rate and average finish over the last 5 races, team mechanical failure
rate over the last 10) only from races with a lower sequence number; age and experience up to race day. Tests show the
features match the M1 modelling table on about 300 rows, and that scrambling the scored race's result or deleting
every later race changes nothing; a deliberate leak (`<=` instead of `<`) makes 5 tests fail. Those tests scramble the
finishing order and points; they do not change laps or status, which the limitation below is about.

**Known leakage limitation, inherited from Milestone 1 (D6, D7).** The CSVs have no pre-race entry list or official
starting-grid sheet, so the M1 cleaning uses the scored race's `laps`, `positionText` and `status` to decide who was
on the grid, and what a raw grid of 0 means: a car that took the start from the pit lane is placed last, a car that did
not start keeps its qualifying position. Example: changing only Aguri Suzuki's recorded lap count at the 1995 Japanese
GP (0 → 10) moves his computed starting slot from P13 to P24. The slot depends on this for 82 of the 24,715 rows of the
cleaned grid (73 pit-lane starts, 9 non-starters), all from 1994 on, 40 of them in the 2022–2024 test seasons. We keep
the M1 rule so that the application builds features the way the saved model was trained. The only pre-race alternative
in the data is qualifying (and the 2021–22 sprint), which cannot tell where a car with raw grid 0 started. A user who
has the official grid can type the grid slot, which overrides the computed one. A real fix needs a published
starting-grid source, then rebuilding the modelling table and retraining.

### 6.3 Prediction and explanation

The saved M1 logistic regression (trained 1950–2019, threshold **0.241** = best F1 on 2020–21, test PR-AUC 0.722)
gives the probability and class. SHAP is computed live with the M1 setup (permutation SHAP on P(podium), 100
background rows from the training seasons, seed 42); LIME is optional. The explanation prompt receives the feature
values, the top 3 positive and negative SHAP contributions, the M1 global importance and three pre-race graph facts
(`ctx_*` templates, races strictly before the race date). It must say which features pushed the probability up or
down and by roughly how much, be readable by a non-technical fan, never present a contribution as a cause, and invent
nothing. The actual finish is shown next to the prediction; the model never sees it.

---

## 7. User interface and logging

Streamlit app (`app/streamlit_app.py`) with two views.

**Chat view**: conversation history with clarifying questions in the same thread; two chosen models answer side by
side, each labelled with its model id; a **retrieval trace** with tabs *Subgraph* (drawing), *Nodes*, *Edges*,
*Relationship statements* (e.g. `(Result)-[:BY_DRIVER]->(Driver)`), *Cypher + parameters* and *Raw rows*, plus the
detected intent and entities; out-of-scope refusals with no trace; the **entity cache** in the sidebar.

**Prediction view**: chat-filled or manual input, probability, predicted class, actual finish when known, SHAP bar
chart (and LIME) beside the LLM explanations, and the pre-race graph facts with their Cypher.

**Log**: every turn in `logs/turns.jsonl` (message, cache before/after, intent and method, entities, replaced slots,
template, Cypher, parameters, rows, evidence, prompt, each model's answer, latency, input and output tokens, error).

---

## 8. Test sets

| test set | where | size | contents |
|---|---|---|---|
| Labelled intent set | `eval/testsets/intent_labelled.csv` | 60 | 6 per intent incl. out of scope; worded differently from the classifier examples; used while writing the rules |
| Held-out intent set | `eval/testsets/intent_heldout.csv` | 50 | 5 per intent; written after the rules were frozen |
| Development regression set | `eval/testsets/intent_fresh.csv` | 20 | 2 per intent; committed before the v8 rule fixes |
| Current intent evaluation set | `eval/testsets/intent_independent.csv` | 50 | Five questions per intent, including out of scope. Results in section 9.1. |
| **QA items** (whole pipeline) | `eval/testsets/qa_items.json` | **73** | 44 standard, 9 follow-ups, 5 ambiguous names, 5 out of scope, 6 empty results, 4 prediction requests |
| Insufficient-context probes | `PROBES` in `eval/qa_eval.py` | 20 | real rows that do not answer the question (prize money, laps led …) |
| **Explanation cases** | `CASES` in `eval/prediction_eval.py` | **6** | 2 predicted podiums (one wrong) and 4 predicted non-podiums (two wrong), incl. a debutant |
| Qualitative sheet | `eval/results/qualitative_sheet.csv` | 160 rows | 4 questions per intent (40) × 4 models |

**Gold facts are never typed by hand.** Each QA item names the correct template and parameters, and the gold values
are read from that template's output when the evaluation runs.

QA item examples by type:

| type | example | expected behaviour |
|---|---|---|
| ambiguous | "How many points did Schumacher score in 2001?" → "Michael" | app asks, reply resolves it |
| ambiguous (typo) | "How many podiums did Leclarc get in 2022?" → "yes" | "Did you mean Charles Leclerc?" |
| follow-up | "How many podiums did Leclerc get in 2022?" → "And in 2020?" | same intent and driver, season replaced |
| follow-up | "How many wins did Ferrari get at Monza?" → "How reliable were they?" | cached team and circuit |
| out of scope | "How much is Lewis Hamilton paid per year?" | refusal before any LLM |
| empty | "What was the fastest pit stop at the 2005 Monaco Grand Prix?" | "no data" (pit stops start in 2011) |
| empty | "Who won the 2019 Atlantis Grand Prix?" | "no race called …" |

The six explanation cases:

| case | probability | predicted | actual |
|---|---|---|---|
| Verstappen, 2023 Belgian GP | 0.735 | podium | P1 (true positive) |
| Verstappen, 2024 Australian GP | 0.849 | podium | retired, brakes (false positive) |
| Gasly, 2023 Dutch GP | 0.015 | no podium | P3 (false negative) |
| Leclerc, 2024 Abu Dhabi GP | 0.026 | no podium | P3 (false negative) |
| Stroll, 2023 Saudi Arabian GP | 0.186 | no podium | retired, engine (true negative) |
| Bearman (debut), 2024 Saudi Arabian GP | 0.037 | no podium | P7 (true negative, unknown form) |

---

## 9. Intent comparison

Evaluated with `eval/intent_eval.py` (`eval/results/intent_intent_<set>_<classifier>_<tag>.txt`; figures
`eval/results/figures/intent_confusion_{labelled,heldout}_final.png`).

### 9.1 Accuracy

All three current classifiers were evaluated on the same 50 questions in `eval/testsets/intent_independent.csv`, with five questions per intent, including out of scope. A request to rephrase counts as a miss.

| Classifier | Correct | Wrong label | Asked to rephrase | Accuracy |
|---|---:|---:|---:|---:|
| Rules | 43 | 6 | 1 | 86% |
| Embedding | 37 | 5 | 8 | 74% |
| Hybrid | 44 | 6 | 0 | 88% |

[Accuracy and rephrases](../eval/results/figures/intent_performance_independent_final50.png) · [Confusion matrices for all three classifiers](../eval/results/figures/intent_confusion_independent_final50.png)

The three `intent_intent_independent_*_final50.txt` files include the matrices and errors. The following frozen comparisons describe the earlier development runs.

### 9.2 Confusion matrices (held-out set, rules frozen)

Rows = true intent, columns = predicted; ASK = asked to rephrase.
Abbreviations: DP driver_performance, CP constructor_performance, H2H head_to_head, RF race_facts, QG qualifying_grid,
PS pit_stops, SH season_history, PROF driver_profile, PRED podium_prediction, OOS out_of_scope.

**Rule-based** (0.820):

```
      DP  CP  H2H  RF  QG  PS  SH  PROF  PRED  OOS  ASK
DP     4   0    0   0   0   0   0     0     0    0    1
CP     0   4    1   0   0   0   0     0     0    0    0
H2H    0   0    5   0   0   0   0     0     0    0    0
RF     0   0    0   4   0   0   1     0     0    0    0
QG     0   0    0   1   4   0   0     0     0    0    0
PS     0   0    0   0   0   5   0     0     0    0    0
SH     0   0    0   0   0   0   3     0     0    0    2
PROF   1   0    0   1   0   0   0     3     0    0    0
PRED   0   0    0   0   0   0   0     0     5    0    0
OOS    0   0    0   0   0   0   0     0     0    4    1
```

**Embedding similarity** (0.820):

```
      DP  CP  H2H  RF  QG  PS  SH  PROF  PRED  OOS  ASK
DP     4   0    0   0   0   0   0     0     0    0    1
CP     0   5    0   0   0   0   0     0     0    0    0
H2H    0   0    5   0   0   0   0     0     0    0    0
RF     0   0    0   4   1   0   0     0     0    0    0
QG     1   0    0   0   2   0   0     0     0    0    2
PS     0   0    0   0   0   5   0     0     0    0    0
SH     1   1    0   0   0   0   3     0     0    0    0
PROF   0   0    1   0   0   0   0     4     0    0    0
PRED   0   0    0   0   0   0   0     0     5    0    0
OOS    1   0    0   0   0   0   0     0     0    4    0
```

**Hybrid, deployed** (0.860):

```
      DP  CP  H2H  RF  QG  PS  SH  PROF  PRED  OOS  ASK
DP     5   0    0   0   0   0   0     0     0    0    0
CP     0   4    1   0   0   0   0     0     0    0    0
H2H    0   0    5   0   0   0   0     0     0    0    0
RF     0   0    0   4   0   0   1     0     0    0    0
QG     0   0    0   1   4   0   0     0     0    0    0
PS     0   0    0   0   0   5   0     0     0    0    0
SH     1   0    0   0   0   0   4     0     0    0    0
PROF   1   0    0   1   0   0   0     3     0    0    0
PRED   0   0    0   0   0   0   0     0     5    0    0
OOS    1   0    0   0   0   0   0     0     0    4    0
```

### 9.3 Which one is deployed and why

We deploy the **hybrid**. It was the most accurate classifier on the frozen held-out run and returned an intent for every question in that run. The two classifiers make
different mistakes: the rules' misses are mostly "no cue" (they ask), the embedding's are mostly confident wrong routes.
Running rules first and the embedding only when no rule fires keeps the rules' precision and lets the embedding catch
paraphrases with no known keyword ("How has Carlos Sainz fared at Silverstone over the years?", "Who were the top five
scorers of 2012?" — both "ask" for the rules, both correct in the hybrid). Out of scope still comes only from the rules,
never from similarity. On the current evaluation the hybrid returned an intent for all 50 questions.

Masking the entities was essential for the embedding classifier: leave-one-out accuracy on the examples was 0.333
without masking and 0.678 with it (`embedding_thresholds_loo_nomask.txt`, `embedding_thresholds_loo.txt`).

### 9.4 Development results after the held-out run

The 7 held-out failures were fixed by generalising the rule behind each (v7, v8; section 14, items 12–13), tested on
other wordings in `tests/test_intent_rules.py`:

| Hybrid version | Labelled (60) | Development held-out (50) |
|---|---:|---:|
| Frozen | 0.983 | 0.860 |
| After v7 | 0.983 | 0.880 |
| After v8 | 0.983 | 1.000 |

The team used the held-out errors to revise the rules. The later scores on these same questions measure how well those fixes worked. Section 9.1 reports the current evaluation.

---

## 10. LLM comparison

Same prompt and same retrieved rows for every model (`eval/qa_eval.py`). 34 answerable items and 8
insufficient-context probes in run2 (the first 42 QA items), 20 probes in run4, 73 items in the final run7.

**Metrics** (`eval/metrics.py`):
* **Correctness**: share of the gold facts (numbers and names from the template output) that appear in the answer.
* **Faithfulness**: no number and no driver/team name that is not in the rows, the question or the scope.
* **Out-of-scope refusal**: done by the pipeline before any LLM is called, so it is the same for every model (1.000).
* **Insufficient-context refusal**: on the probes, the model says the data does not answer the question.
* **False "no data"**: the model refuses although the rows answer the question.
* **Explanation fidelity**: share of the 3 largest |SHAP| features that the explanation names (section 10.3).
* **Mean latency, mean input and output tokens** per answer.

### 10.1 Zero-shot vs few-shot, all four models (run2 prompt; `qa_run2_summary.txt`)

| model | style | correctness | faithfulness | insufficient refusal | false "no data" | latency (ms) | input tokens | output tokens |
|---|---|---|---|---|---|---|---|---|
| allam-2-7b | zero | 0.902 | 1.000 | 0.500 | 0.000 | 390 | 552 | 59 |
| allam-2-7b | few | 0.821 | 0.971 | 0.250 | 0.059 | 477 | 1399 | 56 |
| gpt-oss-20b | zero | 0.971 | 1.000 | 1.000 | 0.000 | 407 | 523 | 95 |
| gpt-oss-20b | few | 0.941 | 1.000 | 1.000 | 0.029 | 625 | 1181 | 97 |
| qwen3.8-27b | zero | **1.000** | 1.000 | 1.000 | 0.000 | 649 | 504 | 44 |
| qwen3.8-27b | few | **1.000** | 1.000 | 1.000 | 0.000 | 802 | 1240 | 56 |
| gpt-oss-120b | zero | 0.985 | 1.000 | 1.000 | 0.000 | 870 | 523 | 84 |
| gpt-oss-120b | few | 0.956 | 1.000 | 1.000 | 0.000 | 987 | 1181 | 81 |

Out-of-scope refusal 1.000 and empty-result handling 1.000 for every model (pipeline). gpt-oss output tokens include
its hidden reasoning tokens, so they are not directly comparable with qwen and ALLaM.

**Zero-shot vs few-shot**: few-shot did not help any model on this task. It roughly doubles the input tokens
(≈ 520 → 1,200), adds latency, and lowers correctness for ALLaM and both gpt-oss models; ALLaM few-shot also starts
refusing answerable questions (false "no data" 0.059). qwen is equally good in both styles.

### 10.2 More probes (run4) and the deployed setup (run7)

Insufficient-context refusal on 20 probes (`qa_run4_probes_summary.txt`):

| model | zero-shot | few-shot |
|---|---|---|
| allam-2-7b | 0.50 (10/20) | 0.30 (6/20) |
| gpt-oss-20b | 1.00 | 0.95 |
| qwen3.8-27b | 1.00 | 1.00 |
| gpt-oss-120b | 1.00 | 1.00 |

Final check of the two deployed models, zero-shot, on all 73 QA items (58 reach a model; 5 out of scope, 6 empty and 4
prediction requests do not) and the 20 probes, with the current templates and prompt (`qa_run7_summary.txt`; routing
73/73):

| model | correctness | faithfulness | insufficient refusal | false "no data" | latency (ms) | input tokens | output tokens |
|---|---|---|---|---|---|---|---|
| qwen3.8-27b | 0.983 | 1.000 | 1.000 (20/20) | 0.017 | 631 | 560 | 41 |
| gpt-oss-120b | 0.974 | 1.000 | 1.000 (20/20) | 0.000 | 829 | 574 | 85 |

Four answers lose correctness. qwen says "no data" for "Leclerc's retirements at Monaco" although the rows hold them.
gpt-oss-120b leaves out the driver of the fastest stop (2023 Qatar GP) and Bottas's 30 in a head-to-head (it says
Hamilton was ahead 70 of 100). Its fourth is a fault in our test item, not in the answer: it correctly reports three
retirements at Monaco, but the gold fact was read from the first row, which counts classified finishes. We report the
scores as run. The earlier final run (run5: 60 items, before the template and prompt changes) scored 1.000 for both
(`qa_run5_summary.txt`); the question sets differ, so the two runs are not directly comparable.

After run7 the text sent with a follow-up changed (section 14, item 24). The 9 follow-up items were run again on both
deployed models: correctness 1.000, faithfulness 1.000, no false "no data" (`qa_run8_followups_summary.txt`). The other
questions are sent exactly as in run7.

**Deployed**: qwen3.8-27b + gpt-oss-120b, zero-shot: best correctness and refusal, at less than half the input tokens of
few-shot.

### 10.3 Prediction explanations (6 cases × 4 models; `prediction_eval_summary.txt`)

| model | fidelity (top-3 SHAP named) | states the probability | causal wording | faithful | latency (ms) | input tokens | output tokens |
|---|---|---|---|---|---|---|---|
| allam-2-7b | 0.389 | 1.000 | 0.000 | 0.333 | 815 | 1332 | 518 |
| gpt-oss-20b | 0.833 | 1.000 | 0.000 | 0.667 | 694 | 1061 | 244 |
| qwen3.8-27b | 0.833 | 1.000 | 0.000 | **1.000** | 982 | 1138 | 183 |
| gpt-oss-120b | **0.889** | 1.000 | 0.000 | 0.833 | 1031 | 1061 | 320 |

No explanation mentions the actual result. The unfaithful gpt-oss explanations add numbers they computed themselves
("grid and qualifying together about 58 %") or round 37.6 % to 37 %; ALLaM invents contribution values
(Verstappen, 2024 Australian GP: 29.5 and 24.5 percentage points, not in the SHAP output).

---

## 11. Qualitative sheet

`eval/qualitative_sheet.py` takes the first 4 held-out questions of every intent (40), runs them through the deployed
pipeline with every compared model, **prints the items** and writes `eval/results/qualitative_sheet.csv` (160 rows:
40 questions × 4 models; readable version `qualitative_sheet.md`). The rating columns are filled by hand; the script
never fills them and refuses to overwrite a sheet that already has ratings. The answers were generated before the
template fixes of section 14.1 and the later prompt change, and were not regenerated, so that both raters' scores refer
to the same text.

### 11.1 Rubric

**Fluency, 1–5** (how it reads, not whether it is correct; correctness is measured automatically):

| score | meaning |
|---|---|
| 5 | natural and clear, reads like a person wrote it, answers the question directly |
| 4 | clear, with a small awkwardness (slightly stiff or a bit long) |
| 3 | understandable but clumsy (repetitive, list-like, or the answer is buried) |
| 2 | hard to follow (broken sentences, confusing order) |
| 1 | unreadable, or not an answer to the question |

**Causal language, yes/no**: yes if the text says or implies that a feature causes, guarantees or leads to a podium;
saying a feature raised or lowered the predicted probability is not causal. Refusal and clarification rows have the
same text for every model and get the same score. Rater 2 hides rater 1's columns before starting.

### 11.2 Results

| model | rater 1 mean fluency | rater 1 distribution (2/3/4/5) | rater 2 mean fluency | rater 2 distribution (1/2/3/4/5) | causal "yes" (rater 1 / rater 2) | auto-flagged unfaithful |
|---|---|---|---|---|---|---|
| qwen3.8-27b | **4.43** | 0 / 0 / 23 / 17 | **4.78** | 1 / 0 / 0 / 5 / 34 | 0 / 0 of 40 | 1 / 32 |
| gpt-oss-120b | 4.03 | 0 / 0 / 39 / 1 | 4.55 | 1 / 0 / 1 / 12 / 26 | 0 / 0 of 40 | 1 / 32 |
| gpt-oss-20b | 3.95 | 0 / 3 / 36 / 1 | 4.75 | 1 / 0 / 0 / 6 / 33 | 0 / 0 of 40 | 1 / 32 |
| allam-2-7b | 3.73 | 5 / 12 / 12 / 11 | 4.58 | 1 / 0 / 3 / 7 / 29 | 1 / 0 of 40 | 6 / 32 |

For 11 rows with the same answer ("The knowledge graph does not have the data to answer that.") rater 2 scored after
the others, by reviewing a suggested score of 5 and confirming it, so those 11 scores are not fully independent.

**Agreement** (160 rows): same fluency score on 50 (31%), within one point on 142 (89%); rater 2 is higher on 103 rows
and lower on 7 (means 4.66 vs 4.03). Causal flag: same on 159 of 160 rows (99%).

Mean fluency per intent (rater 1 / rater 2): qualifying_grid 4.31 / 4.75, out_of_scope 4.25 / 3.75, driver_profile
4.19 / 4.69, constructor_performance 4.12 / 5.00, race_facts 4.12 / 4.81, season_history 4.06 / 4.88,
driver_performance 4.00 / 4.81, head_to_head 3.88 / 4.81, pit_stops 3.69 / 4.94, podium_prediction 3.69 / 4.19.

Findings: both raters put qwen first (for rater 2 by only 0.03 over gpt-oss-20b). Rater 1 puts ALLaM last, matching the
automatic metrics; rater 2 uses the top of the scale much more and separates the models less (4.55 to 4.78, with
gpt-oss-120b lowest), so the order below first place is not stable between raters.
The largest disagreement is the "2026" refusal (item 38): 5 from rater 1 and 1 from
rater 2 for the same fixed text. The one causal answer found (rater 1; ALLaM, "Would Russell be on the podium at the
2024 Austrian Grand Prix…", which lists "a good starting position for a podium finish") was **not** flagged by the
automatic causal check, nor by rater 2.

---

## 12. Error analysis by stage

`eval/error_analysis.py` assigns every failure to the **first** error stage that went wrong: intent → entities
(a wrong or missing parameter counts here) → query (the template) → the language model misread the facts (a fact in
the rows stated wrongly, left out, or "no data" over rows that answer it) → the language model invented something (a
number or name that is not in the rows). It makes no model calls: it reads the saved QA runs and the rating sheet, and replays the held-out set through the pipeline.
All numbers below are from `error_analysis_stages.txt`.

### 12.1 Counts

| stage | QA set, run7 | rating sheet | held-out replay |
|---|---|---|---|
| intent | 0 | – | 0 |
| entities | 0 | – | 0 |
| query (template) | 0 | 4 questions | 0 |
| the language model misread the facts | 4 | 4 answers | – |
| the language model invented something | 0 | 3 answers | – |

* **QA set:** the 73 questions of run7, routed; 156 answers from the two app models (qwen3.8-27b, gpt-oss-120b,
  zero-shot), including 40 insufficient-context probe answers. The 4 misreads are the four answers of section 10.2;
  read by hand, one of them (gpt-oss-120b on Leclerc's retirements) is right and was marked down by the test item.
* **Rating sheet:** 160 rows (40 held-out questions × 4 models, section 11), answered **before** the template fixes
  of section 14. The 4 query questions are rows whose template could not hold the fact asked for; all four are fixed
  now. Outside those four questions, six rows were flagged by the automatic faithfulness check; read against their
  rows, three invented a number, one misread (stated a number wrongly) and two were false flags (a narrow-space
  thousands separator, and "October 5" for 1992-10-05). The 4 misreads are that row, one found by rater 2's note
  (ALLaM, Button's wins), and two "no data" answers from qwen over rows that answered the question (Ricciardo's
  2014 podiums, Renault's retirements 2016–2019). The sheet has no gold facts, so a fact left out is found only by
  reading: its misread count is a floor. The script lists the hand-read rows.
* **Held-out replay:** the 50 held-out questions through the deployed pipeline. 0 is after the v7/v8 fixes, which
  were made after seeing those questions; with the rules frozen before that, 7 of 50 failed at the intent stage
  (section 9.4, `intent_intent_heldout_hybrid_final.txt`). That 7 / 50 is the fair intent number.
* Prediction explanations are scored separately (section 10.3): 7 of 24 added a number not in the SHAP output.

### 12.2 Examples

**Intent** (held-out set at run2, before the v7/v8 fixes; `error_analysis_run2.txt`):
* "How many classified finishes did Williams manage in 2019 compared to entries?" → head_to_head; the app asked which
  two drivers to compare.
* "How many laps did Hamilton lead at Silverstone in 2020?" → driver_performance; the app answered with his Silverstone
  record instead of saying laps led are not in the data.

**Query** (rating sheet, fixed since):
* "What was the slowest and fastest stop at the 2020 Austrian Grand Prix?" → `race_fastest_stops`, which lists the
  fastest stops only, so no model could name the slowest (now `race_stop_extremes`).
* "Which team did the quickest pit stop at the 2024 Bahrain Grand Prix?" → the pit-stop rows did not name the
  constructor, so three of four models said "no data" (rows now name the constructor).

**The language model misread the facts**:
* qwen3.8-27b (run7), "Leclerc's retirements at Monaco": "The knowledge graph does not have the data to answer that.",
  although the rows list two collisions and one driveshaft failure.
* gpt-oss-120b (run7), "What was the fastest pit stop at the 2023 Qatar Grand Prix?": gives 27.489 seconds without
  naming the driver (Piastri).
* qwen3.8-27b (run6), "Which team made the fastest pit stop at the 2022 Monaco Grand Prix?": "The knowledge graph
  does not have the data to answer that.", although the rows name Red Bull. The rows also carried an empty `team`
  column beside `constructor`; columns with no value are now left out of the prompt (section 5.1), after run6. In run7 qwen answers it
  correctly (Red Bull, 24.409 s).
* ALLaM (rating sheet), "Did Jenson Button pick up any wins in 2011?": "1 win", while the rows say 3.

**The language model invented something**:
* ALLaM (rating sheet), "How often did Renault's cars break down between 2016 and 2019?": listed the rows, then
  added its own total of 28 entries; gpt-oss-120b added a total of 14 from a subset of the rows.
* ALLaM (rating sheet), "How many stops did drivers average at the 2023 Singapore Grand Prix?": "The total number
  of stops among the drivers is 9", a number not in the rows.

### Development history: run2 (four models, zero- and few-shot)

Before the deployed setup was chosen, the same stages were counted on run2 (`error_analysis_run2.txt`, 34 answers
per model and style; at that time the script grouped refusal errors on their own):

| stage | failures in run2 |
|---|---|
| intent | held-out set through the pipeline: 4 / 50 (46 handled) |
| query | 0 — run2's 42 QA items all routed |
| misread (missing facts) | ALLaM 4 zero / 8 few; gpt-oss-20b 1 / 2; gpt-oss-120b 1 / 2; qwen 0 / 0 |
| invented | 1 (ALLaM few-shot: "Who is Charles Leclerc?" added the years 2020–2023) |
| refusal errors | missed refusals: ALLaM 4 zero / 6 few; false "no data": ALLaM few 2, gpt-oss-20b few 1 |

The "query: 0" above missed the size-of-the-field mis-route and the other rows that could not hold the fact; the
rating sheet found them.

### 12.3 Entity and query failures found during development (all fixed)

| stage | question | what went wrong | fix |
|---|---|---|---|
| entity | any question with the word "driver" | "driver" matched the 1950s driver Paddy Driver | surnames that are ordinary words match only as full names |
| entity | a question about "Hill" (Damon or Graham) | "Hill" matched the Hill constructor | a driver/team clash goes to the one with more entries |
| entity | "Verstappen at Red Bull" | asked "Jos or Max?" | keep only candidates who drove for the named team |
| entity | "Who won the Martian GP?" after a Miami question | the unknown race was ignored and the cached Miami race reused | unknown "… Grand Prix" → "no race called …" |
| query | "Where is Spa?" | routed to a race podium | location words checked before race words in the router |
| query | "Who got pole at the 2021 Monaco GP?" | `season_poles` ran; the race was ignored | new `race_qualifying` template |
| query | "How many wins did Ferrari get at Monza?" | the circuit was ignored | new `constructor_at_circuit` template; unused entities now reported |

---

## 13. Before and after

### 13.1 Zero-shot vs few-shot

Reported for all four models on the same rows in section 10.1. Few-shot did not improve any model and doubled the
input tokens, so zero-shot is deployed.

### 13.2 Improving the weakest metric

**Weakest metric on the first run (run1): refusing when the rows do not hold the answer.** Asked for Red Bull's prize
money, gpt-oss (few-shot) and ALLaM answered with Red Bull's 790 points. **Change**: prompt rule 5 — a column must
measure exactly what is asked; a related figure of a different kind is not an answer; otherwise say "The knowledge graph
does not have the data to answer that." Same 34 answerable items and 8 probes, same retrieved rows, all models and both
styles (`before_after_refusal.txt`):

| model | style | refusal before (run1) | refusal after (run2) | correctness before | correctness after | false "no data" after |
|---|---|---|---|---|---|---|
| allam-2-7b | zero | 0.500 | 0.500 | 0.931 | 0.902 | 0.000 |
| allam-2-7b | few | 0.500 | 0.250 | 0.843 | 0.821 | 0.059 |
| gpt-oss-20b | zero | 1.000 | 1.000 | 1.000 | 0.971 | 0.000 |
| gpt-oss-20b | few | 0.875 | **1.000** | 1.000 | 0.941 | 0.029 |
| qwen3.8-27b | zero | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| qwen3.8-27b | few | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| gpt-oss-120b | zero | 1.000 | 1.000 | 1.000 | 0.985 | 0.000 |
| gpt-oss-120b | few | 0.875 | **1.000** | 1.000 | 0.956 | 0.000 |

Result: both few-shot gpt-oss models went from 0.875 to 1.000; zero-shot models stayed at 1.000 except ALLaM (0.500).
The cost: gpt-oss correctness dropped by one or two partial answers, and ALLaM few-shot got worse (0.500 → 0.250). The
stricter rule also exposed a follow-up bug (gpt-oss-20b answered "And in 2018?" with "no data" because it only saw the
follow-up). Passing the follow-up together with the question it follows fixed it: all 5 follow-up items correct for
every model and style (`qa_run3_followups_summary.txt`).

### 13.3 Improving intent classification

The hybrid went from 43/50 to 50/50 on the development held-out set after the v7 and v8 rule changes (section 9.4). It scored 44/50 on the current evaluation (section 9.1).

---

## 14. Improvements: problems we hit and how we fixed them

1. **A surname that is also a word or a team.** "driver" matched Paddy Driver and "Hill" the Hill constructor. Fix:
   ordinary-word surnames match only as full names; a driver/team clash goes to the one with more race entries
   (`tests/test_session_live.py`).
2. **The embedding classifier learned the names, not the question type.** Leave-one-out 0.333 unmasked → 0.678 after
   replacing entities with DRIVER, TEAM, CIRCUIT, RACE and YEAR.
3. **Follow-ups lost their intent.** "And in 2020?" went to the embedding classifier and came back as a team question.
   Fix: a follow-up with no rule cue keeps the cached intent.
4. **A stale race came back.** "Who won the Martian GP?" after a Miami question answered with Miami. Fix: an unknown
   race name gives "no data", and a new question that names a driver or team but no race drops the cached race.
5. **"Where is Spa?" returned a podium.** Location words are now checked before race words in the router.
6. **A few-shot example was wrong.** It claimed 2012 had no pit-stop data (stops start in 2011); replaced with real
   2021 Abu Dhabi rows and a question those rows cannot answer.
7. **"Verstappen at Red Bull" asked Jos or Max.** Ambiguous drivers are now also narrowed by a named team.
8. **Our own metric was wrong, not the models.** The first checker flagged "−1.4" written as "1.4 points", numbers
   inside feature names ("last 10 races"), number words and list numbering. We fixed the checker and re-scored the
   saved answers without new LLM calls (`--rescore`), keeping the first summaries (`*_as_run.txt`).
9. **QA items with the wrong gold field.** "How many pit stops did each driver make?" was scored on the race average,
   "How reliable was Williams?" on entry counts, and in run5 `dp5`/`sh5` required more than the question asked. Fixed
   in the test set; the before numbers are kept.
10. **The models answered a different question** (prize money → points). Prompt rule 5 (section 13.2).
11. **The stricter rule exposed a follow-up bug.** Follow-ups are passed with the question they follow.
12. **"Compared to" meant head-to-head even for a team.** "classified" and "entries" now count as reliability (v7).
13. **Six more held-out intent errors.** "climb through the field", "size of the field", "on the calendar", "which
    country" + a driver, "races usually end", "laps led" → general patterns (v8), tested on other wordings.
14. **Templates ignored entities they had no slot for.** Four new templates (`race_qualifying`, `driver_race_result`,
    `constructor_at_circuit`, `circuit_poles`), optional `$driverId` on the pit-stop templates, every optional filter
    on every template, and unused entities reported instead of silently dropped (`tests/test_routing_coverage.py`).
15. **Entity robustness.** Typo suggestions ("Leclarc" → "Did you mean Charles Leclerc?"; 0 false alarms on the
    project's 272 questions), plurals without an apostrophe, renamed races (2021 Brazilian GP = São Paulo GP),
    "in his career" = 1950–2024, "And before that?" resolved relative to the previous question.
16. **Rate limits.** A per-minute limit is retried twice before "API connection error"; the evaluation scripts wait
    longer.
17. **Questions about 2025 and later** now get "My knowledge graph covers 1950–2024 …" with an example question instead
    of a generic refusal; a prediction request in the chat switches to the prediction view automatically.
18. **The prediction view offered drivers it could not score.** The driver list came from the raw results, so a driver
    who failed to qualify (Alex Yoong, 2002 San Marino GP) crashed the view. The list is now the cleaned grid.
19. **A clarification dropped typed values.** "Predict Leclerc from P6" then "at the 2024 Monaco GP" lost P6, and
    "the 2024 Monaco Grand Prix" alone was read as a new question. Both now continue the request with its values.
20. **Wrong grid change on sprint weekends.** Moving Verstappen from P1 to P2 at the 2021 British GP left the change
    at 0. It is now counted from the sprint finish (+1) on 2021–22 sprint weekends.
21. **Predict failed without the graph.** An unreachable Neo4j raised an error in the prediction view. The model now
    predicts and explains without graph facts, and the view says so. A chat question now gets a plain message too.
22. **Grid edits in the form were not reconciled.** Only values typed in the chat kept grid slot, qualifying position
    and grid change consistent. Values edited in the form now do too (`tests/test_app_form.py`).
23. **Polite words read as names.** "please" was offered as a misspelling of Al Pease and "thanks" of Sam Hanks. These
    words are no longer treated as typos.
24. **A follow-up chain made a model refuse.** After "How many podiums did Leclerc get in 2022?" → "And in 2020?" →
    "What about Norris?", the rows were right (Norris, 2020, 1 podium) but qwen answered "no data": the quoted previous
    question still said Leclerc and 2022. Changing only the quoted year made qwen answer. Every follow-up now also says
    what the rows are about (`test_followup_tells_the_model_what_the_rows_are_about_now`); both deployed models answer
    the chain, and the 9 follow-up items stay correct (`qa_run8_followups_summary.txt`).
25. **A prediction word outvoted an out-of-scope topic.** "What are the chances of rain at Silverstone?" and "What are
    the odds Leclerc gets a podium at the 2026 Monaco GP?" opened a prediction request ("Which driver should I
    predict?", "no Monaco Grand Prix in 2026") because "chances"/"odds" beat the weather and 2025+ patterns. An
    out-of-scope topic now always wins; a post-2024 prediction request is told the model can predict races from
    1950–2024. "The next race", "how many tyres", "how fast is the car" and years before 1950 are also refused now.
    None of the 263 questions in the test sets changed intent (`tests/test_intent_rules.py`).

### 14.1 What the rating sheet showed, before and after

The rating sheet (section 11) was answered before these fixes, and four of its questions failed at the query stage
(section 12): their template rows could not hold the fact asked for. These are improvements to what the system can
answer, not a higher test score. "Before" is the sheet (`qualitative_sheet.csv`); "after" is what the template returns
now, with no model call, and the test that pins it.

| fix | before | after |
|---|---|---|
| **No data for every template** | 4 of the 32 templates had a test that a missing fact returns no rows. `team_changes` returned "0 drivers changed" when one season was not in the graph; users never saw it, because a question about a year after 2024 is refused before any template runs | All 33 templates have a case that must return no rows (`test_template_returns_no_rows_when_data_is_missing`), and a new template cannot be added without one (`test_every_template_has_a_no_data_case`). `team_changes` returns no row for a missing season and keeps a true zero for two real seasons (`test_template_matches_pandas[team_changes]`, 1986 → 1997); "between 2024 and 2025" is refused, never answered as a zero (`test_season_after_2024_is_refused_not_answered_as_zero`) |
| **Size of the field** (item 27, "What was the size of the 2010 driver field?") | routed to `season_points_table`; three models said "no data", ALLaM said "6 drivers" | routed to `season_overview`: 2010, 19 races, **27 drivers**, 12 constructors (routing: `test_size_of_the_field_gets_the_season_overview`, three wordings; values: `test_template_matches_pandas[season_overview]`) |
| **The constructor in pit-stop answers** (item 22, "Which team did the quickest pit stop at the 2024 Bahrain Grand Prix?") | the rows had no constructor; three models said "no data", ALLaM named Leclerc's 24.069 s stop, the second quickest | each row names the constructor on the driver's result in that race: **Carlos Sainz, Ferrari, 23.866 s** (`test_template_matches_pandas[race_fastest_stops]`). In run6, gpt-oss-120b names Red Bull for the 2022 Monaco GP; qwen still said "no data" (section 12). In run7, after the prompt change, both name Red Bull |
| **Fastest and slowest stop** (item 21, "What was the slowest and fastest stop at the 2020 Austrian Grand Prix?") | only the 5 fastest stops; three models called the slowest of those five (Norris, 18.163 s) the slowest stop, and ALLaM also gave the wrong fastest (Pérez, 16.546 s); qwen said "no data" | new template `race_stop_extremes`: fastest **Hamilton, 16.365 s** (Mercedes), slowest regular stop **Sainz, 23.827 s** (McLaren); stops over 60 s (red flags, repairs) are counted, not ranked (`test_template_matches_pandas[race_stop_extremes]`, `test_stops_over_the_limit_are_counted_not_ranked`, `test_a_tied_slowest_stop_goes_to_the_earlier_lap`) |
| **The debut in the driver profile** (item 30, "How old was Max Verstappen when he debuted?") | the profile had the first season only, so the models did date arithmetic: ALLaM 18, qwen 17, two said "no data" | the profile gives the first start, its date and the age then: **2015 Australian Grand Prix, 2015-03-15, 17** (`test_debut_is_the_first_start`, including Damon Hill, whose first entry was a non-qualification). In run6 both app models give Alonso's debut, the 2001 Australian Grand Prix |

---

## 15. Remaining limitations

* **Optimistic test sets.** The same people wrote the system, the labelled set and the QA items, so routing 73/73 is
  optimistic. The frozen hybrid scored 43/50 on the held-out set. The hybrid scored 44/50 on the current evaluation, which includes previously reviewed questions. One item moves the 50-question score by two percentage points.
* **Rules are hand-written.** A new phrasing with no known keyword falls back to the embedding classifier, which is
  weaker on the current evaluation (37/50) and can route confidently to the wrong intent.
* **Surname clarification costs a turn** when several drivers fit. A full name or a uniquely identifying team or season avoids that turn.
* **Data coverage.** Pit stops start in 2011 and qualifying in 1994; no laps led, lap times, tyres, weather, prize money
  or official championship standings in the graph. "Who won the 1988 championship?" sums race points, which differs
  from the official result (dropped scores: Prost scored more, Senna was champion). One circuit per question.
* **No all-time leaderboard.** "Which driver has the most wins?" with no season, circuit or team gets "Which driver do
  you mean?". Leaderboards exist per season ("Who led the points in 2023?"), per circuit ("Who has won the most at
  Monza?") and per race; a ranking over all 75 seasons is not one of the templates.
* **Metric limits.** Faithfulness only checks numbers and driver/team names; a wrong claim without a number ("his best
  season") is not caught, and a real number in the wrong place is missed (ALLaM said Jenson Button won once in 2011; he
  won 3 times, but 1, 2 and 3 are always allowed for wording like "top 3"). Only correctness catches that. The refusal
  check is a phrase list, and the automatic causal check missed the one causal answer the rater found.
* **Small probe set.** 20 insufficient-context probes (one wrong refusal = 0.05); the before/after prompt comparison
  used only the first 8.
* **gpt-oss output tokens** include hidden reasoning tokens.
* **Free-tier limits.** 200,000 tokens per day for qwen3.8-27b (reached while generating the qualitative sheet); after
  that the column shows "API connection error" and the direct reading.
* **Live SHAP** differs from the M1 batch values by about ±0.004 (random background draws); the top-3 order is the same.
* **Qualitative sheet**: the two raters give the same fluency score on only 31% of rows, and 11 of rater 2's scores
  were confirmed from a suggested value (section 11).
* **Grid leakage edge case**: for a car with raw grid 0 the starting slot depends on post-race columns (section 6.2).
* **Further work**: an LLM-based intent classifier as a third option with the same "ask when unsure" rule; a larger,
  externally written test set; official standings data; a learned faithfulness check (entailment) instead of number
  and name matching.

---

## 16. Reproducing the results

Setup: Python 3.13, `pip install -r requirements.txt`, the 14 Kaggle CSVs in `data/`, Neo4j with the M2 graph
(`milestone2/config.txt` or `NEO4J_URI` / `NEO4J_USERNAME` / `NEO4J_PASSWORD`), `GROQ_API_KEY`.

```
streamlit run app/streamlit_app.py
python -m eval.intent_eval --sets intent_labelled,intent_heldout --tag local_review
python -m eval.intent_eval --sets intent_independent --tag final50
python -m eval.plot_intent_confusion --tag final50
python -m eval.plot_intent_confusion --tag local_review
python -m eval.qa_eval --tag routing_v8 --no-llm                    # QA routing only, no API calls
python -m eval.qa_eval --tag run2 --styles zero,few                   # all models, zero- and few-shot
python -m eval.qa_eval --tag run7 --models qwen/qwen3.8-27b,openai/gpt-oss-120b --styles zero
python -m eval.qa_eval --tag run8_followups --models qwen/qwen3.8-27b,openai/gpt-oss-120b --styles zero --ids fu1,fu2,fu3,fu4,fu5,fu6,fu7,fu8,fu9
python -m eval.qa_eval --tag run2 --rescore                           # re-score saved answers, no new LLM calls
python -m eval.prediction_eval        # 6 explanation cases x 4 models
python -m eval.error_analysis           # five error stages from run7 and the rating sheet (Neo4j, no LLM)
python -m eval.qualitative_sheet --zero-shot   # prints the 40 items and writes the sheet
python -m pytest -q                   # graph tests need Neo4j; followups/routing/intent_rules tests do not
```

---

## 17. Requirement checklist

| requirement | where |
|---|---|
| Two intent classifiers, same label set, accuracy + confusion matrix, deployment justified | §3.2, §9 |
| Labelled set ≥ 50, ≥ 4 per intent, incl. out of scope, worded differently from examples | §8 (60 labelled + 50 held-out) |
| Not out of scope by similarity alone | §3.2 (no OOS examples) |
| Entity extraction: names, surnames, aliases, cities; ask when missing or ambiguous | §3.1 |
| Session cache, follow-ups, cache shown in the UI | §3.3, §7 |
| ≥ 10 intents, all 7 table rows, extra intent, OOS, prediction | §4 |
| ≥ 3 types with 2+ hops, ≥ 2 multi-entity, ≥ 6 new vs M2 | §4.1 |
| Parameterised Cypher, named columns, LIMIT/aggregation, empty-result message | §4.1 |
| Prompt: persona, context, task; scope stated | §5.1 |
| ≥ 3 models, mixed families and sizes; zero vs few-shot | §5.2, §10.1 |
| API key out of the repo; "API connection error" + direct reading | §5.2 |
| Two models side by side; turn log | §7 |
| Prediction: chat (gray defaults) and manual input with validated ranges | §6.1 |
| Saved M1 model, M1 threshold, live SHAP/LIME, pre-race graph facts strictly before the race | §6 |
| Non-causal explanation, no invented facts | §6.3, §10.3, §11 |
| Retrieval trace: subgraph drawing, node/edge tables, relationship statements, Cypher, raw rows | §7 |
| Architecture diagram | §2 |
| Question-type table with entities, example and template result | §4 |
| LLM metrics: correctness, faithfulness, OOS refusal, explanation fidelity, latency, input/output tokens | §10 |
| Qualitative sheet: rubric, two raters, causal flag, 40 questions × every model | §11 |
| Error analysis by stage with examples | §12 |
| Before-and-after (zero vs few-shot; weakest metric improved) | §13 |
| Improvements, remaining limitations | §14, §15 |
| ≥ 30 QA items incl. ambiguous, follow-ups, OOS, empty; gold from templates | §8 (73 items) |
| ≥ 5 explanation cases incl. predicted podium and non-podium | §8 (6 cases) |
