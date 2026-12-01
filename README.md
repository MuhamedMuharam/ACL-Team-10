# Milestone 3 — PitWall, a Graph-RAG Formula 1 assistant

A Streamlit app that answers Formula 1 questions (1950–2024) from the Milestone 2 Neo4j knowledge graph and explains
podium predictions from the Milestone 1 model. The language model never writes queries and never sees anything except
the rows the graph returned.

```
question ──► entities + intent ──► session cache ──► router ──► Cypher template (parameters only) ──► Neo4j rows
                 (preprocessing/)      (session.py)   (retrieval/)                                         │
                                                                                                           ▼
             answer ◄── two LLMs side by side (llm/)  ◄── prompt: persona + rows + scope + task rules ◄────┘
             (if a call fails: "API connection error" + a direct reading of the rows)

prediction question ──► prediction view: pre-race features (prediction/) ──► saved M1 model ──► SHAP/LIME
                                         + pre-race graph facts (strictly before the race) ──► LLM explanation
```

## Repository map

| folder | milestone | what is in it |
|---|---|---|
| `milestone1/` | M1 | podium-prediction notebook, decisions log, report and outputs ([milestone1/README.md](milestone1/README.md)) |
| `milestone2/` | M2 | the script that builds the Neo4j knowledge graph, its CSVs and verification queries ([milestone2/README.md](milestone2/README.md)) |
| everything else | M3 | the assistant: the code folders under Layout, `models/` (the saved M1 model), `eval/`, `tests/`, `report/` (M3 report draft) |
| `data/` | M1 + M3 | the Kaggle CSVs (git-ignored; read by the M1 notebook and by the M3 app) |

Reading order for the M3 code follows one question: `app/streamlit_app.py` → `app/pipeline.py` → `preprocessing/` →
`retrieval/router.py` → `retrieval/templates.py` → `llm/prompts.py` → `llm/providers.py`. Predictions go
`app/pipeline.py` → `prediction/explainer.py` → `prediction/prerace_features.py`.

## How to run

1. Start Neo4j with the Milestone 2 graph (51,113 nodes, 163,510 relationships). Locally we use Docker:
   `docker start acl-neo4j`. Connection details are read from `milestone2/config.txt` (`URI`, `USERNAME`, `PASSWORD`),
   or from the environment variables `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`.
2. Data: put the Kaggle F1 CSVs (the same 14 files as Milestone 1) in a folder `data/` in the repo root. The entity
   extractor and the pre-race feature builder read them at start-up; the folder is git-ignored.
3. Install (Python 3.13): `python -m venv .venv && .venv/bin/pip install -r requirements.txt`
   (Windows: `py -3.13 -m venv .venv` then `.venv\Scripts\pip install -r requirements.txt`). scikit-learn must be
   1.9.1, the version that saved `models/podium_lr.joblib`.
4. LLM key (free Groq account): set `GROQ_API_KEY` in the environment, or create `llm_config.txt` in the repo root
   with the line `GROQ_API_KEY=...`. The file is in `.gitignore` and is never committed. Without a key the app still
   works and shows the direct reading of the rows.
5. Run: `.venv/bin/streamlit run app/streamlit_app.py` (Windows: `.venv\Scripts\streamlit run app/streamlit_app.py`)
   and open http://localhost:8501. The first start downloads the embedding model (BAAI/bge-small-en-v1.5).
6. Tests: `.venv/bin/python -m pytest -q` (Windows: `.venv\Scripts\python -m pytest -q`); the graph tests need Neo4j
   running, `tests/test_followups_offline.py` and `tests/test_routing_coverage.py` do not.

The model file is already in `models/`. To rebuild it from the M1 data and check it against the M1 numbers:
`.venv/bin/python scripts/export_model.py`. The app never retrains anything.

## Layout

| folder | what it does |
|---|---|
| `preprocessing/` | entity extraction (`entities.py`), rule-based and embedding intent classifiers (`intent_rules.py`, `intent_embed.py`, `intent.py`), session cache (`session.py`) |
| `retrieval/` | Neo4j connection (`kg.py`), the 32 parameterised Cypher templates and their evidence queries (`templates.py`), router (`router.py`), a pandas version of every template for cross-checking (`pandas_reference.py`) |
| `llm/` | prompts (`prompts.py`), Groq calls (`providers.py`), the no-LLM direct reading (`fallback.py`) |
| `prediction/` | M1 cleaning and features (`m1_features.py`), the pre-race feature builder (`prerace_features.py`), model + SHAP/LIME + explanation (`explainer.py`) |
| `app/` | the pipeline that ties a turn together (`pipeline.py`) and the Streamlit app (`streamlit_app.py`) |
| `eval/` | test sets, evaluation scripts and their saved results (`eval/results/`) |
| `scripts/` | `export_model.py`: rebuilds the M1 model from `data/` and saves it to `models/` |
| `models/` | saved pipeline, threshold, valid input ranges, SHAP background, global importance |
| `report/` | the M3 report draft (`m3_sections_draft.md`) |
| `tests/` | tests: leakage, templates vs pandas, conversation flows, explainer |

## The graph schema is unchanged

Labels: Driver, Constructor, Circuit, Season, Status, Race, Result, Qualifying, PitStop. Relationships: AT_CIRCUIT,
IN_SEASON, FOR_RACE, BY_DRIVER, FOR_CONSTRUCTOR, HAS_STATUS. Milestone 3 only reads the graph; it adds no label,
relationship or property.

## Intents and templates

10 intents (9 answerable + out of scope), 32 templates. Every template is a fixed Cypher string with `$parameters`
(entity ids and years from the extractor, never user text), returns named columns and ends with an aggregation or a
`LIMIT`. 30 templates use 2+ hops, 6 require more than one entity (driver + circuit, driver + race, team + circuit, two
drivers, two seasons), and 27 are new compared with the five M2 queries. Every template also takes every optional
filter the schema supports for it (driver / team / circuit / seasons, `$x IS NULL OR ...`, no change when not given):
the router fills all template parameters the same way (`retrieval/router.py` `fill`), a named entity that a kind of
answer cannot use is reported as unused instead of being dropped (`NOT_APPLICABLE`), and
`tests/test_routing_coverage.py` checks this over generated questions.
Every template was run on the live graph and matched against the same computation in pandas on the raw CSVs
(`tests/test_templates_live.py`).

| intent | example question | templates |
|---|---|---|
| driver_performance | How many podiums did Leclerc get in 2022? | driver_summary, driver_by_season, driver_at_circuit, driver_race_result |
| constructor_performance | How reliable was Williams between 2014 and 2021? | constructor_summary, constructor_reliability, constructor_retirements, constructor_at_circuit |
| head_to_head | Norris or Ricciardo at McLaren? | h2h_race, h2h_qualifying |
| race_facts | Who won the 2019 German Grand Prix? | race_podium, circuit_races, circuit_info, circuit_winners |
| qualifying_grid | Who took the most poles in 2012? | driver_qualifying, season_poles, race_grid_gains, race_qualifying, circuit_poles |
| pit_stops | Fastest stop at the 2023 Qatar GP? | race_fastest_stops, race_stop_counts, driver_pit_summary |
| season_history | Who led the points in 2021? | season_points_table, season_constructor_table, season_overview, team_changes, season_race_winners |
| driver_profile | Who is Charles Leclerc? | driver_profile, driver_retirements |
| podium_prediction | Will Verstappen get a podium at Spa 2023 from P6? | prediction view (+ 3 `ctx_*` pre-race templates) |
| out_of_scope | What is the weather at Silverstone? | none: plain refusal |

## Intent classifier: which one is deployed

Two classifiers were built. The **rule-based** one scores weighted patterns per intent. The **embedding** one
(BAAI/bge-small-en-v1.5) first masks the entities ("Leclerc" → DRIVER, "2022" → YEAR), then compares the question
with 10 examples per intent. It only answers when the best score is at least 0.72 **and** at least 0.01 ahead of the
second intent; otherwise it asks the user to rephrase. It never calls a question out of scope by low similarity alone:
out of scope comes from the out-of-scope patterns, or from a question with no Formula 1 word or entity.

| classifier | labelled set (60) | held-out set (50) | asked to rephrase (held-out) |
|---|---|---|---|
| rules | 0.967 | 0.820 | 0.080 |
| embedding | 0.867 | 0.820 | 0.060 |
| **hybrid (deployed)**: rules first, embedding when no rule fires | 0.983 | **0.860** | 0.000 |

The labelled set was used while writing the rules, so its numbers are optimistic. The held-out set was written after
the rules were frozen and is the fair comparison. The hybrid is deployed because it is the most accurate on the held-out
set and never has to ask. Confusion matrices: `eval/results/intent_intent_*_final.txt`. These are the numbers after
five held-out questions were reworded so they no longer resemble the classifier examples (before that the hybrid
scored 0.920 on the held-out set).

**Fixes after the held-out run (v7, v8).** All 7 held-out failures were looked at and the rule behind each was made
more general, never the exact sentence. v7: "classified" and "entries" count as reliability (the Williams question
went to head-to-head because of "compared to"). v8: "climb through the field" / "biggest climb" = positions gained;
"size of the field" = how many drivers; a circuit "on the calendar" = how many Grands Prix it hosted; "which country"
with a driver named = nationality; "how did X's races usually end" = retirement reasons; "laps led" = out of scope (no
such data). Tests: `tests/test_intent_rules.py` (other wordings than the test questions).

| deployed hybrid | labelled (60) | held-out (50) | fresh (20) | independent (20) |
|---|---|---|---|---|
| frozen rules (`*_final.txt`, fresh: `*_v7.txt`) | 0.983 | **0.860** | 1.000 | **0.950** |
| after v7 (`*_v7.txt`) | 0.983 | 0.880 | 1.000 | 0.950 |
| after v8 (`*_v8.txt`) | 0.983 | 1.000 | 1.000 | 0.950 |

The held-out gains are not a fair score: the fixes were made after seeing those failures, so 0.860 stays the reported
held-out number. To measure fairly we wrote a **fresh set of 20 questions** (2 per intent, `eval/testsets/intent_fresh.csv`)
and committed it before the v8 fixes. The classifier already scored 1.000 on it before v8 and still does after, so the
fresh set shows the fixes broke nothing, but it cannot show a gain: its questions turned out to be phrased plainly.
We did not rewrite it after seeing that result. Instead a separate agent, given only the descriptions of the ten
intents (no rules, examples, test questions or fixes), wrote an **independent set of 20 questions**
(`eval/testsets/intent_independent.csv`), committed before any classifier ran on it. All three rule versions score
0.950 on it (`intent_intent_independent_*_indep_*.txt`); the one miss, "who took the win at Monza in 2018?", goes to
driver performance in every version and is left unfixed so the set stays unseen. So the fixes repair the phrasings
they were written for and break nothing, but they do not raise the score on new questions: 0.950 on unseen questions
is the best estimate of the deployed classifier. The labelled set (0.983) and the 63 QA items (routing 1.000,
`qa_routing_v8_summary.txt`) are unchanged.

## Entities, clarifications and the session cache

Drivers, teams, circuits, race names and years are matched with lookup tables built from the CSVs (full names,
surnames, short names, nicknames such as "Checo"). When a name fits more than one driver, the extractor first keeps
those who raced in the question's years, then those who drove for a team named in the question; if more than one is
left, the app asks ("Michael or Ralf Schumacher?"). If a race or driver is missing, the app asks for it.

The session cache keeps the last intent, drivers, team, circuit, race and years, so "And in 2020?" or "What about
Norris?" reuse the rest of the previous question. Only the slots the new question names are replaced; the cache is
shown in the sidebar. An out-of-scope message does not touch the cache.

## How the pre-race features are computed

`prediction/prerace_features.py` rebuilds, for one driver and one race, the 18 M1 features from the M1 CSVs with the
M1 rules:

* grid and qualifying come from the race's own starting grid and qualifying session (known before the start);
* championship standings come from the standings table **after the previous race** (at a season opener: the previous
  season's final table);
* form (podium rate and average finish over the last 5 races, team mechanical failure rate over the last 10) uses
  only races with a lower race sequence number than the scored race;
* age and experience are counted up to race day.

The tests show it matches the M1 modeling table on about 300 rows, and that scrambling the scored race's result
or deleting every later race does not change any feature. A deliberate leak (`<=` instead of `<`) makes 5 of the
tests fail.

## What the assistant refuses

* Out of scope: anything that is not Formula 1 results data (weather, salaries, tyres, car specs, the future, general
  knowledge). Reply: a plain refusal, no trace, cache unchanged.
* No data: a valid question whose query returns no rows (a driver before his debut, pit stops before 2011, an unknown
  race name). Reply: "The knowledge graph does not have the data to answer that."
* Rows that do not contain the answer (for example laps led, prize money): the prompt tells the model to say it does
  not have the data instead of offering a related number.
* Predictions with a missing or out-of-range input: the inputs are listed and **no probability is shown**.

## Prediction view

The saved M1 logistic regression (threshold 0.241, best F1 on 2020–21) gives the probability and the class. In chat
mode the 18 inputs are filled with the values computed from the data before that race and shown in gray; values typed
in the chat ("from P6") replace them. In manual mode every input must be entered; each has a type, unit, range (the
1950–2024 minimum and maximum) and help text, and "unknown" is allowed only where M1 allowed a missing value.
SHAP is computed live with the M1 setup (permutation SHAP on P(podium), 100 background rows from the 2003–2019 training
seasons, seed 42); LIME is optional. The explanation uses the feature values, the top 3 positive and negative SHAP
contributions, the M1 global importance and three pre-race facts from the graph, each filtered to races strictly
before the race date. The actual finish is shown next to the prediction for comparison; the model never sees it.

## Evaluation (all numbers from `eval/results/`)

| what | script | result file |
|---|---|---|
| intent classifiers, 60 labelled + 50 held-out + 20 fresh questions | `eval/intent_eval.py` | `intent_intent_*_final.txt`, `*_v7.txt`, `*_v8.txt` |
| QA: 63 items (40 standard, 9 follow-up, 5 ambiguous, 4 out-of-scope, 5 empty; runs 1-4 used the first 42, the last 21 cover the one-race / one-circuit / whole-season templates, the circuit and team filters, a typo and a renamed race) + 8 insufficient-context probes (20 in run4), 4 models x zero/few-shot | `eval/qa_eval.py` | `qa_run2_summary.txt`, `qa_run4_probes_summary.txt`, `qa_run5_summary.txt` |
| before/after on the weakest metric | `eval/qa_eval.py` (run1 vs run2) | `before_after_refusal.txt` |
| prediction explanations: 6 test-season cases x 4 models | `eval/prediction_eval.py` | `prediction_eval_summary.txt` |
| error analysis by stage | `eval/error_analysis.py` | `error_analysis_run2.txt` |
| qualitative sheet: 4 questions x 10 intents x every model, rated by two people | `eval/qualitative_sheet.py` | `qualitative_sheet.md` / `.csv` |

Gold facts are never typed by hand: each QA item names the correct template and parameters, and the gold values are
read from that template's output when the evaluation runs.

**Pipeline.** All 42 QA items of runs 1-4 are routed to the right template with the right parameters, all 4 out-of-scope
questions are refused, and all 4 empty-result questions get "no data". This is optimistic (we wrote both the system and
the items); on the 50 held-out questions the pipeline handled 43 correctly with the frozen rules and handles all 50
after the v7/v8 fixes (`error_analysis_v8.txt`), which were made after seeing those failures (see the intent section).

**LLMs** (same prompt and same retrieved rows for every model; run2 prompt; 34 answerable items, 8 probes):

| model (family, size) | style | correctness | faithfulness | refuses when rows lack the answer | false "no data" | latency | input tokens |
|---|---|---|---|---|---|---|---|
| allam-2-7b (SDAIA, 7B) | zero | 0.902 | 1.000 | 0.500 | 0.000 | 390 ms | 552 |
| allam-2-7b | few | 0.821 | 0.971 | 0.250 | 0.059 | 477 ms | 1399 |
| gpt-oss-20b (OpenAI, 20B) | zero | 0.971 | 1.000 | 1.000 | 0.000 | 407 ms | 523 |
| gpt-oss-20b | few | 0.941 | 1.000 | 1.000 | 0.029 | 625 ms | 1181 |
| qwen3.8-27b (Alibaba, 27B) | zero | 1.000 | 1.000 | 1.000 | 0.000 | 649 ms | 504 |
| qwen3.8-27b | few | 1.000 | 1.000 | 1.000 | 0.000 | 802 ms | 1240 |
| gpt-oss-120b (OpenAI, 120B) | zero | 0.985 | 1.000 | 1.000 | 0.000 | 870 ms | 523 |
| gpt-oss-120b | few | 0.956 | 1.000 | 1.000 | 0.000 | 987 ms | 1181 |

Correctness = share of the gold facts that appear in the answer. Faithfulness = no number or driver/team name that is
not in the rows, the question or the scope. Out-of-scope refusal is done by the pipeline before any LLM (1.000).
gpt-oss output tokens include its reasoning tokens, so they are not listed.

**Weakest metric and the fix.** In run1 the weakest metric was refusing when the rows do not hold the answer: asked
for Red Bull's prize money, models answered with its points. We made prompt rule 5 stricter (a column must measure
exactly what is asked; never offer a related figure). Few-shot gpt-oss models went from 0.875 to 1.000; zero-shot
models stayed at 1.000 except ALLaM (0.500); ALLaM few-shot got worse (0.500 → 0.250). The cost: gpt-oss correctness
dropped by one or two partial answers. Full table: `before_after_refusal.txt`.

**More probes (run4).** 8 probes were few (one wrong refusal moved the rate by 0.125), so we added 12 and ran all 20
with the deployed prompt (`qa_run4_probes_summary.txt`). Zero-shot: qwen, gpt-oss-120b and gpt-oss-20b refuse 20/20,
ALLaM 10/20. Few-shot: qwen and gpt-oss-120b 20/20, gpt-oss-20b 19/20, ALLaM 6/20. The ranking is the same as with 8.

**Final check with the deployed setup (run5).** After the retrieval and follow-up changes, the two deployed models
(zero-shot) were run on 60 QA items (51 answerable + 4 out-of-scope + 5 empty) and the 20 probes (`qa_run5_summary.txt`):

| model | correctness | faithfulness | refuses when rows lack the answer | false "no data" | latency | input tokens |
|---|---|---|---|---|---|---|
| qwen3.8-27b | 1.000 | 1.000 | 1.000 (20/20) | 0.000 | 467 ms | 552 |
| gpt-oss-120b | 1.000 | 1.000 | 1.000 (20/20) | 0.000 | 385 ms | 567 |

Routing was 60/60. Two items (`dp5`, `sh5`) first scored 0.98 because their gold fields asked for more than the
question (the grid slot for "where did Norris finish?", the winning drivers for "which races did Ferrari win?").
The test set was corrected and the saved answers re-scored without new LLM calls; the summary as run is kept in
`qa_run5_summary_as_run.txt`.

**Deployed:** qwen3.8-27b and gpt-oss-120b side by side, zero-shot (as good or better than few-shot for both after
the fix, at less than half the input tokens). Few-shot can be switched on in the sidebar. On the free Groq tier each model has a daily token limit (200,000 for
qwen3.8-27b); once it is used up that column shows "API connection error" and the direct reading of the rows. A per-minute
limit is retried twice (after 3 s and 6 s) before the app gives up; a per-day limit is not retried.

**Prediction explanations** (6 cases from 2023–24: 2 predicted podiums, one of them wrong; 4 predicted non-podiums,
two of them wrong; one debutant with unknown form):

| model | names the top-3 SHAP features | states the probability | causal wording | faithful |
|---|---|---|---|---|
| allam-2-7b | 0.389 | 1.000 | 0.000 | 0.333 |
| gpt-oss-20b | 0.833 | 1.000 | 0.000 | 0.667 |
| qwen3.8-27b | 0.833 | 1.000 | 0.000 | 1.000 |
| gpt-oss-120b | 0.889 | 1.000 | 0.000 | 0.833 |

The unfaithful gpt-oss explanations add numbers they computed themselves ("grid and qualifying together about 58%")
or round 37.6% to 37%; ALLaM invents contribution values.

**Qualitative sheet** (`eval/results/qualitative_sheet.csv`, 40 questions x 4 models = 160 rows; readable version in
`qualitative_sheet.md`). Two people rate every row independently; the script never fills these columns and refuses to
overwrite a sheet that already has ratings.

**Fluency, 1-5** (how it reads, not whether it is correct; correctness is measured automatically):

| score | meaning |
|---|---|
| 5 | natural and clear, reads like a person wrote it, answers the question directly |
| 4 | clear, with a small awkwardness (slightly stiff or a bit long) |
| 3 | understandable but clumsy (repetitive, list-like, or the answer is buried) |
| 2 | hard to follow (broken sentences, confusing order) |
| 1 | unreadable, or not an answer to the question |

**Causal wording, yes/no:** yes if the text says or implies that a feature causes, guarantees or leads to a podium
(for example "he will finish on the podium because he starts first"); no otherwise. Saying a feature raised or
lowered the predicted probability is not causal. Quick test: a sentence about the model ("the estimate", "the
model relies on") is no; a sentence about the race itself ("he will", "starting 3rd gives him a better chance of a
podium") is yes. Only prediction rows can be yes.

Refusal and clarification rows have the same text for every model (no LLM is involved), so give them the same score.
A refusal (fixed or written by a model) is rated on how it reads, so a clear refusal is not a 1; whether refusing
was right is measured by the refusal metrics.
Rater 2 hides the rater-1 columns before starting. Edit the CSV in Google Sheets or Numbers and save it back as CSV
with the same name.

