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

## How to run

1. Start Neo4j with the Milestone 2 graph (51,113 nodes, 163,510 relationships). Locally we use Docker:
   `docker start acl-neo4j`. Connection details are read from `milestone2/config.txt` (`URI`, `USERNAME`, `PASSWORD`),
   or from the environment variables `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`.
2. Data: put the Kaggle F1 CSVs (the same 14 files as Milestone 1) in a folder `data/` in the repo root. The entity
   extractor and the pre-race feature builder read them at start-up; the folder is git-ignored.
3. Install (Python 3.13): `python -m venv .venv && .venv/bin/pip install -r requirements-m3.txt`
   (Windows: `py -3.13 -m venv .venv` then `.venv\Scripts\pip install -r requirements-m3.txt`). scikit-learn must be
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
| `models/` | saved pipeline, threshold, valid input ranges, SHAP background, global importance |
| `tests/` | 60 tests: leakage, templates vs pandas, conversation flows, explainer |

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
| rules | 0.967 | 0.880 | 0.060 |
| embedding | 0.867 | 0.880 | 0.020 |
| **hybrid (deployed)**: rules first, embedding when no rule fires | 0.967 | **0.920** | 0.000 |

The labelled set was used while writing the rules, so its numbers are optimistic. The held-out set was written after
the rules were frozen and is the fair comparison. The hybrid is deployed because it is the most accurate on the held-out
set and never has to ask. Confusion matrices: `eval/results/intent_intent_*_final.txt`.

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
| intent classifiers, 60 labelled + 50 held-out questions | `eval/intent_eval.py` | `intent_intent_*_final.txt` |
| QA: 63 items (40 standard, 9 follow-up, 5 ambiguous, 4 out-of-scope, 5 empty; runs 1-4 used the first 42, the last 21 cover the one-race / one-circuit / whole-season templates, the circuit and team filters, a typo and a renamed race) + 8 insufficient-context probes (20 in run4), 4 models x zero/few-shot | `eval/qa_eval.py` | `qa_run2_summary.txt`, `qa_run4_probes_summary.txt` |
| before/after on the weakest metric | `eval/qa_eval.py` (run1 vs run2) | `before_after_refusal.txt` |
| prediction explanations: 6 test-season cases x 4 models | `eval/prediction_eval.py` | `prediction_eval_summary.txt` |
| error analysis by stage | `eval/error_analysis.py` | `error_analysis_run2.txt` |
| qualitative sheet: 4 questions x 10 intents x every model, rated by two people | `eval/qualitative_sheet.py` | `qualitative_sheet.md` / `.csv` |

Gold facts are never typed by hand: each QA item names the correct template and parameters, and the gold values are
read from that template's output when the evaluation runs.

**Pipeline.** All 42 QA items of runs 1-4 are routed to the right template with the right parameters, all 4 out-of-scope
questions are refused, and all 4 empty-result questions get "no data". This is optimistic (we wrote both the system and
the items); on the 50 held-out questions the pipeline handles 46 correctly, and the 4 failures are intent errors.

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

---

# F1 Podium Prediction — Milestone 1

Predict, for every driver on the starting grid of a Formula 1 race, whether he finishes on the podium (top 3), using only information known after qualifying and before the race starts.

Kaggle notebook: [ACL Project – Team 10](https://www.kaggle.com/code/muhamedmuharam/notebook699276446c)

Dataset: [Formula 1 World Championship (1950–2024)](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020) (Kaggle / Ergast), 14 relational tables.

## Files

| file | what it is |
|---|---|
| `F1_Podium_Prediction.ipynb` | the run-all notebook (saved with all outputs): audit, cleaning, EDA, data-engineering questions, features, split, preprocessing experiments, models, ablation, explainability, inference |
| `DECISIONS.md` | every decision we made (D1–D30), why, and where the evidence is in the notebook |
| `requirements.txt` | Python packages (minimum versions; the exact versions of the saved run are listed in it and printed in the notebook's first cell) |
| `outputs/` (created on run) | cleaned tables, modeling table, model comparison, ablation results, all figures |

## How to run

**On Kaggle:** create a notebook, add the dataset above as input, upload `F1_Podium_Prediction.ipynb`, turn **Internet on** (Settings → Internet; the first cell installs `lime`, `shap` or `statsmodels` if they are missing and stops with a clear message if it cannot), and press **Run All**. The notebook finds the data under `/kaggle/input/` and writes outputs to `/kaggle/working/`.

**Locally:** put the 14 CSV files in a folder called `data/` next to the notebook, `pip install -r requirements.txt`, then run all cells. Outputs go to `outputs/`.

A full run takes about 40 minutes on a cloud CPU (most of it in retraining the neural network for the ablation, the network's SHAP values and the bootstrap intervals).

The cleaning, the data-engineering answers, the logistic regression and gradient boosting are deterministic. Random forest and the neural networks can move slightly under other library versions; the notebook reports their spread over random seeds.
