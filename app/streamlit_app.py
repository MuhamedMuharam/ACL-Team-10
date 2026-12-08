"""PitWall: Graph-RAG Formula 1 assistant (Milestone 3).

Run:  .venv/bin/streamlit run app/streamlit_app.py      (Neo4j must be running: docker start acl-neo4j)

Two views:
  Chat        questions answered from the knowledge graph; two LLMs side by side; entity cache; retrieval trace
  Prediction  podium probability from the saved M1 model, SHAP/LIME, LLM explanation, actual finish
"""
import datetime as dt
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

from app.pipeline import Assistant
from app.prediction_slots import reconcile_grid
from llm import providers
from prediction.explainer import FEATURE_SPEC, PredictionService
from preprocessing.session import Session
from retrieval.kg import KG

st.set_page_config(page_title="PitWall F1 assistant", layout="wide")
PRED_LOG = os.path.join(REPO, "logs", "predictions.jsonl")
COLORS = {"Driver": "#e45756", "Constructor": "#4c78a8", "Circuit": "#54a24b", "Race": "#f58518", "Season": "#b279a2",
          "Result": "#9d9d9d", "Qualifying": "#72b7b2", "PitStop": "#eeca3b", "Status": "#ff9da6"}


# ---------------------------------------------------------------------- shared resources (loaded once)
@st.cache_resource(show_spinner="Connecting to the knowledge graph and loading the classifiers ...")
def resources():
    kg = KG()
    return kg, Assistant(kg), PredictionService(kg=kg)


try:
    KGC, BOT, PRED = resources()
except Exception as e:
    st.error(f"Could not start: {type(e).__name__}: {e}. Is Neo4j running? (docker start acl-neo4j)")
    st.stop()

ss = st.session_state
ss.setdefault("session", Session())
ss.setdefault("chat", [])               # [{"role", "text", "turn"}]
ss.setdefault("view", "Chat")
ss.setdefault("pred_req", None)
ss.setdefault("pred_result", None)

# apply a view switch requested during the previous run (must happen before the "view" radio is created)
if ss.get("goto_view"):
    ss.view = ss.pop("goto_view")


# ---------------------------------------------------------------------- helpers
def node_name(n):
    p, lab = n["props"], n["label"]
    if lab == "Driver": return f"{p.get('forename', '')} {p.get('surname', '')}".strip()
    if lab == "Constructor": return p.get("constructor_name", "?")
    if lab == "Circuit": return p.get("circuit_name", "?")
    if lab == "Race": return f"{p.get('year')} {p.get('name')}"
    if lab == "Season": return f"Season {p.get('year')}"
    if lab == "Status": return p.get("status", "?")
    if lab == "Result": return f"Result P{p.get('positionText', '?')} (grid {p.get('grid')})"
    if lab == "Qualifying": return f"Qualifying P{p.get('position')}"
    if lab == "PitStop": return f"Pit stop {p.get('stop')} lap {p.get('lap')}"
    return lab


def plain(v):
    return str(v) if not isinstance(v, (int, float, str, bool, type(None))) else v


def draw_subgraph(nodes, edges):
    g = nx.DiGraph()
    for n in nodes:
        g.add_node(n["id"], label=n["label"], name=node_name(n))
    for e in edges:
        g.add_edge(e["start"], e["end"], type=e["type"])
    fig, ax = plt.subplots(figsize=(9, 5.5))
    pos = nx.spring_layout(g, seed=7, k=1.1 / max(1, len(g) ** 0.5))
    nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#bbbbbb", arrows=True, arrowsize=10, width=1)
    nx.draw_networkx_nodes(g, pos, ax=ax, node_size=420, node_color=[COLORS.get(g.nodes[n]["label"], "#ccc") for n in g])
    big = {n: g.nodes[n]["name"] for n in g if g.nodes[n]["label"] not in ("Result", "Qualifying", "PitStop")}
    nx.draw_networkx_labels(g, pos, labels=big, ax=ax, font_size=7)
    if len(edges) <= 14:
        nx.draw_networkx_edge_labels(g, pos, edge_labels={(e["start"], e["end"]): e["type"] for e in edges}, ax=ax, font_size=6)
    for lab, c in COLORS.items():
        if any(n["label"] == lab for n in nodes):
            ax.scatter([], [], color=c, label=lab)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7, frameon=False)
    ax.axis("off")
    return fig


def show_trace(t):
    with st.expander("Retrieval trace", expanded=False):
        c1, c2 = st.columns(2)
        c1.markdown(f"**Intent:** `{t.get('intent')}` (by {t.get('method')}{', follow-up' if t.get('followup') else ''})")
        c1.markdown(f"**Entities:** {json.dumps(t.get('prompt_entities', t.get('entities', {})), ensure_ascii=False)}")   # what the query / LLM used
        for note in t.get("entity_notes", []):
            c1.caption(note)
        if t.get("unused_entities"):
            c1.caption("Named but not used by this kind of answer: " + "; ".join(t["unused_entities"]))
        c2.markdown(f"**Template:** `{t.get('template')}`  ·  {t.get('rows') and len(t['rows'])} rows  ·  {t.get('cypher_ms')} ms")
        c2.markdown(f"**Scope:** {t.get('scope', '')}")
        ev = t.get("evidence")
        tabs = st.tabs(["Subgraph", "Nodes", "Edges", "Relationship statements", "Cypher + parameters", "Raw rows"])
        if ev and ev["nodes"]:
            names = {n["id"]: node_name(n) for n in ev["nodes"]}
            with tabs[0]:
                st.caption(f"Evidence sample: {len(ev['nodes'])} nodes, {len(ev['edges'])} relationships (LIMITed query below the answer query).")
                st.pyplot(draw_subgraph(ev["nodes"], ev["edges"]), clear_figure=True)
            with tabs[1]:
                st.dataframe(pd.DataFrame([{"label": n["label"], "name": names[n["id"]],
                                            **{k: plain(v) for k, v in n["props"].items()}} for n in ev["nodes"]]), use_container_width=True)
            with tabs[2]:
                st.dataframe(pd.DataFrame([{"from": names[e["start"]], "relationship": e["type"], "to": names[e["end"]]}
                                           for e in ev["edges"]]), use_container_width=True)
            with tabs[3]:
                st.markdown("\n".join(f"- ({names[e['start']]}) -[:{e['type']}]-> ({names[e['end']]})" for e in ev["edges"]))
        else:
            for tb in tabs[:4]:
                tb.caption("No evidence subgraph (no rows).")
        with tabs[4]:
            st.code(t.get("cypher", ""), language="cypher")
            st.json(t.get("params", {}))
            if ev:
                st.caption("Evidence query")
                st.code(ev["cypher"], language="cypher")
        with tabs[5]:
            st.dataframe(pd.DataFrame(t.get("rows", [])).map(plain) if t.get("rows") else pd.DataFrame(), use_container_width=True)


def show_answers(t):
    cols = st.columns(len(t["answers"]) or 1)
    for col, a in zip(cols, t["answers"]):
        with col:
            st.markdown(f"**`{a['model']}`**")
            if a.get("error"):
                st.error(providers.API_ERROR)
                st.markdown(t["fallback"])
                st.caption("Direct reading of the retrieved rows (no LLM).")
            else:
                st.markdown(a["text"])
                st.caption(f"{a['latency_ms']} ms · {a['input_tokens']} in / {a['output_tokens']} out tokens")


def render_turn(t):
    k = t["kind"]
    if k == "refuse":
        st.markdown(t["text"])                          # plain refusal, no trace
        return
    if k == "clarify":
        st.markdown(t["text"])
        return
    if k == "predict":
        st.markdown(t["text"])
        st.button("Open the prediction view", key=f"open_{t['time']}_{id(t)}", on_click=open_prediction, args=(t["prediction_request"],))
        return
    if k == "no_data":
        st.markdown(t["text"])
        if t.get("template"):
            show_trace(t)
        return
    show_answers(t)
    show_trace(t)


def open_prediction(req):
    ss.pred_req = req
    ss.pred_result = None
    ss.view = "Prediction"


# ---------------------------------------------------------------------- sidebar
all_models = providers.models()
with st.sidebar:
    st.title("PitWall")
    st.radio("View", ["Chat", "Prediction"], key="view", horizontal=True)
    st.subheader("Models (side by side)")
    m_a = st.selectbox("Model A", all_models, index=all_models.index("qwen/qwen3.8-27b") if "qwen/qwen3.8-27b" in all_models else 0)
    m_b = st.selectbox("Model B", all_models, index=all_models.index("openai/gpt-oss-120b") if "openai/gpt-oss-120b" in all_models else min(1, len(all_models) - 1))
    few = st.toggle("Few-shot prompt", value=False, help="Adds three worked examples to the prompt. Off by default: zero-shot was as good or better after the prompt fix (eval/results/before_after_refusal.txt) at half the input tokens.")
    if not providers.api_key():
        st.warning("No GROQ_API_KEY: answers fall back to a direct reading of the rows.")
    st.subheader("Entity cache")
    cache = BOT.cache_view(ss.session)
    st.dataframe(pd.DataFrame([{"slot": k, "value": v} for k, v in cache.items() if v]), hide_index=True, use_container_width=True)
    if ss.session.pending:
        st.caption(f"Waiting for: {ss.session.pending.get('kind')} ({ss.session.pending.get('mention', '')})")
    if st.button("New conversation"):
        ss.session, ss.chat = Session(), []
        st.rerun()
models = [m_a] if m_a == m_b else [m_a, m_b]


# ---------------------------------------------------------------------- chat view
def chat_view():
    st.header("Ask about Formula 1, 1950-2024")
    st.caption("Answers come only from the knowledge graph. Out-of-scope questions are refused.")
    for m in ss.chat:
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                st.markdown(m["text"])
            else:
                render_turn(m["turn"])
    q = st.chat_input("e.g. How many podiums did Leclerc get in 2022?")
    if q:
        ss.chat.append({"role": "user", "text": q})
        with st.chat_message("user"):                   # show the question at once, before the (slow) retrieval + LLM calls
            st.markdown(q)
        with st.chat_message("assistant"):              # the spinner sits where the answer will appear
            with st.spinner("Searching the knowledge graph and asking the models ..."):
                t = BOT.handle(ss.session, q, models=models, few_shot=few)
        ss.chat.append({"role": "assistant", "turn": t})
        if t.get("kind") == "predict" and t.get("prediction_request"):
            ss.pred_req = t["prediction_request"]      # same effect as open_prediction(), minus the view assignment
            ss.pred_result = None
            ss.goto_view = "Prediction"                # applied at the top of the next run, before the radio exists
        st.rerun()


# ---------------------------------------------------------------------- prediction view
@st.cache_data(show_spinner=False)
def race_table():
    r = PRED.b.races.reset_index()
    return r[["raceId", "year", "name", "date"]].sort_values("date")


@st.cache_data(show_spinner=False)
def grid_drivers(race_id):
    return [(d, PRED.driver_name(d)) for d in PRED.b.grid_drivers(race_id)]   # the grid the feature builder uses


def input_widget(f, default, given, manual, key):
    s = FEATURE_SPEC[f]
    step = 1 if s["type"] == "int" else (0.01 if s["max"] <= 1 else 0.1)
    cast = int if s["type"] == "int" else float
    help_ = f"{s['help']} Valid range {s['min']}-{s['max']} {s['unit']}."
    unk = False
    c1, c2 = st.columns([4, 1])
    if manual:
        val = c1.number_input(f"{s['label']} ({s['unit']})", min_value=None, max_value=None, value=None, step=cast(step),
                              help=help_, key=key, placeholder=f"{s['min']}-{s['max']}")
    else:
        start = given.get(f)
        ph = "unknown (model imputes)" if default is None else f"{default:.4g}"
        val = c1.number_input(f"{s['label']} ({s['unit']})", value=None if start is None else cast(start), step=cast(step),
                              help=help_ + " Gray value = computed from the data before this race; type to override.",
                              key=key, placeholder=ph)
    if s["unknown_ok"]:
        unk = c2.checkbox("unknown", key=key + "_u", value=(not manual and default is None and given.get(f) is None),
                          help="Leave it to the model's median imputation, as in Milestone 1.")
    else:
        c2.write("")
    return val, unk


def prediction_view():
    st.header("Podium prediction (Milestone 1 logistic regression)")
    races = race_table()
    req = ss.pred_req or {}
    years = sorted(races["year"].unique())
    r0 = races[races["raceId"] == req.get("raceId")]
    y = st.selectbox("Season", years, index=years.index(int(r0["year"].iloc[0])) if len(r0) else years.index(2023))
    ry = races[races["year"] == y]
    opts = ry["raceId"].tolist()
    rid = st.selectbox("Race", opts, index=opts.index(req["raceId"]) if req.get("raceId") in opts else 0,
                       format_func=lambda i: f"{ry.loc[ry.raceId == i, 'name'].iloc[0]} ({pd.Timestamp(ry.loc[ry.raceId == i, 'date'].iloc[0]).date()})")
    drivers = grid_drivers(rid)
    ids = [d for d, _ in drivers]
    if not ids:
        st.warning("No grid recorded for this race.")
        return
    did = st.selectbox("Driver (on this race's grid)", ids, index=ids.index(req["driverId"]) if req.get("driverId") in ids else 0,
                       format_func=dict(drivers).get)
    if req.get("driverId") and req["driverId"] not in ids:
        st.info(f"{PRED.driver_name(req['driverId'])} was not on the grid of that race; pick a driver who was.")
    mode = st.radio("Input mode", ["Chat mode (values from the data, shown in gray)", "Manual mode (enter every value)"], horizontal=True)
    manual = mode.startswith("Manual")
    info = PRED.info(did, rid)
    given = req.get("given", {}) if req.get("driverId") == did and req.get("raceId") == rid else {}
    st.caption(f"{info['driver']} · {info['constructor']} · {info['race']} · race date {info['race_date']}. Standings from raceId "
               f"{info['provenance']['standings_from_raceId']}; form from the driver's previous races only.")
    if info.get("sprint"):
        st.caption("A sprint set the grid of this race, so the grid change is counted from the sprint finish "
                   f"(P{info['sprint']['position'] or '?'}), not from qualifying.")
    values, unknown, typed = {}, [], {}
    groups = {}
    for f, s in FEATURE_SPEC.items():
        groups.setdefault(s["group"], []).append(f)
    with st.form(f"pred_{did}_{rid}_{manual}"):
        cols = st.columns(len(groups))
        for col, (gname, feats) in zip(cols, groups.items()):
            with col:
                st.markdown(f"**{gname.title()}**")
                for f in feats:
                    v, u = input_widget(f, info["defaults"].get(f), given, manual, key=f"{f}_{did}_{rid}_{manual}")
                    if u:
                        unknown.append(f)
                    values[f] = v if (manual or v is not None) else info["defaults"].get(f)
                    if v is not None:
                        typed[f] = v                             # from the chat or edited here
        lime = st.checkbox("Also compute LIME (about 5 s)")
        go = st.form_submit_button("Predict", type="primary")
    if go:
        problem = None if manual else reconcile_grid(values, typed, unknown, info.get("sprint"))   # grid change
        if problem:
            st.error("No prediction: fix these inputs first.\n\n- " + problem)
            return
        with st.spinner("Predicting and explaining ..."):
            res = PRED.run(info, values, unknown, models=models, with_lime=lime)
        ss.pred_result = (did, rid, manual, res)
        log_prediction(info, values, unknown, res)
    if not ss.pred_result or ss.pred_result[:3] != (did, rid, manual):
        return
    res = ss.pred_result[3]
    if res["kind"] == "refuse":
        st.error("No prediction: fix these inputs first.\n\n" + "\n".join(f"- {e}" for e in res["errors"]))
        return
    show_prediction(info, res)


def show_prediction(info, res):
    a, b, c, d = st.columns(4)
    a.metric("Podium probability", f"{res['probability']:.1%}")
    b.metric("Predicted class", "Podium" if res["predicted_podium"] else "No podium", help=f"Podium if probability ≥ {res['threshold']:.3f} (M1 threshold, best F1 on 2020-21).")
    c.metric("Threshold", f"{res['threshold']:.1%}")
    act = info["actual"]
    d.metric("Actual finish", "—" if not act or act.get("finish_position") is None else f"P{act['finish_position']}",
             help=None if not act else f"Status: {act.get('status')}. {'Podium' if act.get('podium') else 'No podium'}. Shown for comparison; not used by the model.")
    left, right = st.columns([1, 1])
    with left:
        st.subheader("SHAP contributions (this prediction)")
        sh = pd.Series(res["shap"]).sort_values(key=abs, ascending=False).head(10)[::-1] * 100
        lab = [FEATURE_SPEC[f]["label"] if f in FEATURE_SPEC else "Grid position, share of field" for f in sh.index]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(lab, sh.values, color=["#d62728" if v > 0 else "#1f77b4" for v in sh.values])
        for i, v in enumerate(sh.values):
            ax.text(v, i, f" {v:+.1f}", va="center", ha="left" if v > 0 else "right", fontsize=7)
        ax.axvline(0, color="#555", lw=0.8)
        ax.set_xlabel("percentage points of podium probability")
        ax.set_title(f"base {res['shap_base']:.1%} + contributions = {res['shap_check']:.1%}", fontsize=9)
        st.pyplot(fig, clear_figure=True)
        st.caption("Permutation SHAP on P(podium), 100 background rows from 2003-2019 training seasons, seed 42 (the M1 setup). "
                   "Shows what the model relies on, not what causes a podium.")
        if res.get("lime"):
            st.subheader(f"LIME (local fit R² {res['lime_r2']:.2f})")
            lm = pd.DataFrame(res["lime"], columns=["rule", "weight"]).iloc[::-1]
            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.barh(lm["rule"], lm["weight"], color=["#d62728" if v > 0 else "#1f77b4" for v in lm["weight"]])
            ax.axvline(0, color="#555", lw=0.8)
            st.pyplot(fig, clear_figure=True)
    with right:
        st.subheader("Explanation")
        tabs = st.tabs([f"{e['model']}" for e in res["explanations"]] or ["direct reading"])
        for tb, e in zip(tabs, res["explanations"] or [None]):
            with tb:
                if e is None or e.get("error"):
                    if e is not None:
                        st.error(providers.API_ERROR)
                    st.markdown(res["fallback"])
                else:
                    st.markdown(e["text"])
                    fd = e.get("fidelity", {})
                    st.caption(f"`{e['model']}` · {e['latency_ms']} ms · names {fd.get('top3_mentioned', 0):.0%} of the top-3 SHAP features"
                               f"{' · ⚠ causal wording' if fd.get('causal_language') else ''}")
        st.subheader("Pre-race facts from the knowledge graph")
        st.caption(f"Every query is filtered to races strictly before {info['race_date']}.")
        if not res["facts"]:
            st.info("The knowledge graph could not be reached, so the explanation uses no graph facts.")
        for f in res["facts"]:
            st.markdown(f"`{f['template']}`")
            st.dataframe(pd.DataFrame(f["rows"]).map(plain), hide_index=True, use_container_width=True)
        with st.expander("Cypher and parameters of the facts"):
            for f in res["facts"]:
                st.code(f["cypher"], language="cypher")
                st.json(f["params"])


def log_prediction(info, values, unknown, res):
    os.makedirs(os.path.dirname(PRED_LOG), exist_ok=True)
    rec = {"time": dt.datetime.now().isoformat(timespec="seconds"), "driverId": info["driverId"], "raceId": info["raceId"],
           "values": values, "unknown": unknown, "kind": res["kind"], "errors": res.get("errors"),
           "probability": res.get("probability"), "predicted_podium": res.get("predicted_podium"),
           "prompt": res.get("prompt"), "facts": res.get("facts"),
           "explanations": [{k: e.get(k) for k in ("model", "text", "error", "latency_ms", "input_tokens", "output_tokens", "fidelity")}
                            for e in res.get("explanations", [])]}
    with open(PRED_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")


if ss.view == "Chat":
    chat_view()
else:
    prediction_view()
