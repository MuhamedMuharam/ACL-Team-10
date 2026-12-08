"""Podium prediction with the SAVED Milestone 1 model, live SHAP/LIME, and the inputs' validation rules.

Nothing is fitted here: the pipeline (imputer + scaler + logistic regression), the threshold, the SHAP background
and the LIME training sample are loaded from models/ (written by scripts/export_model.py).

FEATURE_SPEC  per input: label, type, unit, valid range (from the 1950-2024 data, see models/model_meta.json),
              help text, and whether "unknown" is allowed (the model's own median imputation, as in M1)
validate(values)  -> (row dict, errors). Any error = refuse, no probability.
predict(row)      -> probability, class at the M1 threshold, SHAP contributions (live), optional LIME
"""
import json
import os

import re

import joblib
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(REPO, "models")
SEED = 42

# The ranges are the min/max seen in the M1 modeling table (every driver on a grid, 1950-2024); the input
# form refuses anything outside them. "unknown_ok": M1 itself allows the value to be missing (no qualifying
# before 1994, no form for a debutant, no constructor standings before 1958) and imputes the training median.
FEATURE_SPEC = {
    "grid_pos": dict(label="Grid slot", group="grid", type="int", unit="slot", min=1, max=34, unknown_ok=False,
                     help="Starting position on the grid (1 = pole). A pit-lane start is the last slot. Must be ≤ field size."),
    "field_size": dict(label="Cars on the grid", group="grid", type="int", unit="cars", min=10, max=34, unknown_ok=False,
                       help="How many cars started the race (10-34 in the data). Used to compute the grid percentage."),
    "quali_position": dict(label="Qualifying position", group="qualifying", type="int", unit="place", min=1, max=26, unknown_ok=True,
                           help="Final qualifying classification (1-26 in the data; recorded from 1994)."),
    "quali_gap_pct": dict(label="Gap to fastest Q1 lap", group="qualifying", type="float", unit="%", min=0.0, max=20.0, unknown_ok=True,
                          help="How much slower the driver's Q1 lap was than the fastest Q1 lap, in percent. Above 20% M1 treats it as no real attempt."),
    "grid_penalty": dict(label="Grid change vs. qualifying", group="qualifying", type="int", unit="places", min=-9, max=23, unknown_ok=True,
                         help="Grid slot minus qualifying position: positive = moved back (penalty), negative = moved forward."),
    "drv_pts_share_before": dict(label="Driver points share", group="standings", type="float", unit="0-1", min=0.0, max=1.0, unknown_ok=True,
                                 help="Driver's championship points before this race divided by the leader's (1 = leading)."),
    "drv_rank_before": dict(label="Driver championship rank", group="standings", type="int", unit="rank", min=1, max=109, unknown_ok=True,
                            help="Driver's championship position before this race (previous season's final table at a season opener)."),
    "drv_win_share_before": dict(label="Driver win share", group="standings", type="float", unit="0-1", min=0.0, max=1.0, unknown_ok=True,
                                 help="Driver's wins so far divided by the races run so far that season."),
    "con_pts_share_before": dict(label="Team points share", group="standings", type="float", unit="0-1", min=0.0, max=1.0, unknown_ok=True,
                                 help="Team's championship points before this race divided by the leading team's."),
    "con_rank_before": dict(label="Team championship rank", group="standings", type="int", unit="rank", min=1, max=23, unknown_ok=True,
                            help="Team's championship position before this race (constructor standings exist from 1958)."),
    "con_win_share_before": dict(label="Team win share", group="standings", type="float", unit="0-1", min=0.0, max=1.0, unknown_ok=True,
                                 help="Team's wins so far divided by the races run so far that season."),
    "drv_podium_rate_last5": dict(label="Driver podium rate, last 5", group="form", type="float", unit="0-1", min=0.0, max=1.0, unknown_ok=True,
                                  help="Share of the driver's previous 5 races that ended on the podium (unknown for a debutant)."),
    "drv_avg_finish_last5": dict(label="Driver average finish, last 5", group="form", type="float", unit="0-1", min=0.0, max=1.0, unknown_ok=True,
                                 help="Average finishing place over the previous 5 races as a share of the field: 0 = always won, 1 = always last."),
    "con_podium_rate_last5": dict(label="Team podium rate, last 5", group="form", type="float", unit="0-1", min=0.0, max=1.0, unknown_ok=True,
                                  help="Average share of the team's cars on the podium over its previous 5 races."),
    "con_avg_finish_last5": dict(label="Team average finish, last 5", group="form", type="float", unit="0-1", min=0.0, max=1.0, unknown_ok=True,
                                 help="Team's average finishing place over its previous 5 races, as a share of the field (0 = front)."),
    "con_mech_rate_last10": dict(label="Team mechanical failure rate, last 10", group="form", type="float", unit="0-1", min=0.0, max=1.0, unknown_ok=True,
                                 help="Share of the team's cars that retired with a mechanical failure in its previous 10 races."),
    "driver_age": dict(label="Driver age", group="context", type="float", unit="years", min=17.0, max=56.0, unknown_ok=False,
                       help="Age on race day (17.5-55.8 in the data)."),
    "experience": dict(label="Previous starts", group="context", type="int", unit="races", min=0, max=403, unknown_ok=False,
                       help="Number of earlier races the driver was on the grid for (0 = debut)."),
}

PLAIN = {   # words a fan would use, for the explanation fidelity check and the plot labels
    "grid_pos": ["grid slot", "grid position", "starting position", "starting slot", "start", "on the grid", "grid spot"],
    "grid_pct": ["grid percentage", "how far back on the grid", "relative grid", "grid share"],
    "quali_position": ["qualifying position", "qualified", "qualifying"],
    "quali_gap_pct": ["gap to the fastest", "q1 gap", "qualifying gap", "gap"],
    "grid_penalty": ["grid penalty", "penalty", "grid change", "moved back", "dropped back", "places back"],
    "drv_pts_share_before": ["points share", "share of the leader", "championship points", "points"],
    "drv_rank_before": ["championship rank", "championship position", "standings position", "rank", "leading the championship"],
    "drv_win_share_before": ["win share", "wins so far", "win rate"],
    "con_pts_share_before": ["team points share", "team's points", "constructor points", "team points"],
    "con_rank_before": ["team rank", "team's championship", "constructor rank", "constructors' championship", "team standings"],
    "con_win_share_before": ["team win share", "team's wins", "team wins"],
    "drv_podium_rate_last5": ["podium rate", "recent podiums", "last five races", "last 5 races", "recent form", "podiums in"],
    "drv_avg_finish_last5": ["average finish", "recent finishing", "recent results"],
    "con_podium_rate_last5": ["team podium rate", "team's recent podiums", "team's podium"],
    "con_avg_finish_last5": ["team average finish", "team's average finish", "team's recent finishing", "team's recent results"],
    "con_mech_rate_last10": ["mechanical", "reliability", "failure rate", "breakdowns"],
    "driver_age": ["age", "years old"],
    "experience": ["experience", "previous starts", "starts", "races of experience"],
}


class PodiumModel:
    def __init__(self):
        self.pipe = joblib.load(os.path.join(MODELS, "podium_lr.joblib"))
        self.meta = json.load(open(os.path.join(MODELS, "model_meta.json"), encoding="utf-8"))
        self.features = self.meta["features"]
        self.threshold = float(self.meta["threshold"])
        self.background = pd.read_csv(os.path.join(MODELS, "shap_background.csv"))[self.features]
        self.global_imp = json.load(open(os.path.join(MODELS, "shap_global.json"), encoding="utf-8"))
        self._shap = None
        self._lime = None

    # ------------------------------------------------------------------ validation
    def validate(self, values, unknown=()):
        """values: {input: number or None}; unknown: inputs the user marked 'unknown'.
        Returns (row with the 18 features, list of error messages)."""
        errors, row = [], {}
        for f, spec in FEATURE_SPEC.items():
            v = values.get(f)
            if f in unknown:
                if not spec["unknown_ok"]:
                    errors.append(f"{spec['label']} cannot be unknown.")
                row[f] = None
                continue
            if v is None or (isinstance(v, float) and np.isnan(v)) or v == "":
                errors.append(f"{spec['label']} is missing. Enter a value{' or tick unknown' if spec['unknown_ok'] else ''}.")
                continue
            try:
                v = float(v)
            except (TypeError, ValueError):
                errors.append(f"{spec['label']} must be a number, got {v!r}.")
                continue
            if spec["type"] == "int" and not float(v).is_integer():
                errors.append(f"{spec['label']} must be a whole number, got {v:g}.")
                continue
            if not spec["min"] <= v <= spec["max"]:
                errors.append(f"{spec['label']} must be between {spec['min']} and {spec['max']} {spec['unit']}, got {v:g}.")
                continue
            row[f] = v
        if row.get("grid_pos") is not None and row.get("field_size") is not None and row["grid_pos"] > row["field_size"]:
            errors.append(f"Grid slot ({row['grid_pos']:g}) cannot be behind the last car (field size {row['field_size']:g}).")
        if row.get("quali_position") is not None and row.get("field_size") is not None and row["quali_position"] > row["field_size"] + 10:
            errors.append("Qualifying position is not plausible for that field size.")
        if row.get("drv_win_share_before") not in (None,) and row.get("drv_pts_share_before") == 0 and row["drv_win_share_before"] > 0:
            errors.append("A driver with wins this season cannot have a points share of 0.")
        if errors:
            return None, errors
        feats = {f: row.get(f) for f in self.features if f in row}
        feats["grid_pct"] = (row["grid_pos"] - 1) / (row["field_size"] - 1)          # derived, as in M1 prepare_record
        return {f: (np.nan if feats.get(f) is None else feats[f]) for f in self.features}, []

    # ------------------------------------------------------------------ prediction
    def frame(self, feats):
        return pd.DataFrame([{f: feats[f] for f in self.features}], columns=self.features).astype(float)

    def probability(self, feats):
        return float(self.pipe.predict_proba(self.frame(feats))[0, 1])

    def _predict_fn(self, data):
        return self.pipe.predict_proba(pd.DataFrame(data, columns=self.features))[:, 1]

    def shap_values(self, feats):
        """Live SHAP, same setup as M1 cell 121: PermutationExplainer on P(podium), Independent masker, 100 rows, seed 42."""
        import shap
        if self._shap is None:
            self._shap = shap.PermutationExplainer(self._predict_fn, shap.maskers.Independent(self.background, max_samples=100), seed=SEED)
        sv = self._shap(self.frame(feats), silent=True)
        return float(sv.base_values[0]), dict(zip(self.features, map(float, sv.values[0])))

    def lime_weights(self, feats, num_features=10):
        """Live LIME, as in M1 cell 127: LimeTabularExplainer on median-filled training rows, seed 42, 5000 samples."""
        from lime.lime_tabular import LimeTabularExplainer
        from sklearn.impute import SimpleImputer
        if self._lime is None:
            train = pd.read_csv(os.path.join(MODELS, "lime_train_median.csv.gz"))[self.features]
            self._lime = (LimeTabularExplainer(train.values, feature_names=self.features, class_names=["no podium", "podium"],
                                               mode="classification", discretize_continuous=True, random_state=SEED),
                          SimpleImputer(strategy="median").fit(train))
        expl, filler = self._lime
        x = filler.transform(self.frame(feats))[0]
        e = expl.explain_instance(x, lambda d: self.pipe.predict_proba(pd.DataFrame(d, columns=self.features)),
                                  num_features=num_features, num_samples=5000)
        return e.as_list(), float(e.score)

    def predict(self, feats, with_lime=False):
        p = self.probability(feats)
        base, contrib = self.shap_values(feats)
        order = sorted(contrib, key=lambda f: -abs(contrib[f]))
        out = {"probability": p, "threshold": self.threshold, "predicted_podium": p >= self.threshold,
               "shap_base": base, "shap": contrib, "shap_check": base + sum(contrib.values()),
               "top_positive": [(f, contrib[f]) for f in sorted(contrib, key=lambda f: -contrib[f]) if contrib[f] > 0][:3],
               "top_negative": [(f, contrib[f]) for f in sorted(contrib, key=lambda f: contrib[f]) if contrib[f] < 0][:3],
               "top_abs": order[:3]}
        if with_lime:
            out["lime"], out["lime_r2"] = self.lime_weights(feats)
        return out


# ---------------------------------------------------------------------- explanation checks (used by eval too)
CAUSAL = re.compile(r"\b((?<!not )(?<!not the )caus\w*|guarantee\w*|leads? to (a |the )?podium|led to (a |the )?podium|ensur\w*|"
                    r"results? in (a |the )?podium|makes? (him|her|them|it) (win|finish)|because (he|she) (started|qualified))\b", re.I)


def mentions(text, feature):
    t = (text or "").lower()
    return feature.lower() in t or any(w in t for w in PLAIN.get(feature, []))


def explanation_fidelity(text, out):
    """Share of the 3 largest |SHAP| features the explanation names, whether it gives the probability, causal flag."""
    top = out["top_abs"]
    hit = [f for f in top if mentions(text, f)]
    p = out["probability"]
    prob_forms = {f"{p:.3f}", f"{p:.2f}", f"{p * 100:.1f}", f"{round(p * 100)}"}
    return {"top3_mentioned": len(hit) / len(top), "mentioned": hit,
            "probability_stated": any(x in (text or "") for x in prob_forms),
            "causal_language": bool(CAUSAL.search(text or ""))}


def pp(x):
    return round(100 * x, 1)


def fallback_explanation(name, race, out):
    """Direct reading of the numbers, shown when no LLM answer is available."""
    cls = "a podium" if out["predicted_podium"] else "no podium"
    up = ", ".join(f"{FEATURE_SPEC.get(f, {'label': f})['label'] if f in FEATURE_SPEC else f} (+{pp(v)} pp)" for f, v in out["top_positive"]) or "none"
    down = ", ".join(f"{FEATURE_SPEC[f]['label'] if f in FEATURE_SPEC else f} ({pp(v)} pp)" for f, v in out["top_negative"]) or "none"
    return (f"The model gives {name} a {out['probability']:.1%} podium probability at the {race}, which is "
            f"{'above' if out['predicted_podium'] else 'below'} its {out['threshold']:.1%} threshold, so it predicts {cls}. "
            f"Starting from the average of {out['shap_base']:.1%}, the inputs that pushed the estimate up most were: {up}; "
            f"down: {down}. These are what the model relies on, not causes.")


class PredictionService:
    """Glue for the prediction view: chat-mode defaults, validation, model, SHAP/LIME, graph facts, LLM explanation."""

    def __init__(self, kg=None, builder=None, model=None):
        from prediction.prerace_features import PreRaceFeatureBuilder
        self.kg = kg
        self.b = builder or PreRaceFeatureBuilder()
        self.m = model or PodiumModel()
        self.cons = self.b.df["constructors"].set_index("constructorId")

    def driver_name(self, driver_id):
        d = self.b.drivers.loc[driver_id]
        return f"{d['forename']} {d['surname']}"

    def info(self, driver_id, race_id, constructor_id=None):
        """Pre-race values computed from the M1 CSVs (the chat mode's gray defaults) and the race details."""
        r = self.b.races.loc[race_id]
        built = self.b.build(driver_id, race_id, constructor_id)
        vals = {f: built["features"].get(f) for f in FEATURE_SPEC if f in built["features"]}
        vals["field_size"] = built.get("field_size")
        vals = {k: (None if v is None or (isinstance(v, float) and np.isnan(v)) else v) for k, v in vals.items()}
        cid = built.get("constructorId")
        return {"driverId": int(driver_id), "raceId": int(race_id), "constructorId": None if cid is None else int(cid),
                "driver": self.driver_name(driver_id), "race": f"{int(r['year'])} {r['name']}", "year": int(r["year"]),
                "race_date": str(pd.Timestamp(r["date"]).date()), "circuitId": int(r["circuitId"]),
                "constructor": None if cid is None else self.cons.loc[cid, "name"],
                "defaults": vals, "unknown_defaults": [k for k, v in vals.items() if v is None],
                "on_grid": built.get("on_grid"), "provenance": built.get("provenance"), "sprint": built.get("sprint"),
                "actual": self.b.actual_finish(driver_id, race_id)}

    def graph_facts(self, info):
        """Pre-race facts from the knowledge graph, every one filtered to races strictly before the race date.
        [] when the graph cannot be reached: the brief uses the facts "when they are available"."""
        from neo4j.exceptions import DriverError, Neo4jError
        from retrieval.templates import T
        if self.kg is None:
            return []
        calls = [("ctx_driver_at_circuit_before", {"driverId": info["driverId"], "circuitId": info["circuitId"], "beforeDate": info["race_date"]}),
                 ("ctx_driver_season_before", {"driverId": info["driverId"], "yearFrom": info["year"], "beforeDate": info["race_date"]})]
        if info.get("constructorId") is not None:
            calls.append(("ctx_constructor_reliability_before", {"constructorId": info["constructorId"], "yearFrom": info["year"] - 3,
                                                                 "beforeDate": info["race_date"]}))
        out = []
        for name, params in calls:
            try:
                rows, _, ms = self.kg.run(T[name].cypher, params)
            except (DriverError, Neo4jError):
                return []
            out.append({"template": name, "params": params, "cypher": T[name].cypher.strip(), "rows": rows, "scope": T[name].scope})
        return out

    def run(self, info, values, unknown=(), models=(), with_lime=False, call_llm=True):
        """Validate -> refuse (no probability) or predict + explain."""
        from llm import providers
        from llm.prompts import build_explanation_prompt
        row, errors = self.m.validate(values, unknown)
        if errors:
            return {"kind": "refuse", "errors": errors}
        out = self.m.predict(row, with_lime=with_lime)
        facts = self.graph_facts(info)
        feats = {FEATURE_SPEC[f]["label"] if f in FEATURE_SPEC else f: (None if np.isnan(v) else round(float(v), 4)) for f, v in row.items()}
        lab = lambda f: FEATURE_SPEC[f]["label"] if f in FEATURE_SPEC else "Grid position as share of the field"
        top_pos = {lab(f): pp(v) for f, v in out["top_positive"]}
        top_neg = {lab(f): pp(v) for f, v in out["top_negative"]}
        g = self.m.global_imp.get("m1_published", self.m.global_imp)
        prompt = build_explanation_prompt(info["driver"], info["race"], out["probability"], out["threshold"], out["predicted_podium"],
                                          feats, top_pos, top_neg, g, [{"source": f["template"], "rows": f["rows"]} for f in facts])
        res = {"kind": "predict", **out, "facts": facts, "prompt": prompt, "features_used": row,
               "fallback": fallback_explanation(info["driver"], info["race"], out), "explanations": []}
        for mdl in models:
            a = providers.call(mdl, prompt) if call_llm else {"text": None, "model": mdl, "error": providers.API_ERROR}
            if a.get("text"):
                a["fidelity"] = explanation_fidelity(a["text"], out)
            res["explanations"].append(a)
        return res
