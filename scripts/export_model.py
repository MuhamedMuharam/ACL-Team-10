"""Step 1: rebuild the Milestone 1 logistic regression exactly as in the notebook and save it to models/.

What is saved (models/):
  podium_lr.joblib        the fitted Pipeline(impute -> scale -> LogisticRegression), i.e. model + full preprocessing
  model_meta.json         threshold (tuned on validation, D22), feature order, valid input ranges, checks
  shap_background.csv     the 100-row SHAP background (training rows 2003-2019, as SHAP's Independent masker picks them)
  shap_global.json        SHAP global importance: the M1 notebook's published findings + mean |SHAP| recomputed here
  lime_train_median.csv   median-filled training rows, the data LIME samples from in M1 (cell 127)

Run:  .venv/bin/python scripts/export_model.py
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prediction.m1_features import FEATURE_GROUPS, FEATURES, REPO  # noqa: E402
from prediction.m1_features import build_model_table, load_tables, split_of  # noqa: E402

SEED = 42
MODELS_DIR = os.path.join(REPO, "models")

# Published Milestone 1 results this export must reproduce (notebook outputs, cells 102 / 121 / 123).
M1_THRESHOLD = 0.241
M1_TEST_PR_AUC = 0.722
M1_VER_SPA23 = 0.734655
M1_SHAP_BASE = 0.155024
# M1 notebook, cell 121: share of the logistic regression's total mean |SHAP| per feature group (explained test rows)
# and its five features with the largest mean |SHAP|.
M1_GROUP_SHARE_PCT = {"grid": 37.6, "qualifying": 20.2, "form": 20.0, "standings": 16.5, "context": 5.7}
M1_TOP5 = ["grid_pos", "quali_position", "con_avg_finish_last5", "drv_podium_rate_last5", "con_pts_share_before"]


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.nanargmax(f1[:-1])])


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    df = load_tables()
    mt = build_model_table(df)

    # The rebuilt table must equal the one the notebook saved (milestone1/outputs/f1_modeling_table.csv).
    saved_path = os.path.join(REPO, "milestone1", "outputs", "f1_modeling_table.csv")
    if os.path.exists(saved_path):
        saved = pd.read_csv(saved_path, parse_dates=["date"])
        a = mt.set_index(["raceId", "driverId"]).sort_index()
        b = saved.set_index(["raceId", "driverId"]).sort_index()
        assert a.index.equals(b.index), "row set differs from the notebook's modeling table"
        cols = FEATURES + ["field_size", "pit_lane_start", "podium"]
        diff = {c: float(np.nanmax(np.abs(a[c].astype(float) - b[c].astype(float)))) if a[c].notna().any() else 0.0 for c in cols}
        nan_mismatch = {c: int((a[c].isna() != b[c].isna()).sum()) for c in cols}
        assert max(diff.values()) < 1e-6 and sum(nan_mismatch.values()) == 0, (diff, nan_mismatch)
        print(f"modeling table matches milestone1/outputs/f1_modeling_table.csv: {len(a)} rows, max abs diff {max(diff.values()):.1e}")
    else:
        print("milestone1/outputs/f1_modeling_table.csv not found, skipping the table comparison")

    mt["split"] = split_of(mt["year"])
    train, val, test = (mt[mt["split"] == s] for s in ("train", "validation", "test"))
    X_train, y_train = train[FEATURES], train["podium"]

    # D19: median imputation + indicators, then scaling, fitted on train only; C = 1.0 default (cell 87 / 102)
    pipe = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                     ("scale", StandardScaler()),
                     ("model", LogisticRegression(max_iter=3000))])
    pipe.fit(X_train, y_train)
    p_val = pipe.predict_proba(val[FEATURES])[:, 1]
    p_test = pipe.predict_proba(test[FEATURES])[:, 1]
    thr = best_f1_threshold(val["podium"], p_val)
    pr_auc = average_precision_score(test["podium"], p_test)

    races = df["races"]
    spa23 = races[(races["year"] == 2023) & (races["round"] == 12)]["raceId"].iloc[0]
    ver = df["drivers"].loc[df["drivers"]["driverRef"] == "max_verstappen", "driverId"].iloc[0]
    ver_rec = test[(test["raceId"] == spa23) & (test["driverId"] == ver)]
    p_ver = float(pipe.predict_proba(ver_rec[FEATURES])[0, 1])

    print(f"threshold {thr:.6f} (M1 {M1_THRESHOLD}) | test PR-AUC {pr_auc:.4f} (M1 {M1_TEST_PR_AUC}) | "
          f"Verstappen Spa 2023 {p_ver:.6f} (M1 {M1_VER_SPA23})")
    assert round(thr, 3) == M1_THRESHOLD
    assert round(pr_auc, 3) == M1_TEST_PR_AUC
    assert abs(p_ver - M1_VER_SPA23) < 1e-5

    # SHAP background exactly as in M1 cell 121: Independent masker, max_samples=100 on train rows >= 2003.
    masker = shap.maskers.Independent(X_train[train["year"] >= 2003], max_samples=100)
    background = pd.DataFrame(masker.data, columns=FEATURES)

    def predict_fn(data):
        return pipe.predict_proba(pd.DataFrame(data, columns=FEATURES))[:, 1]

    explainer = shap.PermutationExplainer(predict_fn, shap.maskers.Independent(background, max_samples=100), seed=SEED)
    sv_ver = explainer(ver_rec[FEATURES], silent=True)
    base_value = float(sv_ver.base_values[0])
    print(f"SHAP base value {base_value:.6f} (M1 {M1_SHAP_BASE}); base + contributions = "
          f"{base_value + sv_ver.values.sum():.6f}")
    assert abs(base_value - M1_SHAP_BASE) < 1e-5

    # Global importance recomputed on 300 random test rows + Verstappen (M1 also added each model's
    # most confident miss, which needs the other four M1 models, so this is a close but not identical row set).
    rows = sorted(set(test[FEATURES].sample(300, random_state=SEED).index) | set(ver_rec.index))
    sv = explainer(test.loc[rows, FEATURES], silent=True)
    mean_abs = pd.Series(np.abs(sv.values).mean(axis=0), index=FEATURES).sort_values(ascending=False)
    group_of = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
    share = (mean_abs.groupby(mean_abs.index.map(group_of)).sum() / mean_abs.sum() * 100).round(1)
    print("recomputed group share %:", share.to_dict(), "| top 5:", list(mean_abs.index[:5]))

    # Valid ranges for the manual input form: min/max over every row the model can score (1950-2024), from the data.
    ranges = {}
    for f in FEATURES + ["field_size"]:
        s = mt[f].dropna()
        ranges[f] = {"min": float(s.min()), "max": float(s.max()), "p01": float(s.quantile(0.01)),
                     "p99": float(s.quantile(0.99)), "median_train": float(X_train[f].median()) if f in FEATURES else
                     float(train[f].median()), "missing_pct_train": float(X_train[f].isna().mean() * 100) if f in FEATURES else 0.0}

    joblib.dump(pipe, os.path.join(MODELS_DIR, "podium_lr.joblib"))
    background.to_csv(os.path.join(MODELS_DIR, "shap_background.csv"), index=False)
    lime_train = pd.DataFrame(SimpleImputer(strategy="median").fit(X_train).transform(X_train), columns=FEATURES)
    lime_train.to_csv(os.path.join(MODELS_DIR, "lime_train_median.csv.gz"), index=False, compression="gzip")
    meta = {
        "model": "1. logistic regression (baseline), Milestone 1 recommended model (D24)",
        "features": FEATURES, "feature_groups": FEATURE_GROUPS,
        "threshold": thr, "train_seasons": "1950-2019", "validation_seasons": "2020-2021", "test_seasons": "2022-2024",
        "valid_ranges": ranges,
        "checks": {"test_pr_auc": pr_auc, "verstappen_spa_2023_probability": p_ver, "shap_base_value": base_value},
        "versions": {"scikit-learn": sklearn.__version__, "shap": shap.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "shap_explainer": "shap.PermutationExplainer(predict_proba[:,1], Independent(background, 100), seed=42)",
    }
    json.dump(meta, open(os.path.join(MODELS_DIR, "model_meta.json"), "w", encoding="utf-8"), indent=2)
    json.dump({
        "m1_published": {"source": "F1_Podium_Prediction.ipynb, Section 11.2 (cell 121), logistic regression",
                         "group_share_pct": M1_GROUP_SHARE_PCT, "top5_features": M1_TOP5},
        "recomputed": {"rows": f"{len(rows)} test rows (300 random, seed 42, + Verstappen Spa 2023)",
                       "mean_abs_shap": mean_abs.round(5).to_dict(), "group_share_pct": share.to_dict()},
    }, open(os.path.join(MODELS_DIR, "shap_global.json"), "w", encoding="utf-8"), indent=2)
    print("saved to", MODELS_DIR)


if __name__ == "__main__":
    main()
