"""Expanding-window training and out-of-sample scoring.

AI disclosure: this file was generated with Claude (Anthropic).

For each test year t, models see only years <= t-2. Pre-processing, tuning and
thresholds use training data only. Outputs:
  results/predictions.csv.gz   one row per test firm-year, one column per model
  results/thresholds.csv       thresholds fitted on out-of-fold training scores
  results/importance.csv       importance shares per test year
  results/run_metadata.json    versions, data hash, attrition, chosen settings

Usage: python src/run_experiment.py --input data/data_FraudDetection_JAR2020.csv
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from features import BENEISH, EXTENDED, COEF, build_panel, m_score

SEED = 42
MAIN_YEARS = list(range(2003, 2009))
LATE_YEARS = list(range(2009, 2015))
GAP = 2
COST_RATIOS = [10, 20, 50, 100]
FEATURE_SETS = {"B8": BENEISH, "EXT": EXTENDED}
GRIDS = {
    "LR": {"clf__C": [0.001, 0.01, 0.1, 1.0, 10.0]},
    "RF": {"clf__max_depth": [5, 10], "clf__min_samples_leaf": [50, 200]},
    "XGB": {"clf__max_depth": [2, 4], "clf__n_estimators": [100, 300],
            "clf__learning_rate": [0.02, 0.1]},
}


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to its training-set 1st and 99th percentiles."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)


def preprocessor():
    return [("winsor", Winsorizer()),
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True))]


def make_model(name, y_train):
    steps = preprocessor()
    if name == "LR":
        steps += [("scale", StandardScaler()),
                  ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))]
    elif name == "RF":
        steps += [("clf", RandomForestClassifier(
            n_estimators=200, class_weight="balanced_subsample", max_samples=0.5,
            max_features="sqrt", random_state=SEED, n_jobs=-1))]
    else:
        spw = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
        steps += [("clf", XGBClassifier(
            scale_pos_weight=spw, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=10, reg_lambda=5.0, tree_method="hist",
            eval_metric="logloss", random_state=SEED, n_jobs=-1))]
    return Pipeline(steps)


def tune(name, X, y, groups):
    """Grid search by PR-AUC with firm-grouped folds.

    Returns the refitted model, the chosen settings and the out-of-fold scores
    of those settings (used to fit thresholds without in-sample optimism).
    """
    folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED)
                 .split(X, y, groups))
    best = None
    for params in ParameterGrid(GRIDS[name]):
        oof, scores = np.zeros(len(y)), []
        for tr, va in folds:
            m = make_model(name, y[tr]).set_params(**params)
            m.fit(X.iloc[tr], y[tr])
            oof[va] = m.predict_proba(X.iloc[va])[:, 1]
            scores.append(average_precision_score(y[va], oof[va]))
        if best is None or np.mean(scores) > best[0]:
            best = (float(np.mean(scores)), params, oof)
    model = make_model(name, y).set_params(**best[1]).fit(X, y)
    return model, best[1], best[2]


def fit_thresholds(score, y):
    """Thresholds that maximise F1 and minimise (r*FN + FP)/N on training scores."""
    order = np.argsort(-score, kind="stable")
    s, t = score[order], y[order]
    tp = np.cumsum(t)
    fp = np.arange(1, len(t) + 1) - tp
    fn = t.sum() - tp
    last = np.r_[s[1:] != s[:-1], True]      # cut only between distinct scores
    f1 = np.where(last, 2 * tp / np.maximum(2 * tp + fp + fn, 1), -1)
    out = {"f1": float(s[np.argmax(f1)])}
    for r in COST_RATIOS:
        cost = np.where(last, (r * fn + fp) / len(t), np.inf)
        i = int(np.argmin(cost))
        flag_nothing = r * t.sum() / len(t)
        out[f"cost{r}"] = float("inf") if flag_nothing <= cost[i] else float(s[i])
    return out


def split(panel, year, drop_serial=True):
    train = panel[panel.fyear <= year - GAP]
    test = panel[panel.fyear == year]
    n_removed = 0
    if drop_serial:
        # a multi-year enforcement case must not appear on both sides
        cases = set(test.loc[test.misstate == 1, "p_aaer"].dropna())
        serial = (train.misstate == 1) & train.p_aaer.isin(cases)
        n_removed = int(serial.sum())
        train = train[~serial]
    return train, test, n_removed


def importance_rows(year, models, train, test):
    """Share of total attribution held by each input, per model."""
    rows = []

    def add(label, cols, values):
        values = np.asarray(values, float)
        for c, v in zip(cols, values / values.sum()):
            rows.append({"year": year, "model": label, "feature": c, "share": v})

    w = Pipeline(preprocessor()).fit(train[BENEISH])
    x_tr, x_te = w.transform(train[BENEISH]), w.transform(test[BENEISH])
    add("M-Score", BENEISH, np.abs([COEF[c] for c in BENEISH])
        * np.abs(x_te - x_tr.mean(axis=0)).mean(axis=0))

    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(test), size=min(1000, len(test)), replace=False)
    for (name, fs), model in models.items():
        cols = FEATURE_SETS[fs]
        Z = model[:-1].transform(test[cols])
        clf = model[-1]
        if name == "LR":
            add(f"{name}-{fs}", cols, np.abs(clf.coef_[0] * Z).mean(axis=0))
        elif name == "XGB":
            contrib = clf.get_booster().predict(
                xgboost.DMatrix(Z), pred_contribs=True)[:, :-1]
            add(f"{name}-{fs}", cols, np.abs(contrib).mean(axis=0))
        else:
            sv = shap.TreeExplainer(clf).shap_values(Z[sample], check_additivity=False)
            sv = sv[1] if isinstance(sv, list) else sv
            sv = sv[..., 1] if sv.ndim == 3 else sv
            add(f"{name}-{fs}", cols, np.abs(sv).mean(axis=0))
        if year == 2008 and name == "XGB":
            np.savez(RESULTS / f"shap_{name}_{fs}_2008.npz",
                     values=contrib, data=Z, features=np.array(cols))
    return rows


def main():
    global RESULTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    RESULTS = Path(args.out)
    RESULTS.mkdir(parents=True, exist_ok=True)

    raw_bytes = Path(args.input).read_bytes()
    panel, counts = build_panel(pd.read_csv(args.input))
    panel.to_csv(Path(args.input).parent / "clean_panel.csv.gz", index=False)
    print(counts, flush=True)

    preds, thresholds, importances, chosen = [], [], [], {}
    for year in MAIN_YEARS + LATE_YEARS:
        t0 = time.time()
        train, test, removed = split(panel, year)
        y = train.misstate.to_numpy(int)
        row = test[["gvkey", "fyear", "misstate"]].copy()

        # M-Score: winsorise/impute with training limits, no fitted coefficients
        prep = Pipeline(preprocessor()).fit(train[BENEISH])
        frame = lambda d: pd.DataFrame(prep.transform(d[BENEISH]), columns=BENEISH)
        s_train = m_score(frame(train))
        row["M"] = m_score(frame(test))
        thresholds.append({"year": year, "model": "M",
                           **fit_thresholds(s_train, y)})

        chosen[str(year)] = {"train_rows": len(train), "train_positives": int(y.sum()),
                             "serial_positives_removed": removed, "settings": {}}
        models = {}
        for fs, cols in FEATURE_SETS.items():
            for name in GRIDS:
                model, params, oof = tune(name, train[cols], y, train.gvkey.to_numpy())
                key = f"{name}-{fs}"
                row[key] = model.predict_proba(test[cols])[:, 1]
                thresholds.append({"year": year, "model": key, **fit_thresholds(oof, y)})
                chosen[str(year)]["settings"][key] = params
                models[(name, fs)] = model

        # same protocol without the serial-case removal (leakage check)
        tr_all, _, _ = split(panel, year, drop_serial=False)
        for fs, cols in FEATURE_SETS.items():
            for name in GRIDS:
                key = f"{name}-{fs}"
                m = make_model(name, tr_all.misstate.to_numpy(int)).set_params(
                    **chosen[str(year)]["settings"][key])
                m.fit(tr_all[cols], tr_all.misstate)
                row[f"{key}|serialkept"] = m.predict_proba(test[cols])[:, 1]

        if year in MAIN_YEARS:
            importances += importance_rows(year, models, train, test)
        preds.append(row)
        print(f"{year}: done in {time.time() - t0:.0f}s", flush=True)

    pd.concat(preds).to_csv(RESULTS / "predictions.csv.gz", index=False)
    pd.DataFrame(thresholds).to_csv(RESULTS / "thresholds.csv", index=False)
    pd.DataFrame(importances).to_csv(RESULTS / "importance.csv", index=False)
    meta = {
        "seed": SEED, "gap_years": GAP,
        "data_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "shap": shap.__version__},
        "attrition": counts, "grids": GRIDS, "per_year": chosen,
    }
    (RESULTS / "run_metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
