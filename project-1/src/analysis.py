"""Metrics, uncertainty and robustness checks from the saved predictions.

AI disclosure: this file was generated with Claude (Anthropic).

Intervals are 95% percentile intervals from a firm-clustered paired bootstrap:
firms (gvkey) are resampled once per replicate and the same weights are applied
to every year and model. They do not include model re-fitting uncertainty.

Usage: python src/analysis.py --data data/clean_panel.csv.gz
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from features import BENEISH, PUBLISHED_CUTOFF, build_panel, m_score
from run_experiment import (COST_RATIOS, LATE_YEARS, MAIN_YEARS, SEED, preprocessor,
                            split)

N_BOOT = 1000
MODELS = ["M", "LR-B8", "RF-B8", "XGB-B8", "LR-EXT", "RF-EXT", "XGB-EXT"]
CONTRASTS = [("model", "LR-B8", "M"), ("model", "RF-B8", "M"), ("model", "XGB-B8", "M"),
             ("feature", "LR-EXT", "LR-B8"), ("feature", "RF-EXT", "RF-B8"),
             ("feature", "XGB-EXT", "XGB-B8")]
PERIODS = {"2003-08": MAIN_YEARS, "2009-14": LATE_YEARS}


def ap_recall(y_sorted, w_sorted, last):
    """Weighted average precision and recall in the top 10% (pre-sorted by score)."""
    tp = np.cumsum(w_sorted * y_sorted)
    n = np.cumsum(w_sorted)
    total = tp[-1]
    if total == 0:
        return np.nan, np.nan
    tp_l, n_l = tp[last], n[last]
    precision = tp_l / np.maximum(n_l, 1e-12)
    ap = float(np.sum(np.diff(np.r_[0.0, tp_l]) * precision) / total)
    budget = 0.10 * n[-1]
    i = np.searchsorted(n, budget, side="right")
    return ap, float((tp[i - 1] if i else 0.0) / total)


def prepare(preds, year, col):
    d = preds[preds.fyear == year]
    s = d[col].to_numpy()
    order = np.argsort(-s, kind="stable")
    s = s[order]
    return (d.misstate.to_numpy(float)[order], d.firm.to_numpy()[order],
            np.r_[s[1:] != s[:-1], True])


def bootstrap(preds, years, cols):
    """Array [replicate, model, (PR-AUC, Recall@10%)] of year-averaged metrics."""
    rng = np.random.default_rng(SEED)
    sub = preds[preds.fyear.isin(years)].copy()
    sub["firm"] = pd.factorize(sub.gvkey)[0]
    n_firms = sub.firm.max() + 1
    cache = {(y, c): prepare(sub, y, c) for y in years for c in cols}
    out = np.zeros((N_BOOT + 1, len(cols), 2))
    for b in range(N_BOOT + 1):           # replicate 0 is the point estimate
        w = (np.ones(n_firms) if b == 0 else
             np.bincount(rng.integers(0, n_firms, n_firms), minlength=n_firms))
        for j, c in enumerate(cols):
            vals = [ap_recall(cache[y, c][0], w[cache[y, c][1]].astype(float),
                              cache[y, c][2]) for y in years]
            out[b, j] = np.nanmean(vals, axis=0)
    return out


def ranking_metrics(preds, cols):
    rows = []
    for year, d in preds.groupby("fyear"):
        y = d.misstate.to_numpy(int)
        for c in cols:
            s = d[c].to_numpy()
            hits = y[np.argsort(-s, kind="stable")]
            row = {"year": year, "model": c, "n": len(y), "positives": int(y.sum()),
                   "pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s)}
            for k in (1, 5, 10):
                top = int(np.floor(len(y) * k / 100))
                row[f"recall@{k}"] = hits[:top].sum() / y.sum()
                row[f"precision@{k}"] = hits[:top].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def threshold_metrics(preds, th):
    rows = []
    for year, d in preds[preds.fyear.isin(MAIN_YEARS)].groupby("fyear"):
        y = d.misstate.to_numpy(int)
        t = th[th.year == year].set_index("model")

        def add(label, col, f1_cut, cost_cuts):
            flag = d[col].to_numpy() >= f1_cut
            tp = (flag & (y == 1)).sum()
            row = {"year": year, "model": label,
                   "f1": 2 * tp / max(flag.sum() + y.sum(), 1), "flag_rate_f1": flag.mean()}
            for r, cut in cost_cuts.items():
                f = d[col].to_numpy() >= cut
                row[f"cost{r}"] = (r * (~f & (y == 1)).sum() + (f & (y == 0)).sum()) / len(y)
                row[f"flag_rate{r}"] = f.mean()
            rows.append(row)

        for c in MODELS:
            add(c, c, t.loc[c, "f1"], {r: t.loc[c, f"cost{r}"] for r in COST_RATIOS})
        add("M (published -1.78)", "M", PUBLISHED_CUTOFF,
            {r: PUBLISHED_CUTOFF for r in COST_RATIOS})
        add("Flag nothing", "M", np.inf, {r: np.inf for r in COST_RATIOS})
        add("Flag all", "M", -np.inf, {r: -np.inf for r in COST_RATIOS})
    return pd.DataFrame(rows).groupby("model", sort=False).mean().drop(columns="year")


def m_variants(panel):
    """Out-of-sample M-Score under alternative treatments of the adapted inputs."""
    frames = []
    for year in MAIN_YEARS:
        train, test, _ = split(panel, year)
        prep = Pipeline(preprocessor()).fit(train[BENEISH])
        X = pd.DataFrame(prep.transform(test[BENEISH]), columns=BENEISH)
        rsst = Pipeline(preprocessor()).fit(train[["TATA_RSST"]])

        def score(**changes):
            Z = X.copy()
            for k, v in changes.items():
                Z[k] = v
            return m_score(Z)

        out = test[["gvkey", "fyear", "misstate"]].copy()
        out["Approximate M (reference)"] = score()
        out["AQI neutral (=1)"] = score(AQI=1.0)
        out["DEPI neutral (=1)"] = score(DEPI=1.0)
        out["TATA neutral (=0)"] = score(TATA=0.0)
        out["AQI, DEPI, TATA neutral"] = score(AQI=1.0, DEPI=1.0, TATA=0.0)
        out["AQI=1 if asset share <= 0"] = score(
            AQI=np.where(test.AQ_NONPOSITIVE.to_numpy() == 1, 1.0, X.AQI))
        out["TATA from RSST accruals"] = score(
            TATA=rsst.transform(test[["TATA_RSST"]])[:, 0])
        out["No winsorisation"] = m_score(test[BENEISH])
        frames.append(out)
    return pd.concat(frames)


def interval(x):
    return np.nanpercentile(x, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="clean panel written by run_experiment.py")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    R = Path(args.results)
    preds = pd.read_csv(R / "predictions.csv.gz")
    th = pd.read_csv(R / "thresholds.csv")
    panel = pd.read_csv(args.data)

    serial = [c for c in preds.columns if c.endswith("|serialkept")]
    metrics = ranking_metrics(preds, MODELS + serial)
    metrics.to_csv(R / "metrics_by_year.csv", index=False)
    metrics["period"] = np.where(metrics.year <= 2008, "2003-08", "2009-14")
    summary = (metrics.drop(columns=["year", "n", "positives"])
               .groupby(["period", "model"]).agg(["mean", "std"]))
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(R / "metrics_summary.csv")

    rows = []
    for period, years in PERIODS.items():
        boot = bootstrap(preds, years, MODELS)
        for kind, a, b in CONTRASTS:
            diff = boot[:, MODELS.index(a)] - boot[:, MODELS.index(b)]
            for j, metric in enumerate(["pr_auc", "recall@10"]):
                lo, hi = interval(diff[1:, j])
                rows.append({"period": period, "effect": kind, "a": a, "b": b,
                             "metric": metric, "diff": diff[0, j], "lo": lo, "hi": hi})
    pd.DataFrame(rows).to_csv(R / "contrasts.csv", index=False)

    threshold_metrics(preds, th).to_csv(R / "threshold_metrics.csv")

    var = m_variants(panel)
    names = [c for c in var.columns if c not in ("gvkey", "fyear", "misstate")]
    boot = bootstrap(var, MAIN_YEARS, names)
    vm = ranking_metrics(var, names).groupby("model", sort=False).mean()
    rows = []
    ref = names[0]
    for j, name in enumerate(names):
        overlap = []
        for _, d in var.groupby("fyear"):
            k = int(len(d) * 0.10)
            a = set(d[ref].nlargest(k).index)
            overlap.append(len(a & set(d[name].nlargest(k).index)) / k)
        row = {"variant": name, "pr_auc": vm.loc[name, "pr_auc"],
               "roc_auc": vm.loc[name, "roc_auc"], "recall@10": vm.loc[name, "recall@10"],
               "top10_overlap": np.mean(overlap),
               "flag_rate_-1.78": float((var[name] > PUBLISHED_CUTOFF).mean())}
        for i, metric in enumerate(["pr_auc", "recall@10"]):
            diff = boot[:, j, i] - boot[:, 0, i]
            lo, hi = interval(diff[1:])
            row.update({f"d_{metric}": diff[0], f"d_{metric}_lo": lo, f"d_{metric}_hi": hi})
        rows.append(row)
    pd.DataFrame(rows).to_csv(R / "mscore_sensitivity.csv", index=False)

    imp = pd.read_csv(R / "importance.csv")
    shares = imp.groupby(["model", "feature"]).share.mean().unstack("model")
    shares.to_csv(R / "importance_mean.csv")
    varying = [f for f in BENEISH if f != "SGAI"]
    rho = {m: shares.loc[varying, m].corr(shares.loc[varying, "M-Score"], method="spearman")
           for m in ["LR-B8", "RF-B8", "XGB-B8"]}
    pd.Series(rho, name="spearman_rho").to_csv(R / "rank_agreement.csv")
    print("analysis complete")


if __name__ == "__main__":
    main()
