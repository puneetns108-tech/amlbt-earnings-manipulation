"""Figures for the report. AI disclosure: generated with Claude (Anthropic).

Usage: python src/figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R, F = Path("results"), Path("figures")
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#666666"
LABEL = {"M": "Approx. M-Score", "M-Score": "Approx. M-Score",
         "LR-B8": "LR (B8)", "RF-B8": "RF (B8)", "XGB-B8": "XGB (B8)",
         "LR-EXT": "LR (ext.)", "RF-EXT": "RF (ext.)", "XGB-EXT": "XGB (ext.)"}

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6, "lines.linewidth": 1.4})


def save(fig, name):
    F.mkdir(exist_ok=True)
    fig.savefig(F / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def contrasts():
    c = pd.read_csv(R / "contrasts.csv")
    c = c[c.period == "2003-08"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.1), sharey=True)
    for ax, metric, title, scale in [(axes[0], "pr_auc", "Change in PR-AUC", 1),
                                     (axes[1], "recall@10", "Change in Recall@10% (points)", 100)]:
        d = c[c.metric == metric].reset_index(drop=True)
        for i, r in d.iterrows():
            colour, mark = (BLUE, "o") if r.effect == "model" else (ORANGE, "s")
            ax.plot([r.lo * scale, r.hi * scale], [i, i], color=colour)
            ax.plot(r["diff"] * scale, i, mark, color=colour, ms=5)
        ax.axvline(0, color=GREY, lw=0.8, ls="--")
        ax.set_title(title, fontsize=8)
        ax.set_yticks(range(len(d)))
        ax.set_yticklabels([f"{LABEL[r.a]} - {LABEL[r.b]}" for r in d.itertuples()])
    axes[0].invert_yaxis()
    axes[0].plot([], [], "o-", color=BLUE, label="model class")
    axes[0].plot([], [], "s-", color=ORANGE, label="added features")
    axes[0].legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    save(fig, "contrasts")


def by_year():
    m = pd.read_csv(R / "metrics_by_year.csv")
    fig, ax = plt.subplots(figsize=(3.45, 2.1))
    for model, colour, mark in [("M", BLUE, "o"), ("XGB-B8", ORANGE, "s"),
                                ("LR-EXT", AQUA, "^")]:
        d = m[m.model == model].sort_values("year")
        ax.plot(d.year, d["recall@10"] * 100, marker=mark, ms=3.5, color=colour,
                label=LABEL[model])
    ax.axvline(2008.5, color=GREY, lw=0.8, ls="--")
    ax.axhline(10, color=GREY, lw=0.8, ls=":")
    ax.set_ylabel("Recall@10% (%)")
    ax.set_xlabel("Test year (dashed: end of main window; dotted: random)")
    ax.set_xticks(range(2003, 2015, 2))
    ax.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "by_year")


def importance():
    s = pd.read_csv(R / "importance_mean.csv", index_col="feature")
    order = ["DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "TATA", "LVGI"]
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.9), sharey=True, sharex=True)
    for ax, model in zip(axes, ["M-Score", "LR-B8", "RF-B8", "XGB-B8"]):
        v = s.loc[order, model] * 100
        ax.barh(order, v, color=BLUE, height=0.7)
        ax.set_title(LABEL[model], fontsize=8)
        ax.set_xlabel("share (%)")
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "importance")


if __name__ == "__main__":
    contrasts()
    by_year()
    importance()
    print("figures written")
