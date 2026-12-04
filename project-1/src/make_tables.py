"""LaTeX tables built directly from results/*.csv.

AI disclosure: this file was generated with Claude (Anthropic).

Usage: python src/make_tables.py
"""
import shutil
from pathlib import Path

import pandas as pd

R, T = Path("results"), Path("report/tables")
NAME = {"M": "Approx. M-Score", "LR-B8": "LR, B8", "RF-B8": "RF, B8",
        "XGB-B8": "XGB, B8", "LR-EXT": "LR, ext.", "RF-EXT": "RF, ext.",
        "XGB-EXT": "XGB, ext."}
ORDER = list(NAME)


def write(name, caption, label, spec, header, rows, wide=False, note=""):
    env = "table*" if wide else "table"
    body = "\n".join(r if r.startswith("\\") else r + r" \\" for r in rows)
    foot = f"\\\\[2pt]\\parbox{{0.95\\linewidth}}{{\\scriptsize {note}}}" if note else ""
    T.mkdir(parents=True, exist_ok=True)
    (T / f"{name}.tex").write_text(
        f"\\begin{{{env}}}[t]\n\\caption{{{caption}}}\\label{{{label}}}\n\\centering"
        f"\\footnotesize\\setlength{{\\tabcolsep}}{{4pt}}\n\\begin{{tabular}}{{{spec}}}\n"
        f"\\toprule\n{header} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}{foot}\n"
        f"\\end{{{env}}}\n")


def main():
    s = pd.read_csv(R / "metrics_summary.csv").set_index(["period", "model"])

    rows = []
    for m in ORDER:
        v = s.loc[("2003-08", m)]
        rows.append(f"{NAME[m]} & {v.pr_auc_mean:.4f} $\\pm$ {v.pr_auc_std:.4f} & "
                    f"{v.roc_auc_mean:.3f} $\\pm$ {v.roc_auc_std:.3f} & "
                    f"{100*v['recall@1_mean']:.1f} & {100*v['recall@5_mean']:.1f} & "
                    f"{100*v['recall@10_mean']:.1f} $\\pm$ {100*v['recall@10_std']:.1f} & "
                    f"{100*v['precision@10_mean']:.2f}")
    write("ranking", "Out-of-sample ranking performance, test years 2003--2008 "
          "(mean $\\pm$ s.d. over years)", "tab:rank", "lcccccc",
          "Model & PR-AUC & ROC-AUC & R@1\\% & R@5\\% & R@10\\% & P@10\\%", rows,
          wide=True, note="R = recall, P = precision, both in per cent. "
          "B8 = eight Beneish indices; ext. = B8 plus six variables.")

    c = pd.read_csv(R / "contrasts.csv")
    rows = []
    for period in ["2003-08", "2009-14"]:
        rows.append(f"\\multicolumn{{3}}{{l}}{{\\textit{{Test years {period.replace('-', '--')}}}}} \\\\")
        d = c[c.period == period]
        for (a, b), g in d.groupby(["a", "b"], sort=False):
            g = g.set_index("metric")
            p, q = g.loc["pr_auc"], g.loc["recall@10"]
            rows.append(f"{NAME[a].replace('Approx. ', '')} $-$ {NAME[b].replace('Approx. M-Score', 'M')} & "
                        f"{p['diff']:+.4f} [{p.lo:+.4f}, {p.hi:+.4f}] & "
                        f"{100*q['diff']:+.1f} [{100*q.lo:+.1f}, {100*q.hi:+.1f}]")
    write("contrasts", "Model-class effect (first three rows of each block) and "
          "added-feature effect (last three)", "tab:contrast", "lcc",
          "Contrast & $\\Delta$PR-AUC [95\\% CI] & $\\Delta$R@10\\%, points [95\\% CI]",
          rows, wide=True, note="Firm-clustered paired bootstrap, 1000 replicates, "
          "predictions held fixed; no multiplicity adjustment.")

    v = pd.read_csv(R / "mscore_sensitivity.csv")
    rows = []
    for _, r in v.iterrows():
        name = r.variant.replace("<=", "$\\leq$")
        delta = ("--" if r.variant.startswith("Approximate") else
                 f"{100*r['d_recall@10']:+.1f} [{100*r['d_recall@10_lo']:+.1f}, "
                 f"{100*r['d_recall@10_hi']:+.1f}]")
        rows.append(f"{name} & {r.pr_auc:.4f} & {100*r['recall@10']:.1f} & {delta} & "
                    f"{100*r.top10_overlap:.0f} & {100*r['flag_rate_-1.78']:.1f}")
    write("sensitivity", "Sensitivity of the approximate M-Score to each input "
          "adaptation, 2003--2008", "tab:sens", "lccccc",
          "Variant & PR-AUC & R@10\\% & $\\Delta$R@10\\% [95\\% CI] & Overlap & Flagged",
          rows, wide=True, note="Overlap: share of the reference top 10\\% still in the "
          "variant's top 10\\%. Flagged: share above the $-1.78$ cut-off. SGAI is a constant, "
          "so it shifts all scores equally and cannot change any ranking metric.")

    t = pd.read_csv(R / "threshold_metrics.csv").set_index("model")
    rows = []
    for m in ORDER + ["M (published -1.78)", "Flag nothing", "Flag all"]:
        label = NAME.get(m, m.replace("M (published -1.78)", "M at fixed $-1.78$"))
        rows.append(f"{label} & " + " & ".join(
            f"{t.loc[m, f'cost{r}']:.3f}" for r in (10, 20, 50, 100)))
    write("cost", "Mean cost per firm-year, $(r\\,FN+FP)/N$, 2003--2008", "tab:cost",
          "lcccc", "Model & $r{=}10$ & $r{=}20$ & $r{=}50$ & $r{=}100$", rows,
          note="Cut-offs minimise training cost on out-of-fold scores; "
          "$r=c_{FN}/c_{FP}$.")

    rows = []
    for m in ORDER:
        late = s.loc[("2009-14", m)]
        kept = s.loc[("2003-08", m if m == "M" else f"{m}|serialkept")]
        rows.append(f"{NAME[m]} & {late.pr_auc_mean:.4f} & {100*late['recall@10_mean']:.1f} & "
                    f"{kept.pr_auc_mean:.4f} & {100*kept['recall@10_mean']:.1f}")
    write("robust", "Later test years, and 2003--2008 without removing serial cases "
          "from training", "tab:robust", "lcccc",
          "& \\multicolumn{2}{c}{2009--2014} & \\multicolumn{2}{c}{Serial cases kept} \\\\\n"
          "Model & PR-AUC & R@10\\% & PR-AUC & R@10\\%", rows,
          note="The M-Score has no fitted weights, so serial-case handling does not affect it.")
    figs = Path("report/figures")
    figs.mkdir(parents=True, exist_ok=True)
    for f in ("by_year", "importance"):
        shutil.copy(f"figures/{f}.pdf", figs / f"{f}.pdf")
    print("tables written")


if __name__ == "__main__":
    main()
