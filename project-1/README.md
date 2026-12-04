# Can Machine Learning Beat the Beneish M-Score?

Detecting potential earnings manipulation with interpretable models.
AMLBT project, Goa Institute of Management: Puneet Sharma and
Anjali Yadav.

## AI use
The source code, this README, the figures and tables, and the report text were
generated with Claude (Anthropic). See the AI Use Declaration in the report.

## Run
```bash
pip install -r requirements.txt
# download the source CSV into data/ (see data/README.md)
bash run_all.sh        # about 25-30 minutes on 2 CPU cores
```

## Layout
| Path | Content |
|---|---|
| `src/features.py` | feature construction and approximate M-Score |
| `src/run_experiment.py` | expanding-window training, tuning, thresholds, attributions |
| `src/analysis.py` | metrics, firm-clustered bootstrap, sensitivity, cost |
| `src/figures.py`, `src/make_tables.py` | figures and LaTeX tables from `results/` |
| `results/` | saved predictions, metrics and run metadata |
| `report/` | IEEE LaTeX source |

## Features
`t` is the fiscal year, `t-1` the previous year of the same firm. Names are
Compustat mnemonics. A ratio with a zero denominator is undefined.

| Name | Definition |
|---|---|
| DSRI | (rect/sale)_t / (rect/sale)_{t-1} |
| GM | (sale - cogs)/sale |
| GMI | GM_{t-1} / GM_t |
| AQ | 1 - (act + ppegt)/at (gross PP&E) |
| AQI | AQ_t / AQ_{t-1} |
| SGI | sale_t / sale_{t-1} |
| DEP | dp/(dp + ppegt) (gross PP&E) |
| DEPI | DEP_{t-1} / DEP_t |
| SGAI | constant 1 (no SG&A item) |
| TATA | [(d_act - d_che) - (d_lct - d_dlc - d_txp) - dp_t] / at_t |
| LEV | (lct + dltt)/at |
| LVGI | LEV_t / LEV_{t-1} |
| REC_GROWTH | rect_t / rect_{t-1} - 1 |
| INV_GROWTH | invt_t / invt_{t-1} - 1 |
| ROA | ni / at |
| SOFT_ASSETS | `soft_assets` column of the source file |
| LEVERAGE | LEV_t |
| GROSS_MARGIN | GM_t |

Rows need a previous year and all eight indices defined. Undefined added variables
are imputed with the training median.

## Protocol
- Test years 2003-2008 (main) and 2009-2014 (transfer check); train on years <= t-2.
- Training positives sharing an enforcement case (`p_aaer`) with a test positive are removed.
- Winsorise 1%/99%, median impute, scale (LR): fitted on training folds only.
- Grid search on PR-AUC, 3 folds grouped by firm (not time-ordered). Grids and the
  chosen values per year are in `results/run_metadata.json`.
- Cut-offs from out-of-fold training scores. Seed 42.
- 95% intervals: 1000 firm-level bootstrap replicates with predictions held fixed.
