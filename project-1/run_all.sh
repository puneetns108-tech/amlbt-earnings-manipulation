#!/usr/bin/env bash
# Reproduce every number, table and figure. AI disclosure: generated with Claude.
set -euo pipefail
cd "$(dirname "$0")"
python src/run_experiment.py --input data/data_FraudDetection_JAR2020.csv
python src/analysis.py --data data/clean_panel.csv.gz
python src/figures.py
python src/make_tables.py
if command -v pdflatex >/dev/null; then
  (cd report && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex >/dev/null)
fi
