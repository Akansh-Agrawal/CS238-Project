#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-python3}"
PYTHONDONTWRITEBYTECODE=1 "$PYTHON_BIN" model/alert_sensitivity.py \
  --alert-budget 24 \
  --alert-costs 0 50 150 \
  --accuracies 0.8 0.9 1.0 \
  --horizons 6 24 \
  --methods sarsop \
  --skip-baselines \
  --sarsop-max-beliefs 32 \
  --seed 0 \
  --workers 4 \
  --compare-to results/alert_sensitivity_budget24/summary.csv \
  --out results/sarsop_comparison_budget24
