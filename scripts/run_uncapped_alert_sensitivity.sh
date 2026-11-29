#!/usr/bin/env bash
# One alert can be bought at most once per hour, so a 24-alert daily budget is
# the effectively uncapped comparison.  Results are intentionally written to
# a separate directory from the existing 3-alert sweep.
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-python3}"
PYTHONDONTWRITEBYTECODE=1 "$PYTHON_BIN" model/alert_sensitivity.py \
  --alert-budget 24 \
  --alert-costs 0 50 150 \
  --accuracies 0.8 0.9 1.0 \
  --horizons 6 24 \
  --seed 0 \
  --workers 4 \
  --out results/alert_sensitivity_budget24
