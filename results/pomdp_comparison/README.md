# Historical proxy-model POMDP comparison

Grid and PBVI beat six-hour MPC slightly on this split, but the rule-based baseline has the lowest mean cost. The 24-hour grid planner has the lowest mean unserved energy.

All full-test rows use the same 91 dates (2026-08-02 through 2026-10-31), 271 training days, the original environment and baselines, default parameters, and seed 0. No earlier formulation/data changes are included.

Costs and unserved energy are daily totals divided by the training-period mean load. Lower is better. `Alerts` means purchases are allowed; each policy decides whether to buy.

| Method | Horizon | Alerts | Mean cost/day | Mean energy cost/day | Mean unserved/day | Alerts/day |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Rule | n/a | Off | 1358.5987 | 1333.5055 | 0.050187 | 0.000 |
| Rule | n/a | On | 1358.6128 | 1333.5190 | 0.050187 | 0.253 |
| MPC | 6 | Off | 1362.5839 | 1336.2774 | 0.052613 | 0.000 |
| MPC | 6 | On | 1362.3657 | 1336.0528 | 0.052613 | 3.000 |
| MPC | 24 | Off | 1361.8989 | 1335.9969 | 0.051804 | 0.000 |
| Grid | 6 | Off | 1361.2182 | 1335.7205 | 0.050995 | 0.000 |
| Grid | 6 | On | 1360.8308 | 1335.7320 | 0.050187 | 2.571 |
| Grid | 24 | Off | 1360.9650 | 1336.2761 | 0.049378 | 0.000 |
| Grid | 24 | On | 1359.9430 | 1336.0588 | 0.047760 | 1.912 |
| PBVI | 6 | Off | 1361.5662 | 1335.6642 | 0.051804 | 0.000 |
| PBVI | 6 | On | 1360.9888 | 1335.8891 | 0.050187 | 2.989 |
| PBVI | 24 | Off | 1361.5416 | 1335.6396 | 0.051804 | 0.000 |
| PBVI | 24 | On | 1361.3474 | 1335.8433 | 0.050995 | 2.989 |

## Interpretation

* Grid with a 24-hour horizon and alerts lowers cost by 0.178% and unserved energy by 9.22% versus six-hour MPC with alerts.
* Against the rule baseline with alerts, the same grid policy costs 0.098% more while reducing unserved energy by 4.83%. Extra energy spending outweighs the avoided shortage penalties.
* PBVI does not improve on grid in these replays. Moving PBVI from 6 to 24 hours raises realized mean cost slightly. A longer planning horizon and a stronger planning algorithm do not guarantee better held-out performance under an approximate learned model.
* Only 32 of 2,184 test hours, spread over five days, carry the HIGH_DEMAND proxy label. Improvements in rare-event protection should therefore be interpreted cautiously.
* `paired_differences.csv` reports 95% intervals from 10,000 paired circular seven-day block resamples. They describe this split and one alert-noise seed; they do not establish generalization across seasons or stochastic seeds. The grid-24 cost difference versus the rule baseline includes zero.

## Coverage

The original 24-hour MPC with alerts was not replayed over the full split: its first planning call took about 41 seconds during profiling. Its implementation was preserved. The 24-hour MPC row above has alerts disabled.

## Files and reproduction

Proxy-policy per-day CSVs and the new 24h MPC baseline are saved beside this report. Other baseline rows reference the original files in `results/`; their canonical paths are recorded in `summary.csv`. `paired_differences.csv` contains paired comparisons, and `metadata.json` records parameters, input/source hashes, and evaluation coverage.

Grid/PBVI replay command (replace solver/horizon and omit `--allow-alerts` for the corresponding off row):

```sh
PYTHONDONTWRITEBYTECODE=1 python model/pomdp.py --solver grid --regime-model proxy --horizon 24 --allow-alerts --seed 0 --out results/pomdp_comparison/grid_h24_alerts.csv
```

Baselines were replayed using their unchanged `evaluate` functions on the same fitted training thresholds and chronological split. The refreshed rule and six-hour MPC results match the previously committed baseline outputs. To regenerate the summary from the saved CSVs:

```sh
PYTHONDONTWRITEBYTECODE=1 python results/pomdp_comparison/summarize.py
```
