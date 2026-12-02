# Post-milestone evaluation

The 24-hour HMM grid policy had lower average cost than the rule baseline on 91 held-out CAISO days, with a paired interval that includes zero and slightly higher average unserved energy. In 1,000 fitted-HMM simulations, the grid policy closed **88.7% of the rule-to-oracle cost gap**. Paid alerts had value for the proxy grid policy under some tested conditions. The HMM grid policy bought zero alerts at either paid fee.

## Held-out CAISO replay

| Policy | Normalized cost per day | Normalized unserved energy per day | Alerts per day |
| --- | ---: | ---: | ---: |
| Rule, alerts disabled | 1358.60 | 0.050187 | 0 |
| MPC, 6 hours, alerts disabled | 1362.58 | 0.052613 | 0 |
| HMM grid, alerts disabled | 1356.90 | 0.051289 | 0 |
| HMM PBVI, alerts disabled | 1356.95 | 0.051289 | 0 |
| Proxy grid, alerts disabled | 1360.96 | 0.049378 | 0 |
| Proxy grid, $50, 90% accuracy, K=3 | 1359.97 | 0.047760 | 1.90 |
| Proxy grid, $50, 90% accuracy, K=24 | 1357.82 | 0.044255 | 11.90 |

- **Hedging.** Compared with the rule baseline, HMM grid cost changed by **−1.70** per day (paired 95% CI −3.74 to +0.51) and unserved energy rose by 0.001102 (0 to +0.003307). Grid and PBVI had nearly identical average results.
- **HMM alerts.** Across 80%, 90% and 100% accuracy, HMM grid bought zero alerts at $50 and $150. At 90% accuracy with free alerts, relaxing the budget from three to 24 raised purchases from 2.98 to 19.01 per day. The cost change was −0.046 (−0.128 to +0.010), and unserved energy was identical.
- **Proxy alerts.** With a three-alert budget, a $50 fee and 90% accuracy, proxy grid bought 1.90 alerts per day and reduced cost by **0.99** relative to its own alerts-disabled run (paired 95% CI for the change −1.89 to −0.31). Average unserved energy fell by 0.001618, with an interval that reaches zero. With 24 available alerts, the cost reduction was 3.15 (−7.43 to −0.56), with 11.90 purchases per day. The direct cost comparison between the two budgets includes zero at this fee and accuracy.
- **Archived proxy PBVI.** With free perfect alerts, the archived capped run recorded **1358.87** cost, **0.043716** unserved energy and **3.00** alerts per day. The 24-alert run recorded **1355.70**, **0.039672** and **19.01**. The paired 95% interval for the budget-related cost change was −6.77 to −0.34. The unserved-energy interval was −0.010514 to +0.001618. These values use the committed per-day traces. [K=3 trace](../alert_sensitivity/proxy_pbvi_h24_cost0_accuracy1_seed0.csv), [K=24 trace](../alert_sensitivity_budget24/proxy_pbvi_h24_cost0_accuracy1_seed0.csv)

The main operating scenario uses K=3. K=24 tests what policies do when they can buy an alert every hour. The plots and intervals for the new sweep use the 24-hour grid. The archived PBVI sweep provides a separate solver comparison at perfect accuracy. [Alert heatmaps](alert_value_heatmaps.png), [Cost and unserved-energy frontier](cost_unserved_frontier.png)

## Fitted-HMM simulation

| Policy | Normalized cost per day | Normalized unserved energy per day | Alerts per day | Cost above oracle, paired 95% CI |
| --- | ---: | ---: | ---: | ---: |
| Rule | 635.21 | 0.006737 | 0 | 5.64 [5.02, 6.27] |
| MPC, 6 hours | 634.14 | 0.007166 | 0 | 4.57 [3.96, 5.18] |
| HMM grid, alerts disabled | 630.21 | 0.007360 | 0 | 0.64 [0.21, 1.07] |
| HMM PBVI, alerts disabled | 630.21 | 0.007360 | 0 | 0.63 [0.21, 1.05] |
| HMM grid, free perfect alerts, K=3 | 630.21 | 0.007360 | 2.99 | 0.64 [0.21, 1.06] |
| Latent-state oracle | 629.57 | 0.007138 | 0 | 0 |

Switching from the rule policy to HMM grid saved 5.00 units of normalized daily cost (95% CI 4.30 to 5.68). Free perfect proxy alerts changed daily grid cost by less than 0.001 on average (−0.0174 to +0.0180) and left unserved energy unchanged. At $50 and 90% accuracy, both HMM solvers bought zero alerts in simulation. The oracle minimizes expected total cost using the same battery, reward and 24-hour forecasts. It observes the current latent regime before the action. Load, price and the proxy label for that hour are realized afterward. Replay has no oracle column because the latent regime is unobserved on CAISO days. [Oracle gap and paired intervals](oracle_gap.png)

The simulator draws independent daily HMM paths and samples whole day-ahead forecast profiles from the training data. It keeps residual and price pairs together. Training responsibilities weight the pairs within each passive bin and proxy label. Smoothed labels with no matching pair in a bin use the bin's pairs and keep the sampled label. Grid, PBVI and the oracle use expected stage costs from this same joint distribution in simulation. The replay sweep uses the original stage-cost weights. All policies use the same realized episodes and midpoint battery reset.

## High-demand calibration

| Pre-hour predictor | Predicted high-demand share | Brier score | Log loss |
| --- | ---: | ---: | ---: |
| HMM | 0.35% | 0.01452 | 0.08086 |
| HMM with validation-fitted intercept | 7.27% | 0.01880 | 0.10814 |
| Proxy | 2.92% | 0.01533 | 0.05498 |

High demand accounted for 32 of 2,184 holdout hours (1.47%) and 76 of 24,000 simulated hours (0.32%). The adjustment fitted a single log-odds intercept on the final 55 training days, using pre-hour forecasts from an HMM fitted on the earlier 216 days. The adjustment overshot held-out frequency and worsened both scores, so the policy benchmark uses the original HMM. The simulator's low high-demand rate limits what the oracle experiment establishes about reliability in rare stress periods. [Reliability plot](high_demand_calibration.png), [Calibration bins](calibration_bins.csv)

## Reproduce the experiment

The chronological split uses 271 training days and 91 replay days. The sweep crosses fees of $0, $50 and $150, accuracies of 80%, 90% and 100%, and budgets of three and 24. It uses noise seeds 0, 1 and 2 for imperfect alerts and one run for deterministic settings. Each seed gives the same potential report to every configuration for the same hour. Paired intervals average the seeds within each day, then resample matched days using seven-day blocks for CAISO replay and individual days for the independent simulations. Intervals are pointwise across configurations.

The rule and six-hour MPC baselines run without alerts in this comparison. Costs and unserved energy are divided by the mean training-period load. Costs include modeled energy, shortages and alert fees. Alert fees are in dollars before normalization. The repository's existing finite-horizon SARSOP-style results remain a separate solver benchmark. [SARSOP-style results](../sarsop_comparison_budget24/summary.csv)

```sh
python -m pip install -r requirements-pomdp.txt matplotlib
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python model/post_milestone.py --workers 10
python scripts/plot_post_milestone.py results/post_milestone
python -m unittest discover -s model
```

[Manifest](manifest.json) · [Daily policy results](daily.csv.gz) · [Summary by setting](summary.csv) · [Paired differences and intervals](paired_differences.csv) · [Calibration scores](calibration_scores.csv)
