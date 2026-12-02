# Matched information and online planning experiments

## Evaluation protocol

- Fit on the first 271 complete CAISO days and replay the final 91 days. All controllers use the same battery and reward. The planners receive the same day-ahead forecasts. The rule baseline uses heuristics fitted on the training data. Cost and unserved energy are normalized by mean training load.
- Draw 256 independent fitted-HMM days. For the stress test, draw 1,000 days from a simulator that multiplies the conditional odds of the high-demand proxy by four within each latent-state and passive-observation pair. Keep the planning model fixed. The fitted simulation realized 23 high-demand hours out of 6,144 (0.37%). The stress test realized 291 out of 24,000 (1.21%). The replay realized 32 out of 2,184 (1.47%).
- The three-alert, $50, 90%-accurate setting is the paid-alert condition. Evaluate noisy alerts and stochastic search for seeds 0–2, with independent random streams for alert errors and planner sampling. All policies in an environment face the same realized episodes. Paired 95% intervals average the seeds within each day before resampling paired days. Use seven-day blocks in replay and individual days in simulation.

## 1. Matched 24-hour information ablation

| Comparison | Environment | Change in daily cost | Paired 95% CI |
| --- | --- | ---: | ---: |
| HMM grid passive minus HMM prior only | Replay | −2.423 | [−9.033, 1.930] |
| HMM grid passive minus HMM prior only | Fitted simulation | −2.161 | [−3.350, −0.994] |
| HMM grid passive minus HMM prior only | Stress simulation | −2.138 | [−3.005, −1.248] |
| HMM grid passive minus 24-hour MPC | Replay | −5.002 | [−6.520, −3.335] |
| HMM grid passive minus 24-hour MPC | Fitted simulation | −4.290 | [−5.428, −3.194] |

Prior-only dispatch minimizes expected cost using the same HMM stage costs and time-varying transitions as grid. It propagates the midnight belief without conditioning on observations. This comparison controls for the fitted model and lookahead horizon. The new 24-hour MPC run is a separate point-forecast benchmark and reproduces the archived cost, unserved energy, and alert count on all 91 days. Passive belief updates saved cost in both simulated environments. The replay interval was wider and included zero. The HMM grid with paid alerts available bought zero across these environments. [Information ablation plot](information_ablation.png), [Paired differences](paired_differences.csv)

## 2. Stress days and hourly cases

| Held-out subgroup | Days | Grid minus rule daily cost | Grid minus rule daily unserved energy |
| --- | ---: | ---: | ---: |
| No high-demand proxy hour | 86 | −2.176 | 0.000000 |
| At least one high-demand proxy hour | 5 | +6.457 | +0.020063 |

The point plot shows all five stress days. The August 23 trace is the day with the largest grid-minus-rule unserved-energy gap. At hour 12 both controllers entered at battery level 3. Grid charged at hours 12 and 13 with a pre-hour high-demand probability below 0.5%. The rule discharged in both hours. The day's grid-minus-rule differences were +41.21 cost and +0.100313 unserved energy. The September 8 trace has the most high-demand hours (16), and grid and rule had the same total unserved energy. Ties in case selection use the earliest date. The subgroups and cases are descriptive.

In the stress-shifted simulation, HMM grid saved 5.62 normalized cost units per day versus rule (paired 95% CI 4.48 to 6.72). The shift probes higher demand-proxy incidence under the fitted dynamics and modeled purchase caps. The five stress days supply a separate test on held-out load, price, and ramp patterns. [Stress-day figure](stress_day_analysis.png), [Per-day differences](replay_stress_differences.csv), [Hourly traces](stress_day_hourly.csv)

## 3. What an alert reveals

With the three-alert budget at $50 and 90% accuracy, proxy grid saved 1.095 units in replay (paired 95% CI 0.313 to 2.115) versus its own passive control and bought 1.90 alerts per day. HMM grid left its paid-alert budget unused. This run uses independent day-indexed noise streams, which differ from the post-milestone sweep's sequential stream.

In the fitted simulator, free perfect proxy alerts averaged 2.98 purchases per day. Free perfect latent alerts averaged 3.00. Both arrive after the same battery dispatch and concern the same hour. Switching the report from proxy to latent state changed cost by **−0.054** (paired 95% CI −0.175 to +0.061) with identical unserved energy. The observed incremental value was small with uncertainty in either direction. The oracle sees the current latent state before dispatch and averages 0.824 units below passive grid (0.409 to 1.308) on these 256 days. [Information ablation plot](information_ablation.png), [Paired differences](paired_differences.csv)

## POMCP and DESPOT

Both rebuild a four-hour search at each dispatch and use the same prior-only policy for the remaining forecast horizon. Both sample root states from the exact categorical filter over three regimes. They use state-conditional expected stage costs for planning and the original reward on realized replay and simulation paths. Action-independent holding costs are subtracted inside search to reduce sampling variance.

- **POMCP** runs partially observable UCT with 128 or 512 sampled trajectories per decision and an exploration coefficient of 3 in normalized cost units. The tree branches on action and observation history. Each newly reached history starts with the shared rollout policy. [Silver and Veness, 2010](https://proceedings.neurips.cc/paper_files/paper/2010/file/edfbe1afcf9246bb0d40eb4d8027d90f-Paper.pdf)
- **DESPOT** holds each sampled scenario's state and observation draws fixed across candidate actions. It searches the sparse scenario tree using the shared default policy as an upper cost bound and scenario-wise clairvoyant dispatch as a lower cost bound. It charges 0.005 normalized units per explicit policy node and uses 48 scenarios with up to 12 expansions or 96 scenarios with up to 32 expansions. Bounds refer to the sampled tree with its fixed continuation. [Somani et al., 2013](https://proceedings.neurips.cc/paper/2013/hash/c2aee86157b4a40b78132f1e71a9e6f1-Abstract.html)

| Held-out replay policy | Cost per day | Unserved per day | Alerts per day | Mean CPU ms per day |
| --- | ---: | ---: | ---: | ---: |
| Grid | 1356.90 | 0.051289 | 0.00 | 18.5 |
| PBVI | 1356.95 | 0.051289 | 0.00 | 682.4 |
| POMCP, 128 trajectories | 1358.03 | 0.052049 | 3.00 | 40.8 |
| POMCP, 512 trajectories | 1356.77 | 0.051019 | 3.00 | 114.9 |
| DESPOT, 48 scenarios | 1356.88 | 0.051019 | 2.97 | 32.9 |
| DESPOT, 96 scenarios | 1356.61 | 0.050750 | 2.99 | 55.3 |

The larger online search budgets reduced replay cost relative to the smaller budgets. The replay cost differences versus grid were −0.128 for POMCP 512 (paired 95% CI −0.748 to +0.363) and −0.290 for DESPOT 96 (−0.833 to +0.081). In fitted simulation, POMCP 512 was 0.840 cost units above grid (0.431 to 1.254) and DESPOT 96 was 0.114 above grid (−0.032 to +0.269).

With the larger online search budgets, enabling paid alerts changed replay cost by −0.030 for POMCP (−0.110 to +0.054) and −0.085 for DESPOT (−0.334 to +0.059), each relative to its own alerts-disabled variant. In fitted simulation the changes were +0.235 for POMCP (+0.030 to +0.482) and −0.005 for DESPOT (−0.037 to +0.026). Both planners spent nearly the full budget when alerts were available. The replay estimates leave the realized value of these purchases uncertain at these search settings.

This benchmark uses the existing six-level battery and three-state HMM. The reported times use process CPU time. Daily times include stage costs and scoring, while per-decision search times isolate the online planner. Repeated identical forecasts can reuse grid and PBVI suffixes within a worker. [Cost versus runtime](online_cost_runtime.png), [Summary by environment and policy](summary.csv)

## Reproduce

```sh
python -m pip install -r requirements-pomdp.txt matplotlib
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python model/final_experiments.py --workers 10
python scripts/plot_final_experiments.py results/final_experiments
python -m unittest discover -s model
```

[Manifest](manifest.json) · [Daily metrics and timing](daily.csv.gz) · [Summary](summary.csv) · [Paired intervals](paired_differences.csv)
