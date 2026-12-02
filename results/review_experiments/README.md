# Watt Comes Next? Project results

The project studies 24-hour CAISO storage dispatch with hidden demand and price conditions. It separates the effects of passive belief tracking, paid reports, and access to the latent regime. All dollar-cost and unserved-energy results below are per day, normalized by the mean training-period load. Unserved energy is a modeled outcome under a proxy-dependent purchase cap. The caps are hypothetical and the high-demand labels come from load and forecast residuals.

The original split contains 271 training days and 91 replay days from August 2 through October 31, 2026. The follow-up froze that training split and the benchmark thresholds, then added 26 complete days from November 3–28. November contains **zero** high-demand proxy hours. It tests cost and false-positive behavior under calmer conditions. The original replay contains 32 high-demand hours across five days. The six whole-day training stress episodes are descriptive checks with known clustering. [Project cost contrasts](project_cost_contrasts.png), [Review benchmark manifest](manifest.json)

## Hedging and forecasting

| Comparison | Aug–Oct replay cost change [95% interval] | November cost change [95% interval] |
| --- | ---: | ---: |
| Original HMM grid vs. rule | −1.70 [−3.74, +0.51] | −3.56 [−5.09, −1.56] |
| Original HMM grid vs. 24-hour MPC | −5.00 [−6.52, −3.33] | −5.57 [−7.76, −3.33] |
| Original HMM grid vs. same-HMM prior-only controller | −2.42 [−9.03, +1.93] | +1.86 [+1.14, +2.74] |
| Forecast-aware grid vs. matched forecast-blind grid | −2.52 [−6.45, +0.41] | −1.23 [−1.83, −0.58] |

The original grid averaged 1356.90 versus 1358.60 for rule in Aug–Oct, with slightly more modeled unserved energy. The same-HMM prior-only controller is the tighter observation control because it shares the forecast and expected stage costs. Passive updates saved about 2.16 units against that control in the 256-day fitted simulation. The sign of their replay advantage changed in November. [Matched information study](../final_experiments/README.md), [Review paired differences](paired.csv)

The forecast-aware HMM computes whether an empirical residual crosses the high-demand threshold under the known day-ahead load forecast. This also changes the expected shortage costs in dispatch. On Aug–Oct, the predicted high-demand rate moved from **0.35% to 1.76%**, compared with **1.47%** observed. Brier score improved from 0.01452 to 0.01406 and log loss from 0.08086 to 0.06279. With the original battery accounting, forecast-aware grid cost 4.22 units less than rule and reduced normalized unserved energy by 0.00647. On November's all-negative sample it predicted 0.29% versus 0.40% for the original HMM. Log loss improved and Brier score worsened because a few hours received higher probabilities. [Calibration scores](calibration.csv), [Hourly predictions](hourly_prediction.csv.gz)

## Battery and stress sensitivity

- The original simulator's fitted HMM and latent-state oracle give a controlled comparison. On 1,000 matched fitted days, grid closed **88.7%** of the rule-to-oracle cost gap, leaving **0.64** normalized units per day. On the separate 256-day run the remaining gap was **0.824**. The oracle comparison is defined in simulation, where the current latent state is available before dispatch. [Fitted benchmark](../post_milestone/README.md), [Matched benchmark](../final_experiments/README.md)
- On August 23, original grid cost **41.21 more** than rule, with **0.100313** additional modeled unserved energy. Under a reoptimized native-load-first model and with the original label law, the difference was **−3.70** cost with identical unserved energy. The load-first grid treats a requested full charge as contingent on sufficient surplus. The battery level after dispatch supplies information about whether the charge succeeded. The six intact training stress days contain 20 high-demand hours and a six-hour longest run. These cases preserve the recorded load, price, and ramp timing. [Original hourly traces](../final_experiments/stress_day_hourly.csv), [Review per-day results](daily.csv.gz)
- Pricing the inventory deficit to the common starting level with a training-period midnight electricity price changes the Aug–Oct result. Under load-first operation with priced refill, forecast-aware grid averaged **0.20 more** than rule (interval −1.99 to +2.78), with slightly less modeled unserved energy. Physically carrying the battery across consecutive days instead gave **+1.49** (−0.51 to +3.83) with **0.00243 less** unserved energy. On November carryover the difference was **−1.87** (−3.81 to +0.20), with zero unserved energy for both. The original carryover window ended at battery level three for grid and one for rule. Both ended empty in November. [Carryover summaries](carryover_summary.csv), [Carryover paired differences](carryover_paired.csv)

## Probing and solver results

- In Aug–Oct, a $50, 90%-accurate report with a three-alert budget saved **1.10** units per day for proxy grid relative to its binned passive input. The free reconstructed proxy saved **another 2.83** (interval 0.06 to 7.11) relative to the paid variant. In November the free proxy saved **1.53** relative to paid. The controller reconstructs the label after dispatch from the forecast, raw residual, and two-hour raw load ramp. This supports preserving the information in the passive measurements. An independent paid signal remains unevaluated. The HMM grid and PBVI bought zero at the paid setting. [Review paired differences](paired.csv)
- In fitted simulation, switching from free perfect delayed proxy reports to free perfect delayed latent reports changed cost by **−0.054** with an interval spanning zero and identical unserved energy. Earlier K=24 sweeps show that free near-perfect signals can change proxy decisions under a generous budget. Those sweeps and the delayed experiment answer different information questions. [Alert sweep](../post_milestone/README.md), [Delayed latent experiment](../final_experiments/README.md)
- Grid and PBVI performed similarly at this scale. The archived SARSOP-style experiment evaluates the repository's finite-horizon adaptation. POMCP and DESPOT use four-hour trees with a prior-policy continuation and exact filtering over three latent states. Under a training-pilot latency match, the selected POMCP used 256 trajectories and DESPOT used 96 scenarios with up to 32 expansions. Their original-replay search time was about **1.92 and 1.84 CPU ms per decision**. The paired POMCP-minus-DESPOT cost interval crossed zero in Aug–Oct. PBVI used about **1.87 seconds CPU/day** for fresh forecasts and **20 ms/day** for identical repeated forecasts. [Timing breakdown](timing_summary.csv), [Archived SARSOP-style experiment](../sarsop_comparison_budget24/summary.csv)
- Both online planners now buy **zero** when reports are uniform and match their alerts-disabled paths in that control. At the usual 90% setting, an exact two-hour search with the same prior continuation found no positive-value query at any of **276** tested root states. The approximate two-hour POMCP and DESPOT chose queries at **141** and **32** of those states, respectively. This residual search error limits what the four-hour planners' paid purchases establish. The legacy alert-enabled MPC now uses one two-hour expiry rule in planning and replay. The corrected six-hour paid variant saved 0.63 cost units per day versus corrected passive MPC on the original replay. [Exact online check](exact_online_checks.csv), [Review benchmark](summary.csv)

## Reading the evidence

The original replay was already inspected before the follow-up. Its intervals describe paired variation across days under the tested settings. The November holdout provides fresh cost evidence, with zero high-demand proxy hours. The main improvements came from recovering free information and conditioning shortage forecasts on the day-ahead load forecast. The storage boundary and scarcity allocation assumptions materially change the estimated gains. A deployment evaluation would require observed shortages, independent alerts, and a physically specified storage system.

## Reproduce

```sh
python -m pip install -r requirements-pomdp.txt matplotlib
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python model/review_experiments.py --workers 10 --matched-trajectories 256
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python model/carryover_experiment.py
python scripts/plot_review_experiments.py results/review_experiments
python -m unittest discover -s model
```

The stored data use five-minute demand from California ISO Today’s Outlook, the system DAM forecast, and the same three OASIS RTM trading hubs as the original dataset. A separately fetched overlap on October 30 reproduced the bundled demand, forecast and prices exactly for all 22 comparable hours after ramp warm-up. The downloaded November 2 observations supply ramp history. The incomplete first day is dropped by the same preprocessing. The fetcher records prior-day 09:10 Pacific as forecast availability, following the GridStatus convention. [CAISO demand archive](https://www.caiso.com/todays-outlook) · [CAISO OASIS documentation](https://www.caiso.com/documents/oasis-frequently-asked-questions.pdf) · [GridStatus CAISO implementation](https://opensource.gridstatus.io/en/latest/_modules/gridstatus/caiso/caiso.html)

[Holdout fetcher](../../scripts/fetch_caiso_holdout.py) · [Review result files](summary.csv) · [Carryover manifest](carryover_manifest.json) · [Per-decision timings](decision_timing.csv.gz)
