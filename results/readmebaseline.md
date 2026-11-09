# CAISO Real-Price Data and Baseline Results

This note records the data preparation, model assumptions, baseline runs, and
interpretation for the CAISO storage-hedging benchmark. The scripts use
historical CAISO data, but the storage and shortage environment is still a
stylized simulation—not a forecast of an actual aggregator's bill.

## 1. Dataset files

The scripts expect to be run from the project root and use these default inputs:

| File | Contents | Used by default? |
|---|---|---|
| `data/caiso_load_2025-11_to_2026-11.csv` | CAISO actual load at 5-minute resolution | Yes |
| `data/caiso_load_forecast_2025-11_to_2026-11_complete.csv` | Validated hourly day-ahead load forecasts | Yes |
| `data/caiso_lmp_rt_5min_2025-11_to_2026-11_complete.csv` | Validated 5-minute real-time LMPs for NP15, SP15, and ZP26 | Yes |
| `data/caiso_load_forecast_2025-11_to_2026-11.csv` | Original forecast download, found to have gaps | No |
| `data/caiso_lmp_rt_5min_2025-11_to_2026-11.csv` | Original price download, found to have gaps | No |
| `data/caiso_load_forecast_gap_2025-12-02_to_2026-03-05.csv`, `data/caiso_load_forecast_2025-12-01.csv` | Forecast recovery files used to build the complete forecast | No; recovery inputs |
| `data/caiso_lmp_rt_5min_gap_2025-12-01_to_2026-03-05.csv` | Price recovery file used to build complete prices | No; recovery input |

The notebook `dataset_tutorial.ipynb` documents the downloads, checks, and
merge/recovery steps. The complete files are the baseline inputs; do not
silently substitute the original partial downloads.

## 2. Data processing and validation

The processing was done in these steps:

1. Download actual CAISO load, the day-ahead load forecast, and real-time
   5-minute LMPs for `TH_NP15_GEN-APND`, `TH_SP15_GEN-APND`, and
   `TH_ZP26_GEN-APND`.
2. Check coverage in Pacific local time. The first price and forecast downloads
   had a long gap from early December through early March. Recover those dates
   in smaller requests, merge the recovery with the original download, and
   check for duplicate interval/location rows.
3. Validate the completed price file: 105,120 five-minute intervals for each
   hub over the year, with the expected 276- and 300-interval local days at
   spring and fall daylight-saving transitions.
4. Validate the completed day-ahead forecast: 8,760 hourly rows for the year.
   Local days correctly contain 23, 24, or 25 hours at daylight-saving
   transitions. The missing Dec 1 forecast day was recovered separately.
5. In `definitions.py`, convert timestamps to `America/Los_Angeles`, average
   actual 5-minute load to hourly, and keep only forecasts published by local
   midnight before their delivery day. Duplicate forecast timestamps keep the
   latest eligible publication.
6. Join the hourly forecast and price to the hourly load. Compute the forecast
   residual `(load - forecast) / forecast` and the two-hour ramp
   `(load[t] - load[t-2]) / forecast[t]`. Price hours must contain all twelve
   five-minute intervals. Missing required data or duplicate prices raise an
   error rather than being filled with synthetic values.

For the default `average` price selection, the three hub LMPs are averaged
equally at each five-minute timestamp, then averaged across the hour. The hubs
are reference trading locations, not regional load segments; the CAISO-wide
load file provides no regional weights. Thus this equal-weight price is a
transparent proxy, not an official load-weighted CAISO price. Use
`--price-location` to run a hub-specific sensitivity.

## 3. Evaluation split and normalization

The scripts drop dates that do not have exactly 24 usable hourly records. For
these data, the first incomplete day (the two-hour ramp needs preceding
history) and both daylight-saving transition days are excluded. The resulting
evaluation has **362 days**: 271 chronological training days (75%) and 91
later test days (25%). Thresholds and learned hourly/regime price statistics
are computed on training data only.

Let `L` be the mean hourly actual load in the training split
(approximately **23,319.78 MW** for these files). The simulation uses
`load / L` so typical load is near one. Physical energy in the cost accounting
is converted back by multiplying by `L`. Each result CSV retains the
CAISO-load-scaled modeled totals and adds:

| CSV field | Meaning |
|---|---|
| `cost_per_avg_load_unit` | Daily modeled cost divided by `L` ($ per MW of training mean load per day) |
| `energy_cost_per_avg_load_unit` | Daily energy cost divided by `L` ($ per MW of training mean load per day) |
| `unserved_per_avg_load_unit` | Daily unserved energy divided by `L` (MWh per MW of training mean load per day) |

These are normalized benchmark metrics, not local-customer prices or bills.
The divisor is the same training mean load for all policies and price-location
comparisons, making the reported quantities comparable without presenting
system-scale modeled costs as a local business's costs.

## 4. Model and baseline definitions

The modeled state is `(x, z, hour, alerts_left)`: battery level `x` is observed;
regime `z` is treated as hidden by a policy; hour and remaining daily alert
budget are known. An action chooses charge, hold, or discharge, and may buy an
alert. The reward is the negative of

`price * purchased_MWh + $500/MWh * unserved_MWh + $50 * alerts`.

The baseline environment uses six battery levels, starts each day at level 3,
has three alerts available per day, and sets one battery step to 0.08 of mean
hourly load with 0.92 one-way efficiency. The regime-dependent purchase caps
are 1.5, 1.2, and 0.9 times load for NORMAL, RAMP, and HIGH_DEMAND respectively.
In particular, the HIGH_DEMAND cap can create unserved energy. Battery size,
caps, shortage penalty, and alert cost are modeling assumptions, not parameters
estimated from CAISO market rules or a physical battery installation.

### Regime labels

There are no ground-truth scarcity labels in these load and forecast files.
The regimes are heuristic proxies, with thresholds fit on training data:

* **HIGH_DEMAND:** load exceeds its training 90th percentile and residual
  exceeds its training 95th percentile.
* **RAMP:** two-hour ramp exceeds its training 85th percentile, or residual
  exceeds its training 75th percentile.
* **NORMAL:** otherwise.

These labels are not evidence of an actual supply shortage or market emergency.
The simulation uses the resulting label to select the modeled purchase cap.

### Baseline 1: rule controller

`baseline1.py` fits the five highest-mean-load hours as a discharge/peak
window, the six lowest-mean-load hours as a charge window, and the three hours
before the peak window as pre-charge hours. Its stress thresholds are fit on
training data. The controller acts using the previous hour's residual, price,
and any still-active alert; it does not use the current hour's realized
observation to choose the action.

* **Baseline 1a (`--variant a`, q=0):** battery rules only; never buys alerts.
* **Baseline 1b (`--variant b`, q=1):** same battery rules, plus an alert when
  near the peak window with an elevated but not-yet-stressed residual, budget
  remaining, and no active alert. Alerts are simulated: they identify the
  heuristic regime with probability 0.9; otherwise they return one of the
  other regimes at random.

### Baseline 2: six-hour model-predictive controller

`baseline2.py` plans battery actions over a six-hour rolling horizon using
day-ahead point load forecasts. It estimates hourly regime probabilities and
regime-specific mean prices from training data, applies the first planned
action, then replans at the next hour. It does not use realized future test
load or price in its plan. Alerts are **off by default**; `--allow-alerts`
enables the separate alert-planning option. Both no-alert and alert-enabled
MPC test runs are reported below.

## 5. Runs and test results checked

Run the average-price comparisons from the project root:

```bash
./.venv/bin/python model/baseline1.py --variant a --out results/baseline1_normalized_results.csv
./.venv/bin/python model/baseline1.py --variant b --out results/baseline1_alert_results.csv
./.venv/bin/python model/baseline2.py --out results/baseline2_normalized_results.csv
./.venv/bin/python model/baseline2.py --allow-alerts --out results/baseline2_alert_results.csv
```

Baseline 1 appends `_a` or `_b` to the supplied output stem. For example, the
first command writes `results/baseline1_normalized_results_a.csv`. By default,
both scripts now write their output files to the project `results/` folder.

The following are means over the **same 91 test days**. Cost and energy cost
use $ per MW of training mean load per day; unserved energy uses MWh per MW of
training mean load per day. Baseline 1b's normalized per-day output is saved
in `results/baseline1_alert_results_b.csv`.
The MPC alert-enabled result is saved in `results/baseline2_alert_results.csv`.

### Combined price-location and alert sensitivity

All four price choices were tested with all four policies: Baseline 1a (rule,
alerts off), Baseline 1b (rule, alert trigger enabled), MPC (alerts off), and
MPC (alerts enabled). Rows are means over the same 91 test days. Cost and
energy cost are $ per MW of training mean load per day; unserved energy is
MWh per MW of training mean load per day.

| Price input | Policy | Mean cost | Mean energy cost | Mean unserved | Alerts/day |
|---|---|---:|---:|---:|---:|
| Equal 3-hub average | Baseline 1a | 1,358.60 | 1,333.51 | 0.050187 | 0.00 |
| Equal 3-hub average | Baseline 1b | 1,358.61 | 1,333.52 | 0.050187 | 0.25 |
| Equal 3-hub average | MPC, alerts off | 1,362.58 | 1,336.28 | 0.052613 | 0.00 |
| Equal 3-hub average | MPC, alerts on | 1,362.37 | 1,336.05 | 0.052613 | 3.00 |
| NP15 | Baseline 1a | 1,401.54 | 1,377.25 | 0.048569 | 0.00 |
| NP15 | Baseline 1b | 1,401.57 | 1,377.28 | 0.048569 | 0.24 |
| NP15 | MPC, alerts off | 1,405.71 | 1,379.40 | 0.052613 | 0.00 |
| NP15 | MPC, alerts on | 1,405.53 | 1,379.21 | 0.052613 | 3.00 |
| SP15 | Baseline 1a | 1,420.03 | 1,394.53 | 0.050995 | 0.00 |
| SP15 | Baseline 1b | 1,420.04 | 1,394.55 | 0.050995 | 0.25 |
| SP15 | MPC, alerts off | 1,424.38 | 1,398.07 | 0.052613 | 0.00 |
| SP15 | MPC, alerts on | 1,423.73 | 1,397.42 | 0.052613 | 3.00 |
| ZP26 | Baseline 1a | 1,252.82 | 1,228.13 | 0.049378 | 0.00 |
| ZP26 | Baseline 1b | 1,252.86 | 1,228.17 | 0.049378 | 0.26 |
| ZP26 | MPC, alerts off | 1,258.07 | 1,231.76 | 0.052613 | 0.00 |
| ZP26 | MPC, alerts on | 1,257.84 | 1,231.53 | 0.052613 | 3.00 |

For each price input, Baseline 1b used about 0.24-0.26 alerts/day and did not
change modeled unserved energy relative to Baseline 1a; its mean costs were
slightly higher. Alert-enabled MPC bought all three available alerts each day.
It had slightly lower mean cost than no-alert MPC at each price input, but
unserved energy was unchanged. These modest differences are specific to the
assumed alert price and simulated alert accuracy.

The alert price is a modeling parameter (`kappa = $50/alert`), not a measured
CAISO fee. A price sensitivity such as $0, $50, and $150 per alert is a useful
next experiment. It has **not** been run or included in the table; the current
scripts do not expose `kappa` as a command-line option, so this sweep requires
adding a parameter option or otherwise changing the model configuration.

The source result CSVs (daily test records) are stored under `results/`:
`baseline1_*sensitivity*`, `baseline1b_*sensitivity*`,
`baseline2_*sensitivity*`, and `baseline2b_*sensitivity*`. The older
`baseline1_realprice_*` and `baseline2_realprice_*` files are retained there
as well. The combined 16-row policy/location summary is
`results/baseline_sensitivity_summary.csv`.

## 6. What can and cannot be inferred

* In this particular split and with these assumptions, the simple rule
  controller without alerts has the lowest mean modeled cost across the four
  price inputs. Alert-enabled MPC is slightly cheaper than no-alert MPC, but
  still costs more on average than either rule policy in these runs. This is a
  result about these implementations and this simulated objective, not proof
  that rules are generally better than MPC.
* The within-test-day wins go both ways on cost, while MPC does not improve
  mean unserved energy when alerts are enabled; it buys all three alerts/day
  under the current assumed alert price. A single average should therefore not
  be presented as a universal policy ranking.
* The hub sensitivity changes the price-driven cost level but preserves the
  ordering in these runs. This supports reporting the result as fairly stable
  to these three price inputs, while still acknowledging that their equal
  average is not load-weighted.
* Do not interpret HIGH_DEMAND hours as verified scarcity, the caps as actual
  CAISO curtailment rules, unserved MWh as observed outages, or raw costs as a
  real aggregator bill. Physical battery capacity, market caps, the penalty,
  and alerts need calibration and sensitivity analysis before making
  real-world claims.
* The test period is a single later 91-day season window. It does not establish
  performance across multiple years or weather/market conditions.

## 7. Other price-location runs

Use these commands for all four policies at one hub (example: NP15):

```bash
./.venv/bin/python model/baseline1.py --price-location TH_NP15_GEN-APND --variant a --out results/baseline1_np15_sensitivity.csv
./.venv/bin/python model/baseline1.py --price-location TH_NP15_GEN-APND --variant b --out results/baseline1b_np15_sensitivity.csv
./.venv/bin/python model/baseline2.py --price-location TH_NP15_GEN-APND --out results/baseline2_np15_sensitivity.csv
./.venv/bin/python model/baseline2.py --price-location TH_NP15_GEN-APND --allow-alerts --out results/baseline2b_np15_sensitivity.csv
```

Replace `TH_NP15_GEN-APND` with `TH_SP15_GEN-APND` or
`TH_ZP26_GEN-APND` to repeat, and update the output filenames accordingly.
The default `--price-location average` runs the equal three-hub proxy.
