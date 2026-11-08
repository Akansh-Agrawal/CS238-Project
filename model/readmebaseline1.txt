# Rule-Based Baseline 1a / 1b (`baseline1.py`) — Watt Comes Next?

A belief-free, rule-based controller for the storage-hedging POMDP. It is the
reference point that the belief-based planners (PBVI, SARSOP, POMCP, DESPOT) must beat.

## Folder layout

```
CS238-Project/
├── data/
│   ├── caiso_load_2025-11_to_2026-11.csv            # 5-min actual load
│   └── caiso_load_forecast_2025-11_to_2026-11.csv   # hourly day-ahead forecast
└── model/
    ├── definitions.py     # POMDP definitions, data -> residuals -> regimes
    └── baseline1_rule.py  # this baseline (variants 1a and 1b)
```

Run from the project root:

```
python model/baseline1_rule.py
python model/baseline1_rule.py --load data/a.csv --fcst data/b.csv --train-frac 0.75 --out model/baseline1_results.csv
```

Requires Python 3.10+, `numpy`, `pandas`, `scipy`.

## The problem in one paragraph

An aggregator holds a small battery and buys energy from the grid every hour for
24 hours a day. The grid has a hidden regime (NORMAL, RAMP, HIGH_DEMAND). In
HIGH_DEMAND the market caps how much you can buy, so shortfalls become unserved
energy, which is very expensive. The agent can pay for a noisy alert that
reveals the regime. The goal is to minimize expected cost.

## POMDP definition (`definitions.py`)

| Piece | Meaning |
|---|---|
| State `s=(x,z,tau,k)` | `x` battery level 0..5 (observed), `z` hidden regime, `tau` hour of day, `k` alerts left today |
| Action `a=(u,q)` | `u` in {charge, hold, discharge}; `q`=1 buys an alert (only if `k>0`) |
| Observation `o=(r,price,y)` | `r` = (load − day-ahead forecast) / forecast, `price` real-time price, `y` alert result (only if `q=1`) |
| Next state | `x` moves by the battery action; `tau`→`tau+1`; `k`→`k−q` (all deterministic). Only `z` is random, from a time-of-day Markov chain. Actions never change `z`. |
| Reward | `R = −(price·m + λ·U + κ·q)` |

Reward terms per hour: `need` = load + battery effect (charging adds load with
losses, discharging reduces it); `m = min(need, cap)` is energy purchased, where
`cap` is a regime-dependent fraction of load (0.9 in HIGH_DEMAND); `U = need − m`
is unserved energy, charged at `λ = 500`; each alert costs `κ = 50`.

Key parameters (`Params`): `n_levels=6`, `batt_step_mwh=0.08` (fraction of
average load per level), `eta=0.92`, `k0=3`, `kappa=50`, `lam=500`, `eps=0.1`.
All of these, including `cap_frac`, are placeholders to be justified or swept.

### Regimes are a modeling choice

The data contain load and forecast only; there is no ground-truth stress label.
Regimes come from heuristic quantile rules fit on the training split:
- HIGH_DEMAND: load above the train 90th percentile AND residual above the train 95th percentile
- RAMP: 2-hour ramp above the train 85th percentile OR residual above the train 75th percentile
- NORMAL: everything else

HIGH_DEMAND is a proxy for scarcity, not a proven shortage. Use these labels to
initialize or compare an HMM, not as truth.

## What `baseline1_rule.py` does

1. **Load and clean.** `build_hourly` averages 5-min load to hourly, joins the
   day-ahead forecast (only forecasts published before the delivery day), and
   computes the residual `r` and ramp. Incomplete days (not 24 hours) are dropped.
2. **Split chronologically.** First 75% of days are train (about 9 of 12 months), last 25% test.
3. **Fit the schedule on train only.** Peak hours = 5 highest mean-load hours;
   charge hours = 6 lowest; pre-charge = the 3 hours before the peak window;
   residual and price "stress" thresholds = train 90th percentiles.
4. **Replay each day.** 24 steps; battery starts at level 3; alert budget
   resets to `k0` each day. At hour t the policy acts on what it saw at t−1.

### The policy (checked in priority order each hour)

Stressed = a recent alert said HIGH_DEMAND (trusted 2 hours), OR last residual
above the stress threshold, OR last price above the price threshold.

Battery:
1. stressed and SoC > 0 → discharge
2. in peak window and SoC > reserve floor (1 level) → discharge
3. in charge or pre-charge window, not ramping, not full → charge
4. otherwise → hold

Alert (baseline1 only): buy one if budget remains, it is near the
peak window, the residual is elevated but not yet stressed, and no alert is still active.

### Simulated alerts

There is no real alert data. When `q=1`, the simulator returns the day's
heuristic regime with probability `1−eps` and a random other regime with
probability `eps`. Sweep `eps` to measure the value of information.

## Output

Printed for TRAIN and TEST: mean cost/day, mean energy cost, mean unserved
energy/day, mean alerts/day, and cost on days that contain HIGH_DEMAND hours.
Per-day test results are saved to `baseline1_results_a.csv` / `baseline1_results_b.csv`.

## Known limitations (read before comparing)

- **Price is synthetic** unless a real real-time price column is joined into `df["price"]`. Compare policies against each other, not in absolute dollars.
- **Regime labels are heuristic**, and the simulator treats them as truth.
- **Few or no HIGH_DEMAND hours** in a split means no unserved energy and no value for hedging or probing. Check regime counts first.
- **Seasonal shift.** A 9/3 chronological split puts different seasons in train and test, so regime frequencies differ.
- **Placeholder parameters** (`cap_frac`, battery size, `kappa`, `lam`) drive the results; run sensitivity sweeps.
- A single-number rule cannot hedge by degree or value an alert. That gap is what the POMDP solvers should exploit.

## Planned variants

- **baseline1a** (q=0): never buys alerts (battery rules only).
- **baseline1b** (q=1): the same rules plus the alert trigger above.
- Later baselines (MPC with point forecasts, etc.) should use the same split, replay, and metrics.

Both run from `baseline1_rule.py`: `--variant a`, `--variant b`, or `--variant both` (default).
Results go to `baseline1_results_a.csv` and `baseline1_results_b.csv`.