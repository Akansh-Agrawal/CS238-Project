# POMDP solvers

This branch starts at `origin/main` commit `d4d2af7`. It adds two solvers and
their shared model/replay code. The baseline implementations, environment
definitions, data, original README, and existing results are unchanged.

| Solver | Implementation | Approximation |
| --- | --- | --- |
| Grid POMDP | `model/pomdp.py`, `BeliefPlanner` | Finite-horizon dynamic programming with barycentric interpolation on a triangular belief grid |
| PBVI | `model/pbvi.py`, `PBVIPlanner` | Finite-horizon alpha-vector backups at a fixed set of belief points |

## Model and timing

The replay environment and controls retain the original `definitions.py`
objects: `(battery level, proxy regime, hour, alerts left)` and
`(battery action, query)`. Purchase caps, battery efficiency, reward, proxy
label thresholds, true alert error, and daily budget retain their original
meanings. The planners now track a belief over three **learned HMM states**.
These statistical states are calibrated to the existing proxy outcomes; a
learned state ID never directly selects a purchase cap.

Both the battery action and query decision are selected **before** the hour's
observations arrive. The residual, real-time price, and any purchased alert
describe the hour just acted on. The alert cannot change that hour's battery
action. The common filter first conditions the current belief, then predicts:

\[
b_{t+1} = \frac{b_t \odot L_q(o_t)}{\sum_z b_t(z)L_q(o_t\mid z)}T_{\mathrm{bin}(t)}.
\]

`RegimeModel.fit` defaults to a categorical HMM trained with Baum-Welch.
Residual/price quantiles define 16 passive observation bins. EM learns the
initial distribution, four time-of-day transition matrices, and emissions.
Each complete day is an independent sequence. Five initializations are fitted
on the first 216 training days and compared on the following 55 training days
by observation likelihood; the selected initialization is refitted on all 271
training days. No test observations or control costs select the model.

The previous threshold-trained model is available with `--regime-model proxy`.
It retains its original transition counts, histograms, costs, and alert model.

For the HMM, soft **training** responsibilities weight the original empirical
`(residual, price, proxy label)` reward samples. Stage costs average the original
reward, including each sample's proxy-dependent purchase cap. This prevents
an unsupervised state permutation from changing the physical task.

An alert still reports the original proxy regime with probability `1-eps`.
Training responsibilities estimate `P(proxy label | HMM state, passive bin)`;
combining this with the unchanged alert confusion matrix gives each queried
observation likelihood. Summing out reports recovers the passive likelihood.

Costs are normalized during planning; query cost is `kappa / training_mean_load`.
Replay uses the original dollar accounting in `reward`. Smoothing is confined
to training. During replay, actions use observations from completed hours
only. No future test loads, prices, or labels enter a planning call.

Both methods minimize expected total cost over
`min(horizon, hours remaining today)`. Continuation value after midnight is zero.
Each day resets the battery to `n_levels // 2`, the budget to `k0`, and the belief
to the fitted midnight prior, matching the original daily evaluation setup.
The planner replans hourly. Defaults use the original chronological 75%/25%
complete-day split: 271 training days and 91 held-out days on the bundled data.

The model remains an approximation: learned states describe statistical
observation patterns, the physical stress labels remain heuristic proxies,
and the hidden process is first-order Markov. The implementation does not introduce
the earlier active-sensing formulation, extra datasets, or hourly price model.

## Run

Use Python 3.10 or newer with NumPy, pandas, and SciPy:

```sh
python -m pip install -r requirements-pomdp.txt
python model/pomdp.py --solver grid --horizon 6 --allow-alerts --out results/grid_h6.csv
python model/pomdp.py --solver pbvi --horizon 24 --allow-alerts --hmm-model-out results/hmm_model.json --out results/pbvi_h24.csv
```

Use `--horizon 6` or `--horizon 24` with any solver. Omit `--allow-alerts` to
disable purchases. `--max-days 1` runs only the first held-out day without
changing the training split. `--grid-resolution 16` gives 153 grid/belief points
for grid and PBVI; PBVI also accepts custom points through its Python API.

Both planners expose `planner.plan(x, k, hour, belief, costs)`, returning an
action and normalized expected cost. `planner.act(...)` returns only the action.
All fitting, filtering, observation timing, costs, and replay are shared.

## Relationship to the proposal

The point-based solver uses cost alpha-vectors and observation-contingent
backups, as required for PBVI. The default is a fixed set of 153 uniformly
spaced beliefs; no adaptive belief expansion is performed. The proposal does
not specify a particular belief-point selection strategy.

The [post-milestone experiment](results/post_milestone/README.md) compares
policies on fitted-HMM simulations and held-out CAISO replay. The simulation
includes an oracle that observes the current latent state before acting.

## Reproducing the results

Both solvers were exercised on the first held-out CAISO day with 6-hour and
24-hour horizons and alerts enabled. Full 91-day HMM and proxy comparisons,
with alerts on and off, are in `results/hmm_comparison/`. The historical
proxy-model benchmark is retained in `results/pomdp_comparison/`. Both retain
the original environment, baseline policies, and datasets.

Each result table's `source` column points to its canonical per-day CSV,
relative to the project root. Baseline and proxy results are referenced in
place. Identical HMM outputs are shared across experiment rows, so the
separate alert-enabled/disabled settings remain recorded without duplicate
data files.

```sh
PYTHONDONTWRITEBYTECODE=1 python model/compare_hmm.py
PYTHONDONTWRITEBYTECODE=1 python results/hmm_comparison/summarize.py
```

## Matched information and online planning experiments

The [final experiments](results/final_experiments/README.md) add the prior-only
control, the delayed latent-alert ablation, and finite-depth POMCP and DESPOT.
The benchmark runs on held-out CAISO replay, fitted-HMM simulation, and a
stress-shifted simulator. The online planners also support standalone replay.

```sh
python model/pomdp.py --solver pomcp --horizon 24 --allow-alerts --max-days 1
python model/pomdp.py --solver despot --horizon 24 --allow-alerts --max-days 1
python model/pomdp.py --solver prior --horizon 24 --max-days 1
```
