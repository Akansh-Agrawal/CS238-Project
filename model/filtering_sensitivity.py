"""Compare filtered and prior-only belief grids at several resolutions."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd

from baseline2 import complete_days, split_days
from compare_hmm import sha256
from definitions import Params, Regime, build_hourly, fit_regime_thresholds, label_regimes, time_bin
from fitted_simulator import simulate_days, simulation_model
from information_ablation import PriorPlanner
from pomdp import BeliefPlanner, RegimeModel, evaluate_days
from post_milestone import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, INPUTS, ROOT


RESOLUTIONS = (8, 16, 32)
SIMULATION_DAYS = 256
SIMULATION_SEED = 238
METRICS = {"cost": "cost_per_avg_load_unit", "unserved": "unserved_per_avg_load_unit"}


class PriorOnlyGrid(BeliefPlanner):
    """Use the same belief-grid solver with one uninformative observation."""

    def continuation_weights(self, beliefs, transition, query):
        likelihood = np.ones((len(Regime), 1))
        return self.likelihood_weights(beliefs, transition, likelihood)

    def update(self, belief, hour, obs):
        return belief @ self.model.transitions[time_bin(hour)]


def initialize(environments, scale):
    global worker_environments, worker_scale
    worker_environments, worker_scale = environments, scale


def replay(task):
    environment, policy, resolution = task
    frame, model = worker_environments[environment]
    cls = {"filter_grid": BeliefPlanner, "prior_grid": PriorOnlyGrid, "prior_exact": PriorPlanner}[policy]
    params = Params(k0=0)
    planner = cls(model, params, worker_scale, horizon=24, grid_resolution=max(1, resolution))
    result = evaluate_days(frame, planner.run_day, params, worker_scale)
    return result.reset_index().assign(environment=environment, policy=policy, resolution=resolution)


def paired_differences(daily):
    rows = []
    for environment, group in daily.groupby("environment", sort=False):
        exact = group.loc[group.policy.eq("prior_exact")].set_index("date").sort_index()
        n = len(exact)
        block_days = 1 if environment == "simulation" else 7
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        starts = rng.integers(n, size=(BOOTSTRAP_DRAWS, (n + block_days - 1) // block_days))
        days = ((starts[..., None] + np.arange(block_days)) % n).reshape(len(starts), -1)[:, :n]
        for resolution in RESOLUTIONS:
            subset = group.loc[group.resolution.eq(resolution)]
            filtered = subset.loc[subset.policy.eq("filter_grid")].set_index("date").sort_index()
            prior = subset.loc[subset.policy.eq("prior_grid")].set_index("date").sort_index()
            if not (filtered.index.equals(exact.index) and prior.index.equals(exact.index)):
                raise ValueError(f"Unmatched replay days in {environment} at resolution {resolution}")
            for comparison, a, b in (("filter_minus_prior_grid", filtered, prior),
                                     ("prior_grid_minus_exact", prior, exact)):
                for metric, column in METRICS.items():
                    difference = (a[column] - b[column]).to_numpy()
                    lower, upper = np.quantile(difference[days].mean(1), [.025, .975])
                    rows.append(dict(environment=environment, resolution=resolution, comparison=comparison,
                                     metric=metric, days=n, difference=difference.mean(),
                                     lower_95=lower, upper_95=upper))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/filtering_sensitivity")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    train, original = split_days(complete_days(build_hourly(*INPUTS)), .75)
    thresholds = fit_regime_thresholds(train)
    train = train.assign(z=label_regimes(train, thresholds))
    original = original.assign(z=label_regimes(original, thresholds))
    holdout = ROOT / "data/holdout_nov2026"
    holdout_inputs = tuple(holdout / name for name in ("load.csv", "forecast.csv", "lmp.csv"))
    november = complete_days(build_hourly(*holdout_inputs))
    if november.empty or november.index[0] <= original.index[-1]:
        raise ValueError("November holdout must have complete days after the original replay")
    november = november.assign(z=label_regimes(november, thresholds))
    model = RegimeModel.fit(train)
    simulator = simulation_model(model)
    simulation = simulate_days(simulator, train, SIMULATION_DAYS, SIMULATION_SEED)
    environments = {"original_replay": (original, model), "november_holdout": (november, model),
                    "simulation": (simulation, simulator)}
    scale = float(train.load.mean())
    planners = [("prior_exact", 0)]
    planners.extend((policy, r) for r in RESOLUTIONS for policy in ("filter_grid", "prior_grid"))
    tasks = [(environment, policy, resolution) for environment in environments for policy, resolution in planners]
    print(f"Running {len(tasks)} matched policy–cohort replays", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(environments, scale)) as pool:
        daily = pd.concat(pool.map(replay, tasks), ignore_index=True)

    args.out.mkdir(parents=True, exist_ok=True)
    daily.to_csv(args.out / "daily.csv.gz", index=False)
    paired_differences(daily).to_csv(args.out / "paired.csv", index=False)
    manifest = {
        "training_days": len(train) // 24,
        "training_mean_load": scale,
        "thresholds": asdict(thresholds),
        "cohorts": {key: {"days": len(frame) // 24,
                          "high_demand_hours": int(frame.z.eq(Regime.HIGH_DEMAND).sum())}
                    for key, (frame, _) in environments.items()},
        "resolutions": RESOLUTIONS,
        "horizon": 24,
        "params": asdict(Params(k0=0)),
        "simulation_seed": SIMULATION_SEED,
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "replay_block": 7, "simulation_block": 1},
        "runtime": {name: version(name) for name in ("numpy", "pandas", "scipy")},
        "inputs_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in (*INPUTS, *holdout_inputs)},
        "script_sha256": sha256(Path(__file__)),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {len(daily)} policy-day results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
