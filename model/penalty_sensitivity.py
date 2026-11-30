"""Evaluate selected controllers over shortage penalties and alert budgets.

The experiment fixes alert economics and compares the best/near-best 24-hour
POMDP policies against the two existing baselines.  Each configuration replays
the same chronological held-out CAISO days.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from baseline1 import RuleBasedPolicy, evaluate as evaluate_rule
from baseline2 import MPCPolicy, complete_days, evaluate as evaluate_mpc, split_days
from definitions import Params, build_hourly, fit_regime_thresholds, label_regimes
from pbvi import PBVIPlanner
from pomdp import BeliefPlanner, RegimeModel, evaluate_days


# These are the methods selected from the completed alert sensitivity study.
POLICIES = (
    ("baseline", "rule", 0),
    ("baseline", "mpc", 6),
    ("proxy", "grid", 24),
    ("proxy", "pbvi", 24),
    ("hmm", "grid", 24),
)


def replay(task: tuple) -> dict[str, float | int | str]:
    (model_name, method, horizon, penalty, budget, alert_cost, accuracy,
     seed, model, train, test, scale, destination) = task
    params = Params(
        k0=budget, kappa=alert_cost, eps=1 - accuracy, lam=penalty,
    )
    start = time.perf_counter()
    if method == "rule":
        policy = RuleBasedPolicy(use_alerts=True).fit(train)
        result = evaluate_rule(test, policy, params, scale, seed)
    elif method == "mpc":
        policy = MPCPolicy(horizon, True, params, scale)
        result = evaluate_mpc(test, train, policy, params, scale, seed)
    else:
        planner_class = BeliefPlanner if method == "grid" else PBVIPlanner
        planner = planner_class(model, params, scale, horizon, 16, True)
        result = evaluate_days(test, planner.run_day, params, scale, seed)
    result.to_csv(destination)
    return {
        "regime_model": model_name,
        "method": method,
        "horizon": horizon,
        "unserved_penalty": penalty,
        "alert_budget": budget,
        "alert_cost": alert_cost,
        "alert_accuracy": accuracy,
        "seed": seed,
        "test_days": len(result),
        "mean_cost": float(result.cost_per_avg_load_unit.mean()),
        "mean_energy_cost": float(result.energy_cost_per_avg_load_unit.mean()),
        "mean_unserved": float(result.unserved_per_avg_load_unit.mean()),
        "mean_alerts": float(result.alerts.mean()),
        "source": str(destination),
        "replay_seconds": time.perf_counter() - start,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=root / "results/penalty_sensitivity",
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--restarts", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=150)
    parser.add_argument("--max-days", type=int)
    parser.add_argument(
        "--penalties", nargs="+", type=float,
        default=[250, 500, 1000, 2000],
        help="Unserved-energy penalty values (lambda).",
    )
    parser.add_argument(
        "--alert-budgets", nargs="+", type=int, default=[0, 3, 24],
        help="Maximum alerts/day; 0 disables alerts and 24 is effectively uncapped.",
    )
    parser.add_argument("--alert-cost", type=float, default=50)
    parser.add_argument("--alert-accuracy", type=float, default=0.9)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not args.penalties or any(value < 0 for value in args.penalties):
        parser.error("--penalties must be nonempty and nonnegative")
    if not args.alert_budgets or any(not 0 <= value <= 24 for value in args.alert_budgets):
        parser.error("--alert-budgets must contain integers from 0 through 24")
    if args.alert_cost < 0:
        parser.error("--alert-cost must be nonnegative")
    if not 0 <= args.alert_accuracy <= 1:
        parser.error("--alert-accuracy must be in [0, 1]")
    if args.max_days is not None and args.max_days < 1:
        parser.error("--max-days must be positive")

    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    data = root / "data"
    frame = complete_days(build_hourly(
        data / "caiso_load_2025-11_to_2026-11.csv",
        data / "caiso_load_forecast_2025-11_to_2026-11_complete.csv",
        data / "caiso_lmp_rt_5min_2025-11_to_2026-11_complete.csv",
    ))
    train, test = split_days(frame, 0.75)
    thresholds = fit_regime_thresholds(train)
    train = train.assign(z=label_regimes(train, thresholds))
    test = test.assign(z=label_regimes(test, thresholds))
    if args.max_days is not None:
        dates = sorted(set(test.index.date))[:args.max_days]
        test = test[np.isin(test.index.date, dates)]
    scale = float(train.load.mean())

    print("Fitting HMM and proxy models once ...", flush=True)
    models = {
        "hmm": RegimeModel.fit(train, restarts=args.restarts, max_iter=args.max_iter),
        "proxy": RegimeModel.fit(train, "proxy"),
        "baseline": None,
    }
    tasks = []
    for penalty in args.penalties:
        for budget in args.alert_budgets:
            for model_name, method, horizon in POLICIES:
                name = (
                    f"{model_name}_{method}_h{horizon}_lambda{penalty:g}_"
                    f"k{budget}_seed{args.seed}"
                )
                tasks.append((
                    model_name, method, horizon, penalty, budget,
                    args.alert_cost, args.alert_accuracy, args.seed,
                    models[model_name], train, test, scale,
                    output / f"{name}.csv",
                ))

    print(f"Running {len(tasks)} configurations with {args.workers} workers ...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(replay, task): task for task in tasks}
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(
                f"{row['regime_model']}_{row['method']}_h{row['horizon']} "
                f"lambda={row['unserved_penalty']:g} K={row['alert_budget']}: "
                f"cost={row['mean_cost']:.4f}, "
                f"unserved={row['mean_unserved']:.6f}, "
                f"alerts={row['mean_alerts']:.3f}",
                flush=True,
            )
    summary = pd.DataFrame(rows).sort_values(
        ["unserved_penalty", "alert_budget", "regime_model", "method", "horizon"],
    )
    summary.to_csv(output / "summary.csv", index=False)
    metadata = {
        "controllers": ["_".join(map(str, policy)) for policy in POLICIES],
        "unserved_penalties": args.penalties,
        "alert_budgets": args.alert_budgets,
        "alert_cost": args.alert_cost,
        "alert_accuracy": args.alert_accuracy,
        "seed": args.seed,
        "test_days": len(set(test.index.date)),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved results to {output}", flush=True)


if __name__ == "__main__":
    main()
