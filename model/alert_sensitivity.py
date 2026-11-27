"""Sweep alert cost and report correctness across baseline and POMDP policies."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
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


def replay(task):
    (model_name, method, horizon, cost, accuracy, seed, model, train, test,
     scale, alert_budget, destination) = task
    params = Params(k0=alert_budget, kappa=cost, eps=1 - accuracy)
    start = time.perf_counter()
    if model_name == "baseline" and method == "rule":
        policy = RuleBasedPolicy(use_alerts=True).fit(train)
        result = evaluate_rule(test, policy, params, scale, seed)
    elif model_name == "baseline" and method == "mpc":
        policy = MPCPolicy(horizon, True, params, scale)
        result = evaluate_mpc(test, train, policy, params, scale, seed)
    else:
        planner_class = BeliefPlanner if method == "grid" else PBVIPlanner
        planner = planner_class(model, params, scale, horizon, 16, True)
        result = evaluate_days(test, planner.run_day, params, scale, seed)
    result.to_csv(destination)
    return dict(
        regime_model=model_name, method=method, horizon=horizon,
        alert_cost=cost, alert_accuracy=accuracy, seed=seed,
        test_days=len(result),
        mean_cost=float(result.cost_per_avg_load_unit.mean()),
        mean_energy_cost=float(result.energy_cost_per_avg_load_unit.mean()),
        mean_unserved=float(result.unserved_per_avg_load_unit.mean()),
        mean_alerts=float(result.alerts.mean()),
        source=str(destination), replay_seconds=time.perf_counter() - start,
    )


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=root / "results/alert_sensitivity")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--restarts", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=150)
    parser.add_argument("--max-days", type=int)
    parser.add_argument("--alert-costs", nargs="+", type=float, default=[0, 50, 150])
    parser.add_argument("--accuracies", nargs="+", type=float, default=[0.8, 0.9, 1.0])
    parser.add_argument("--horizons", nargs="+", type=int, default=[6, 24])
    parser.add_argument(
        "--alert-budget", type=int, default=3,
        help="Maximum purchased alerts per 24-hour day (24 is effectively uncapped).",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not args.alert_costs or any(cost < 0 for cost in args.alert_costs):
        parser.error("--alert-costs must be nonempty and nonnegative")
    if not args.accuracies or any(not 0 <= value <= 1 for value in args.accuracies):
        parser.error("--accuracies must be nonempty values in [0, 1]")
    if not args.horizons or any(horizon < 1 for horizon in args.horizons):
        parser.error("--horizons must be nonempty positive integers")
    if not 0 <= args.alert_budget <= 24:
        parser.error("--alert-budget must be an integer between 0 and 24")
    if args.max_days is not None and args.max_days < 1:
        parser.error("--max-days must be positive")

    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    data = root / "data"
    inputs = [data / name for name in (
        "caiso_load_2025-11_to_2026-11.csv",
        "caiso_load_forecast_2025-11_to_2026-11_complete.csv",
        "caiso_lmp_rt_5min_2025-11_to_2026-11_complete.csv",
    )]
    frame = complete_days(build_hourly(*inputs))
    train, test = split_days(frame, 0.75)
    thresholds = fit_regime_thresholds(train)
    train = train.assign(z=label_regimes(train, thresholds))
    test = test.assign(z=label_regimes(test, thresholds))
    if args.max_days is not None:
        dates = sorted(set(test.index.date))[:args.max_days]
        test = test[np.isin(test.index.date, dates)]
    scale = float(train.load.mean())

    print("Fitting HMM and proxy models once for the full sweep ...", flush=True)
    hmm = RegimeModel.fit(train, restarts=args.restarts, max_iter=args.max_iter)
    proxy = RegimeModel.fit(train, "proxy")
    models = {"hmm": hmm, "proxy": proxy}

    tasks = []
    for cost in args.alert_costs:
        for accuracy in args.accuracies:
            setting = f"cost{cost:g}_accuracy{accuracy:g}".replace(".", "p")
            for name, method, horizon, model_name, model in (
                ("baseline", "rule", 0, "baseline", None),
                ("baseline", "mpc", 6, "baseline", None),
                *(
                    (model_name, method, horizon, model_name, model)
                    for model_name, model in models.items()
                    for method in ("grid", "pbvi")
                    for horizon in args.horizons
                ),
            ):
                destination = output / (
                    f"{name}_{method}_h{horizon}_{setting}_seed{args.seed}.csv"
                )
                tasks.append((
                    model_name, method, horizon, cost, accuracy, args.seed,
                    model, train, test, scale, args.alert_budget, destination,
                ))

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(replay, task): task for task in tasks}
        for future in as_completed(futures):
            row = future.result()
            results.append(row)
            print(f"{row['regime_model']}_{row['method']}_h{row['horizon']} "
                  f"cost={row['alert_cost']:g} accuracy={row['alert_accuracy']:.0%}: "
                  f"mean_cost={row['mean_cost']:.4f}, "
                  f"unserved={row['mean_unserved']:.6f}, "
                  f"alerts={row['mean_alerts']:.3f}", flush=True)

    summary = pd.DataFrame(results).sort_values(
        ["regime_model", "method", "horizon", "alert_cost", "alert_accuracy"]
    )
    summary.to_csv(output / "summary.csv", index=False)
    for metric in ("mean_cost", "mean_unserved", "mean_alerts"):
        grid = summary.pivot(
            index=["regime_model", "method", "horizon", "alert_cost"],
            columns="alert_accuracy",
            values=metric,
        )
        grid.columns = [f"accuracy_{value:g}" for value in grid.columns]
        grid.to_csv(output / f"{metric}_grid.csv")
    tracked = [root / "model/alert_sensitivity.py", root / "model/baseline1.py",
               root / "model/baseline2.py", root / "model/definitions.py",
               root / "model/pomdp.py", root / "model/pbvi.py",
               root / "model/regime_hmm.py"]
    metadata = dict(
        train_days=len(set(train.index.date)),
        test_days=len(set(test.index.date)),
        test_start=str(test.index.date.min()),
        test_end=str(test.index.date.max()),
        training_mean_load=scale,
        alert_costs=args.alert_costs,
        alert_accuracies=args.accuracies,
        alert_error="1 - alert_accuracy; wrong reports are uniform over the other two labels",
        horizons=args.horizons,
        alert_budget=args.alert_budget,
        seed=args.seed,
        grid_resolution=16,
        source_sha256={
            str(path.relative_to(root)): sha256(path) for path in inputs + tracked
        },
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved sensitivity grid to {output}", flush=True)


if __name__ == "__main__":
    main()
