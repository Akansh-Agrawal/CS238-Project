"""Matched information, stress, and online planning experiments for CAISO storage."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
import json
from pathlib import Path
from time import process_time_ns

import numpy as np
import pandas as pd

import baseline1
import baseline2
from compare_hmm import sha256
from definitions import Params, Regime, build_hourly, fit_regime_thresholds, label_regimes
from fitted_simulator import LatentOracle, simulate_days, simulation_model
from information_ablation import DelayedLatentPlanner, PriorPlanner
from online_planning import DESPOTPlanner, POMCPPlanner
from pbvi import PBVIPlanner
from pomdp import BeliefPlanner, RegimeModel
from post_milestone import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, INPUTS, METRICS, ROOT


@dataclass(frozen=True)
class PolicySpec:
    method: str
    model: str = "hmm"
    fee: float = 50.
    accuracy: float = .9
    budget: int = 0
    options: tuple = ()

    @property
    def seeds(self):
        stochastic = self.method in ("pomcp", "despot") or (self.budget and self.accuracy < 1)
        return (0, 1, 2) if stochastic else (0,)


SPECS = {
    "rule": PolicySpec("rule"), "mpc24": PolicySpec("mpc"), "prior": PolicySpec("prior"),
    "grid_passive": PolicySpec("grid"), "grid_paid": PolicySpec("grid", budget=3),
    "proxy_passive": PolicySpec("grid", "proxy"), "proxy_paid": PolicySpec("grid", "proxy", budget=3),
    "pbvi_paid": PolicySpec("pbvi", budget=3), "oracle": PolicySpec("oracle"),
    "grid_perfect_proxy": PolicySpec("grid", fee=0., accuracy=1., budget=3),
    "grid_perfect_latent": PolicySpec("latent", fee=0., accuracy=1., budget=3),
    "pomcp_128": PolicySpec("pomcp", budget=3, options=(("trajectories", 128),)),
    "pomcp_512": PolicySpec("pomcp", budget=3, options=(("trajectories", 512),)),
    "pomcp_512_no_alerts": PolicySpec("pomcp", options=(("trajectories", 512),)),
    "despot_48": PolicySpec("despot", budget=3, options=(("scenarios", 48), ("expansions", 12))),
    "despot_96": PolicySpec("despot", budget=3, options=(("scenarios", 96), ("expansions", 32))),
    "despot_96_no_alerts": PolicySpec("despot", options=(("scenarios", 96), ("expansions", 32))),
}
ONLINE = ("pomcp_128", "pomcp_512", "despot_48", "despot_96", "pomcp_512_no_alerts", "despot_96_no_alerts")
COMMON = ("rule", "mpc24", "prior", "grid_passive", "grid_paid", "pbvi_paid", *ONLINE)
SUITES = {
    "replay": (*COMMON, "proxy_passive", "proxy_paid"),
    "simulation": (*COMMON, "grid_perfect_proxy", "grid_perfect_latent", "oracle"),
    "stress_simulation": ("rule", "prior", "grid_passive", "grid_paid"),
}
STRESS_ODDS = 4.
SEARCH_DEPTH = 4
EXPLORATION = 3.
REGULARIZATION = .005


def build_policy(key, environment, models, train, scale):
    spec = SPECS[key]
    params = Params(k0=spec.budget, kappa=spec.fee, eps=1 - spec.accuracy)
    if spec.method == "rule":
        return baseline1.RuleBasedPolicy(use_alerts=False).fit(train), params
    if spec.method == "mpc":
        return baseline2.MPCPolicy(24, False, params, scale), params
    # Stress replay tests robustness to a changed environment with the original
    # fitted simulation model available to each policy.
    model = models[spec.model if environment == "replay" else "simulation"]
    if spec.method == "oracle":
        return LatentOracle(model, params, scale, 24), params
    if spec.method == "latent":
        return DelayedLatentPlanner(model, params, scale), params
    if spec.method in ("pomcp", "despot"):
        cls = POMCPPlanner if spec.method == "pomcp" else DESPOTPlanner
        options = (dict(exploration=EXPLORATION) if spec.method == "pomcp"
                   else dict(regularization=REGULARIZATION))
        return cls(model, params, scale, depth=SEARCH_DEPTH, **options, **dict(spec.options)), params
    cls = {"prior": PriorPlanner, "grid": BeliefPlanner, "pbvi": PBVIPlanner}[spec.method]
    return cls(model, params, scale, 24, 16, bool(spec.budget)), params


def initialize(train, environments, models):
    global worker_train, worker_days, worker_models, worker_scale
    worker_train, worker_models, worker_scale = train, models, float(train.load.mean())
    worker_days = {}
    for environment, frame in environments.items():
        days = [(number, date, day) for number, (date, day) in enumerate(frame.groupby(frame.index.date))]
        if environment != "replay":
            days.sort(key=lambda item: item[2].forecast_date.iat[0])
        worker_days[environment] = days


def run_batch(task):
    environment, key, start, stop = task
    spec = SPECS[key]
    policy, params = build_policy(key, environment, worker_models, worker_train, worker_scale)
    records = []
    online = key in ONLINE
    for day_id, date, original in worker_days[environment][start:stop]:
        day = original
        if environment != "replay" and spec.method not in ("latent", "oracle"):
            day = original.drop(columns=["latent", "forecast_date"])
        high_hours = int((day.z == Regime.HIGH_DEMAND).sum())
        x = params.n_levels // 2
        for seed in spec.seeds:
            # Each day-hour gets identical potential reports across matched runs.
            rng = np.random.default_rng([seed, day_id, 410])
            if online:
                policy.rng = np.random.default_rng([seed, day_id, 517])
                policy.planning_ns = policy.planning_calls = policy.search_work = 0
            start_ns = process_time_ns()
            if spec.method == "rule":
                result = baseline1.run_day(day, policy, params, worker_scale, rng, x)
            elif spec.method == "mpc":
                result = baseline2.run_day(day, policy, worker_train, worker_scale, params, x, rng)
            else:
                result = policy.run_day(day, x, rng)
            cpu_ms = (process_time_ns() - start_ns) * 1e-6
            metrics = {name: value if name == "alerts" else value / worker_scale
                       for name, value in result.items()}
            records.append(dict(environment=environment, policy=key, day=str(date), seed=seed,
                                high_demand_hours=high_hours, cpu_ms=cpu_ms,
                                planner_ms=(policy.planning_ns * 1e-6 if online else np.nan),
                                decisions=(policy.planning_calls if online else len(day)),
                                search_work=(policy.search_work if online else 0), **metrics))
    return records


def summarize(daily):
    values = daily.groupby(["environment", "policy", "day"])[METRICS].mean()
    summary = values.groupby(level=["environment", "policy"]).agg(["mean", "size"])
    summary = summary.xs("mean", axis=1, level=1).join(
        summary[("cost", "size")].rename("days"))
    timing = daily.assign(ms_per_decision=daily.planner_ms / daily.decisions)
    cpu = timing.groupby(["environment", "policy"]).agg(
        mean_cpu_ms_per_day=("cpu_ms", "mean"), mean_search_ms_per_decision=("ms_per_decision", "mean"),
        mean_search_work_per_day=("search_work", "mean"), seeds=("seed", "nunique"))
    summary = summary.join(cpu).reset_index()
    paired = []
    for environment, frame in values.groupby(level="environment"):
        frame = frame.droplevel("environment")
        days = frame.loc["rule"].index
        n = len(days)
        block = 7 if environment == "replay" else 1
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        starts = rng.integers(n, size=(BOOTSTRAP_DRAWS, (n + block - 1) // block))
        draws = ((starts[:, :, None] + np.arange(block)) % n).reshape(BOOTSTRAP_DRAWS, -1)[:, :n]
        comparisons = [("grid_passive", "prior"), ("grid_paid", "grid_passive"),
                       ("grid_passive", "rule"), ("grid_paid", "rule")]
        if environment != "stress_simulation":
            comparisons.extend((key, "grid_paid") for key in ("mpc24", "pbvi_paid", *ONLINE))
            comparisons.extend([("pomcp_512", "pomcp_128"), ("despot_96", "despot_48"),
                                ("pomcp_512", "pomcp_512_no_alerts"), ("despot_96", "despot_96_no_alerts"),
                                ("grid_passive", "mpc24")])
        if environment == "replay":
            comparisons.append(("proxy_paid", "proxy_passive"))
        if environment == "simulation":
            comparisons.extend([("grid_perfect_proxy", "grid_passive"),
                                ("grid_perfect_latent", "grid_passive"),
                                ("grid_perfect_latent", "grid_perfect_proxy")])
            comparisons.extend((policy, "oracle") for policy in SUITES[environment] if policy != "oracle")
        for policy, reference in comparisons:
            target, baseline = frame.loc[policy], frame.loc[reference]
            if not target.index.equals(days) or not baseline.index.equals(days):
                raise ValueError(f"paired days differ for {environment}: {policy}, {reference}")
            for metric, delta in (target - baseline).items():
                ci = np.quantile(delta.to_numpy()[draws].mean(axis=1), [.025, .975])
                paired.append(dict(environment=environment, policy=policy, reference=reference, metric=metric,
                                   days=n, difference=delta.mean(), lower_95=ci[0], upper_95=ci[1]))
    return summary, pd.DataFrame(paired)


def write_stress_breakdown(out, daily, test, train, models):
    replay = daily.query("environment == 'replay'")
    by_day = replay.groupby(["day", "policy", "high_demand_hours"])[METRICS].mean().reset_index()
    by_day["stress_day"] = by_day.high_demand_hours > 0
    differences = []
    for target, reference in (("grid_passive", "rule"), ("grid_paid", "prior"), ("proxy_paid", "proxy_passive")):
        pair = by_day.query("policy == @target").set_index("day")
        other = by_day.query("policy == @reference").set_index("day")
        delta = (pair[METRICS] - other[METRICS]).assign(
            policy=target, reference=reference, stress_day=pair.stress_day, high_demand_hours=pair.high_demand_hours)
        differences.append(delta.reset_index())
    breakdown = pd.concat(differences)
    breakdown.to_csv(out / "replay_stress_differences.csv", index=False)

    counts = test.assign(high=test.z == Regime.HIGH_DEMAND).groupby(test.index.date).high.sum()
    peak_date = str(counts.idxmax())  # Chronological order selects the earliest tied day.
    stress = breakdown.query("policy == 'grid_passive' and stress_day").sort_values("day")
    gap_date = peak_date if stress.empty else stress.loc[stress.unserved.idxmax(), "day"]
    cases = {"most_high_demand_hours": peak_date, "largest_unserved_gap": gap_date}
    scale = float(train.load.mean())
    traces = []
    for case, date in cases.items():
        day = test.loc[date]
        day_number = counts.index.get_loc(day.index.date[0])
        case_traces = []
        for key in ("rule", "prior", "grid_passive", "grid_paid", "proxy_paid"):
            policy, params = build_policy(key, "replay", models, train, scale)
            x = params.n_levels // 2
            rng = np.random.default_rng([0, day_number, 410])
            trace = []
            if key == "rule":
                baseline1.run_day(day, policy, params, scale, rng, x, trace=trace)
            else:
                policy.run_day(day, x, rng, trace=trace)
                # Compute the pre-hour probability of the demand proxy label.
                label = (np.eye(3)[:, Regime.HIGH_DEMAND, None] if policy.model.proxy_given_bin is None
                         else policy.model.proxy_given_bin[:, :, Regime.HIGH_DEMAND])
                stress_prob = (policy.model.emissions * label).sum(axis=-1)
                for row in trace:
                    row["predicted_high_demand"] = row.pop("belief") @ stress_prob
            case_traces.extend(dict(policy=key, case=case, date=date, **row) for row in trace)
        realized = day[["hour", "load", "fcst", "price", "z"]].reset_index(drop=True)
        traces.append(pd.DataFrame(case_traces).merge(realized, on="hour", validate="many_to_one"))
    pd.concat(traces).to_csv(out / "stress_day_hourly.csv", index=False)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/final_experiments")
    parser.add_argument("--sim-days", type=int, default=256)
    parser.add_argument("--stress-days", type=int, default=1000)
    parser.add_argument("--replay-days", type=int, default=91)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if min(args.sim_days, args.stress_days, args.replay_days, args.workers) < 1:
        parser.error("day counts and workers must be positive")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    train, replay = baseline2.split_days(baseline2.complete_days(build_hourly(*INPUTS)), .75)
    thresholds = fit_regime_thresholds(train)
    train = train.assign(z=label_regimes(train, thresholds))
    replay = replay.iloc[:24 * args.replay_days].assign(z=label_regimes(replay, thresholds))
    hmm, proxy = RegimeModel.fit(train), RegimeModel.fit(train, "proxy")
    simulation = simulation_model(hmm)
    shifted = hmm.proxy_given_bin.copy()
    shifted[:, :, Regime.HIGH_DEMAND] *= STRESS_ODDS
    shifted /= shifted.sum(axis=-1, keepdims=True)
    stress = simulation_model(replace(hmm, proxy_given_bin=shifted))
    environments = dict(replay=replay, simulation=simulate_days(simulation, train, args.sim_days, 238),
                        stress_simulation=simulate_days(stress, train, args.stress_days, 239))
    models = {"hmm": hmm, "proxy": proxy, "simulation": simulation}
    tasks = []
    for environment, suite in SUITES.items():
        n_days = len(environments[environment]) // 24
        endpoints = np.linspace(0, n_days, min(args.workers, n_days) + 1, dtype=int)
        for key in suite:
            tasks.extend((environment, key, int(start), int(stop)) for start, stop in zip(endpoints, endpoints[1:]))
    tasks.sort(key=lambda task: task[1] != "pbvi_paid")
    args_for_worker = (train, environments, models)
    print(f"Running {len(tasks)} batches", flush=True)
    results = []
    if args.workers == 1:
        initialize(*args_for_worker)
        for task in tasks:
            results.extend(run_batch(task))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=args_for_worker) as pool:
            for i, future in enumerate(as_completed([pool.submit(run_batch, task) for task in tasks]), 1):
                results.extend(future.result())
                if i % 24 == 0 or i == len(tasks):
                    print(f"Collected {i}/{len(tasks)} batches", flush=True)
    daily = pd.DataFrame(results).sort_values(["environment", "policy", "day", "seed"])
    daily.to_csv(out / "daily.csv.gz", index=False)
    summary, differences = summarize(daily)
    summary.to_csv(out / "summary.csv", index=False)
    differences.to_csv(out / "paired_differences.csv", index=False)
    cases = write_stress_breakdown(out, daily, replay, train, models)
    sources = [file for file in (ROOT / "model").glob("*.py") if not file.name.startswith("test_")]
    manifest = dict(
        training=dict(days=len(train) // 24, start=str(train.index.date[0]), end=str(train.index.date[-1]),
                      mean_load=float(train.load.mean()), thresholds=asdict(thresholds)),
        environments={key: dict(days=len(frame) // 24, high_demand_hours=int((frame.z == Regime.HIGH_DEMAND).sum()))
                      for key, frame in environments.items()},
        replay_dates=[str(replay.index.date[0]), str(replay.index.date[-1])],
        simulation_seeds=dict(simulation=238, stress_simulation=239), stress_proxy_odds_multiplier=STRESS_ODDS,
        stress_cases=dict(dates=cases, tie_break="earliest date", gap_reference="grid passive minus rule"),
        policy_horizon=24, grid_resolution=16, params=asdict(Params()), suites=SUITES,
        policies={key: dict(**asdict(spec), seeds=spec.seeds) for key, spec in SPECS.items()},
        online=dict(depth=SEARCH_DEPTH, exploration=EXPLORATION, regularization=REGULARIZATION,
                    belief_update="exact categorical filter; root states sampled independently per decision",
                    timing="process CPU time; planner diagnostics exclude daily setup and replay overhead"),
        bootstrap=dict(seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS, replay_block=7, simulation_block=1),
        runtime={name: version(name) for name in ("numpy", "pandas", "scipy")},
        source_sha256={str(file.relative_to(ROOT)): sha256(file) for file in (*INPUTS, *sorted(sources))},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {len(daily)} policy-day-seed rows to {out}", flush=True)


if __name__ == "__main__":
    main()
