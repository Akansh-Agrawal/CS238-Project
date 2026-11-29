"""Run the information, battery, and forecast checks from the project review."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import pandas as pd

import baseline1
import baseline2
from compare_hmm import sha256
from definitions import Obs, Params, Regime, build_hourly, fit_regime_thresholds, label_regimes, time_bin
from final_experiments import SPECS as ORIGINAL_SPECS, build_policy as original_policy
from forecast_storage import ForecastGridPlanner, ForecastOutcomes, refill_cost
from information_ablation import ReconstructedProxyPlanner, prior_policy
from online_planning import DESPOTPlanner, POMCPPlanner
from pomdp import BATTERY_ACTIONS, BeliefPlanner, RegimeModel
from post_milestone import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, INPUTS, METRICS, ROOT


@dataclass(frozen=True)
class Case:
    method: str
    load_first: bool = False
    refill: bool = False
    forecast_aware: bool = False


CASES = {
    "rule": Case("rule"), "rule_load_first": Case("rule", load_first=True),
    "rule_refill": Case("rule", refill=True), "rule_both": Case("rule", load_first=True, refill=True),
    "coherent_grid": Case("forecast_grid"),
    "forecast_grid": Case("forecast_grid", forecast_aware=True),
    "coherent_load_first": Case("forecast_grid", load_first=True),
    "forecast_load_first": Case("forecast_grid", load_first=True, forecast_aware=True),
    "forecast_refill": Case("forecast_grid", refill=True, forecast_aware=True),
    "forecast_both": Case("forecast_grid", load_first=True, refill=True, forecast_aware=True),
    "proxy_free": Case("decode"), "hmm_free": Case("decode"),
    "mpc6_passive": Case("mpc6"), "mpc6_paid": Case("mpc6"),
    "pomcp_matched": Case("online"), "pomcp_null": Case("online"), "despot_null": Case("online"),
}
BATTERY_CASES = ("rule", "rule_load_first", "rule_refill", "rule_both", "coherent_grid", "forecast_grid",
                 "coherent_load_first", "forecast_load_first", "forecast_refill", "forecast_both")
REPLAY_CASES = (*BATTERY_CASES, "mpc24", "prior", "grid_passive", "grid_paid", "proxy_passive", "proxy_paid",
                "proxy_free", "hmm_free", "pbvi_paid", "mpc6_passive", "mpc6_paid", "pomcp_matched",
                "pomcp_512", "pomcp_512_no_alerts", "despot_96", "despot_96_no_alerts", "pomcp_null", "despot_null")
PAIRS = (
    ("grid_passive", "rule"), ("grid_passive", "prior"), ("grid_passive", "mpc24"),
    ("grid_paid", "grid_passive"), ("coherent_grid", "grid_passive"), ("forecast_grid", "coherent_grid"),
    ("coherent_load_first", "rule_load_first"), ("forecast_load_first", "rule_load_first"),
    ("forecast_load_first", "coherent_load_first"), ("forecast_refill", "rule_refill"),
    ("forecast_both", "rule_both"), ("forecast_grid", "rule"),
    ("proxy_paid", "proxy_passive"), ("proxy_free", "proxy_paid"), ("proxy_free", "proxy_passive"),
    ("hmm_free", "grid_passive"), ("mpc6_paid", "mpc6_passive"),
    ("pbvi_paid", "grid_paid"), ("pomcp_matched", "despot_96"),
    ("pomcp_512", "grid_paid"), ("despot_96", "grid_paid"),
    ("pomcp_512", "pomcp_512_no_alerts"), ("despot_96", "despot_96_no_alerts"),
)


def make_policy(name, bundle, trajectories):
    train, thresholds, models, outcomes, scale, refill_price = bundle
    if name not in CASES:
        return original_policy(name, "replay", models, train, scale)
    case = CASES[name]
    params = Params(k0=0, load_first=case.load_first)
    if case.method == "rule":
        return baseline1.RuleBasedPolicy(use_alerts=False).fit(train), params
    if case.method == "forecast_grid":
        return ForecastGridPlanner(models["hmm"], params, scale, outcomes, forecast_aware=case.forecast_aware,
                                   refill_price=refill_price if case.refill else 0.), params
    if case.method == "decode":
        model = models["proxy" if name == "proxy_free" else "hmm"]
        return ReconstructedProxyPlanner(model, params, scale, thresholds), params
    if case.method == "mpc6":
        params = Params() if name == "mpc6_paid" else params
        return baseline2.MPCPolicy(6, bool(params.k0), params, scale), params
    null = name.endswith("_null")
    params = Params(eps=2 / 3 if null else .1)
    if name.startswith("despot"):
        return DESPOTPlanner(models["hmm"], params, scale, scenarios=96, expansions=32), params
    return POMCPPlanner(models["hmm"], params, scale, trajectories=512 if null else trajectories), params


def seeds(name):
    if name not in CASES:
        return ORIGINAL_SPECS[name].seeds
    return (0, 1, 2) if name == "mpc6_paid" or CASES[name].method == "online" else (0,)


def evaluate_day(policy, params, name, day, day_id, seed, bundle):
    train, _, _, _, scale, refill_price = bundle
    rng = np.random.default_rng([seed, day_id, 410])
    online = isinstance(policy, (POMCPPlanner, DESPOTPlanner))
    if online:
        policy.rng = np.random.default_rng([seed, day_id, 517])
        policy.planning_ns = policy.planning_calls = policy.search_work = 0
    x = params.n_levels // 2
    trace, latency = [], []
    act = policy.act

    def time_action(*args, **kwargs):
        start = perf_counter_ns()
        action = act(*args, **kwargs)
        latency.append((perf_counter_ns() - start) * 1e-6)
        return action

    policy.act = time_action
    start = process_time_ns()
    try:
        if isinstance(policy, baseline1.RuleBasedPolicy):
            values = baseline1.run_day(day, policy, params, scale, rng, x, trace=trace)
        elif isinstance(policy, baseline2.MPCPolicy):
            values = baseline2.run_day(day, policy, train, scale, params, x, rng)
        else:
            values = policy.run_day(day, x, rng, trace=trace)
    finally:
        policy.act = act
    result = {metric: value if metric == "alerts" else value / scale for metric, value in values.items()}
    result["cpu_ms"] = (process_time_ns() - start) * 1e-6
    result["online_search_cpu_ms"] = policy.planning_ns * 1e-6 if online else None
    result["terminal_level"] = trace[-1]["next_level"] if trace else None
    result["refill"] = (refill_cost(params, refill_price, result["terminal_level"], x)
                        if name in CASES and CASES[name].refill else 0.)
    result["cost"] += result["refill"]
    result["out_of_support"] = getattr(policy, "out_of_support", 0)
    result["curtailed_charges"] = sum(row["action"] == "CHARGE" and row["level"] < params.n_levels - 1
                                     and row["next_level"] == row["level"] for row in trace)
    return result, latency


def pick_search_budget(bundle):
    """Pick the POMCP sample count nearest the DESPOT CPU time on training days."""
    days = list(bundle[0].groupby(bundle[0].index.date))
    picks = np.linspace(0, len(days) - 1, min(12, len(days)), dtype=int)
    timings = []
    groups = [("despot_96", 96), *(("pomcp_matched", n) for n in (128, 160, 192, 224, 256))]
    for name, trials in groups:
        policy, params = make_policy(name, bundle, trials)
        time_ms = []
        for idx in picks:
            hour_rows = days[idx][1]
            result, _ = evaluate_day(policy, params, name, hour_rows, int(idx), 0, bundle)
            time_ms.append(result["online_search_cpu_ms"] / 24)
        timings.append(dict(policy=name, samples=trials, median_cpu_ms_per_decision=float(np.median(time_ms))))
    target = timings[0]["median_cpu_ms_per_decision"]
    chosen = min(timings[1:], key=lambda row: abs(row["median_cpu_ms_per_decision"] - target))
    return chosen["samples"], timings, [str(days[idx][0]) for idx in picks]


def initialize(bundle, frames, trajectories):
    global worker_bundle, worker_days, worker_trajectories
    worker_bundle, worker_trajectories = bundle, trajectories
    worker_days = {scope: list(frame.groupby(frame.index.date)) for scope, frame in frames.items()}


def run_batch(task):
    scope, name, start, stop = task
    policy, params = make_policy(name, worker_bundle, worker_trajectories)
    result_rows, time_rows = [], []
    for day_id in range(start, stop):
        date, day = worker_days[scope][day_id]
        stress_hours = int((day.z == Regime.HIGH_DEMAND).sum())
        for seed in seeds(name):
            metrics, latency = evaluate_day(policy, params, name, day, day_id, seed, worker_bundle)
            key = dict(environment=scope, policy=name, date=str(date), seed=seed)
            result_rows.append(dict(**key, high_demand_hours=stress_hours, **metrics))
            time_rows.extend(dict(**key, hour=hour, decision_wall_ms=ms) for hour, ms in enumerate(latency))
    return result_rows, time_rows


def paired_results(daily):
    metrics = [*METRICS, "refill"]
    values = daily.groupby(["environment", "policy", "date"])[metrics].mean()
    rows = []
    for env, group in values.groupby(level="environment"):
        frame = group.droplevel("environment")
        dates = frame.loc["rule"].index
        n = len(dates)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        block = min(7, n)
        starts = rng.integers(n, size=(BOOTSTRAP_DRAWS, (n + block - 1) // block))
        draws = ((starts[:, :, None] + np.arange(block)) % n).reshape(BOOTSTRAP_DRAWS, -1)[:, :n]
        keys = frame.index.get_level_values("policy")
        for target, reference in PAIRS:
            if target not in keys or reference not in keys:
                continue
            for metric, delta in (frame.loc[target] - frame.loc[reference]).items():
                ci = (np.quantile(delta.to_numpy()[draws].mean(axis=1), [.025, .975])
                      if env != "training_stress" else (None, None))
                rows.append(dict(environment=env, policy=target, reference=reference, metric=metric, days=n,
                                 difference=delta.mean(), lower_95=ci[0], upper_95=ci[1]))
    return pd.DataFrame(rows)


def forecast_scores(bundle, frames):
    _, _, models, outcomes, _, _ = bundle
    model = models["hmm"]
    old_risk = (model.emissions * model.proxy_given_bin[:, :, Regime.HIGH_DEMAND]).sum(-1)
    rows = []
    for scope, frame in frames.items():
        for date, day in frame.groupby(frame.index.date):
            belief = model.initial_belief
            forecast_risk = outcomes.forecast_risk(day.fcst.to_numpy())
            for row in day.itertuples():
                rows.append(dict(environment=scope, date=str(date), hour=row.hour,
                                 high=int(row.z == Regime.HIGH_DEMAND), original=belief @ old_risk,
                                 forecast_aware=belief @ forecast_risk[row.hour]))
                plan_obs = Obs(row.resid, row.price, None)
                likelihood = model.emissions[:, model.observation_index(plan_obs)]
                posterior = belief * likelihood
                belief = (posterior / posterior.sum()) @ model.transitions[time_bin(row.hour)]
    scores = pd.DataFrame(rows)
    summary = []
    for scope, group in scores.groupby("environment"):
        for model_name in ("original", "forecast_aware"):
            probability = group[model_name]
            brier = np.square(probability - group.high).mean()
            likelihood = np.where(group.high, probability, 1 - probability)
            summary.append(dict(environment=scope, model=model_name, hours=len(group), high_hours=group.high.sum(),
                                actual=group.high.mean(), predicted=probability.mean(), brier=brier,
                                log_loss=-np.log(np.clip(likelihood, 1e-12, 1.)).mean()))
    return scores, pd.DataFrame(summary)


def exact_two_hour_values(policy, x, k, hour, belief, costs):
    """Exact root action costs for the online planners' two-hour search and prior tail."""
    costs = costs - costs[:, :1, :1, :]
    transitions = [policy.model.transitions[time_bin(hour + t)] for t in range(len(costs))]
    _, tail = prior_policy(costs, belief, transitions, policy.next_levels)
    future = costs[1] + tail[2, policy.next_levels] @ transitions[1].T
    actions = policy._actions(x, k, 0, 2)
    result = {}
    for action in actions:
        query, ui = divmod(action, len(BATTERY_ACTIONS))
        next_level = policy.next_levels[x, ui]
        joint_predictive = (belief * policy.likelihoods[query].T) @ transitions[0]
        value = (future[next_level] @ joint_predictive.T).min(axis=0).sum()
        result[(BATTERY_ACTIONS[ui], query)] = costs[0, x, ui] @ belief + query * policy.alert_fee + value
    return result


def validate_online_roots(bundle, replay, trials):
    _, _, models, _, scale, _ = bundle
    params = Params()
    base = BeliefPlanner(models["hmm"], params, scale, 24, allow_alerts=False)
    policies = [POMCPPlanner(models["hmm"], params, scale, depth=2, trajectories=trials),
                DESPOTPlanner(models["hmm"], params, scale, depth=2, scenarios=96, expansions=32)]
    output = []
    for number, (date, day) in enumerate(replay.groupby(replay.index.date)):
        if number % 8:
            continue
        trace = []
        base.run_day(day, params.n_levels // 2, np.random.default_rng(0), trace=trace)
        costs = base.stage_costs(day.fcst.to_numpy() / scale)
        for row in trace[:-1]:
            hour, x, b = row["hour"], row["level"], row["belief"]
            for policy in policies:
                policy.rng = np.random.default_rng([number, hour, 522])
                exact = exact_two_hour_values(policy, x, params.k0, hour, b, costs[hour:])
                chosen = policy.plan(x, params.k0, hour, b, costs[hour:]).action
                best = min(exact, key=exact.get)
                best_passive = min(value for action, value in exact.items() if action[1] == 0)
                best_query = min(value for action, value in exact.items() if action[1] == 1)
                output.append(dict(date=str(date), hour=hour, planner=type(policy).__name__,
                                   exact_query_worthwhile=best_query < best_passive - 1e-9,
                                   chosen_query=chosen.q, exact_query_advantage=best_passive - best_query,
                                   exact_cost_regret=exact[(chosen.u, chosen.q)] - exact[best]))
    return pd.DataFrame(output)


def high_runs(frame):
    longest = 0
    for _, day in frame.groupby(frame.index.date):
        high = day.z.to_numpy() == Regime.HIGH_DEMAND
        bounds = np.flatnonzero(np.diff(np.r_[False, high, False]))
        longest = max(longest, (bounds[1::2] - bounds[::2]).max(initial=0))
    return int(longest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/review_experiments")
    parser.add_argument("--holdout", type=Path, default=ROOT / "data/holdout_nov2026")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-days", type=int, help="Limit days per scope for a smoke run")
    parser.add_argument("--matched-trajectories", type=int, help="Reuse a frozen training-pilot choice")
    args = parser.parse_args()
    if args.workers < 1 or (args.max_days is not None and args.max_days < 1):
        parser.error("workers and max-days must be positive")
    if args.matched_trajectories is not None and args.matched_trajectories < 6:
        parser.error("matched-trajectories must be at least six")
    args.out.mkdir(parents=True, exist_ok=True)

    original = baseline2.complete_days(build_hourly(*INPUTS))
    train, replay = baseline2.split_days(original, .75)
    thresholds = fit_regime_thresholds(train)
    train = train.assign(z=label_regimes(train, thresholds))
    replay = replay.assign(z=label_regimes(replay, thresholds))
    new_inputs = tuple(args.holdout / name for name in ("load.csv", "forecast.csv", "lmp.csv"))
    new = baseline2.complete_days(build_hourly(*new_inputs))
    if new.empty or new.index[0] <= original.index[-1]:
        raise ValueError("new holdout must contain complete days strictly after the original dataset")
    new = new.assign(z=label_regimes(new, thresholds))
    # Keep all complete observed training episodes that contain a shortage proxy.
    high_days = train.loc[train.z == Regime.HIGH_DEMAND].index.date
    cases = train[np.isin(train.index.date, high_days)]
    frames = dict(original_replay=replay, november_holdout=new, training_stress=cases)
    if args.max_days is not None:
        frames = {name: frame.iloc[:args.max_days * 24] for name, frame in frames.items()}
    hmm, proxy = RegimeModel.fit(train), RegimeModel.fit(train, "proxy")
    scale = float(train.load.mean())
    price = max(0., float(train.loc[train.hour == 0, "price"].mean()))
    bundle = (train, thresholds, {"hmm": hmm, "proxy": proxy}, ForecastOutcomes(hmm, train, thresholds), scale, price)
    if args.matched_trajectories is None:
        chosen, pilot, pilot_dates = pick_search_budget(bundle)
    else:
        chosen, pilot, pilot_dates = args.matched_trajectories, [], []
    print(f"Evaluating POMCP with {chosen} trajectories against DESPOT 96/32", flush=True)

    tasks = []
    for scope, frame in frames.items():
        count = len(frame) // 24
        edges = np.linspace(0, count, min(args.workers, count) + 1, dtype=int)
        suite = BATTERY_CASES if scope == "training_stress" else REPLAY_CASES
        tasks.extend((scope, name, int(a), int(b)) for name in suite for a, b in zip(edges, edges[1:]))
    tasks.sort(key=lambda task: task[1] != "pbvi_paid")
    daily, timing = [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(bundle, frames, chosen)) as pool:
        for i, (results, time_rows) in enumerate(pool.map(run_batch, tasks), 1):
            daily.extend(results)
            timing.extend(time_rows)
            if i % 60 == 0 or i == len(tasks):
                print(f"Collected {i}/{len(tasks)} batches", flush=True)
    daily = pd.DataFrame(daily).sort_values(["environment", "policy", "date", "seed"])
    timing = pd.DataFrame(timing).sort_values(["environment", "policy", "date", "seed", "hour"])
    daily.to_csv(args.out / "daily.csv.gz", index=False)
    timing.to_csv(args.out / "decision_timing.csv.gz", index=False)
    metrics = [*METRICS, "refill", "terminal_level", "curtailed_charges", "out_of_support"]
    by_day = daily.groupby(["environment", "policy", "date"])[metrics].mean()
    by_day.groupby(level=["environment", "policy"]).mean().to_csv(args.out / "summary.csv")
    paired_results(daily).to_csv(args.out / "paired.csv", index=False)
    timing_summary = timing.assign(cache_state=np.where(timing.seed == 0, "fresh_forecast", "repeated_forecast"))
    timing_groups = ["environment", "policy", "cache_state"]
    timing_summary = timing_summary.groupby(timing_groups).decision_wall_ms.agg(
        p50_wall_ms="median", p95_wall_ms=lambda values: values.quantile(.95))
    cpu = daily.assign(cache_state=np.where(daily.seed == 0, "fresh_forecast", "repeated_forecast"))
    cpu["online_search_cpu_ms_per_decision"] = cpu.online_search_cpu_ms / 24
    timing_summary.join(cpu.groupby(timing_groups)[["cpu_ms", "online_search_cpu_ms_per_decision"]].mean()).to_csv(
        args.out / "timing_summary.csv")
    predictions, calibration = forecast_scores(bundle, frames)
    predictions.to_csv(args.out / "hourly_prediction.csv.gz", index=False)
    calibration.to_csv(args.out / "calibration.csv", index=False)
    validate_online_roots(bundle, frames["original_replay"], chosen).to_csv(args.out / "exact_online_checks.csv", index=False)
    sources = [file for file in (ROOT / "model").glob("*.py") if not file.name.startswith("test_")]
    fetcher = ROOT / "scripts/fetch_caiso_holdout.py"
    hashes = {}
    for file in (*INPUTS, *new_inputs, *sorted(sources), fetcher):
        path = file.resolve()
        key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        hashes[key] = sha256(path)
    manifest = dict(
        training=dict(start=str(train.index.date[0]), end=str(train.index.date[-1]), days=len(train) // 24,
                      thresholds=asdict(thresholds), load_scale=scale, mean_midnight_price=price),
        environments={name: dict(start=str(frame.index.date[0]), end=str(frame.index.date[-1]), days=len(frame) // 24,
                                 high_hours=int((frame.z == Regime.HIGH_DEMAND).sum()), longest_high_run=high_runs(frame))
                      for name, frame in frames.items()},
        matched_search=dict(trajectories=chosen, calibration=pilot, calibration_dates=pilot_dates,
                            despot=dict(scenarios=96, expansions=32)),
        replay_bootstrap=dict(seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS, block_days=7),
        cases={name: dict(**asdict(CASES.get(name, Case("archived_spec"))), seeds=seeds(name)) for name in REPLAY_CASES},
        runtime={name: version(name) for name in ("numpy", "pandas", "scipy")},
        hashes=hashes,
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(daily)} policy-day-seed rows to {args.out}", flush=True)


if __name__ == "__main__":
    main()
