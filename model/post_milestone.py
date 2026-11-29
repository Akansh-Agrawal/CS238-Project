"""Run the paired CAISO alert sweep and fitted-HMM oracle benchmark."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

import baseline1
import baseline2
from compare_hmm import sha256
from definitions import Params, Regime, build_hourly, fit_regime_thresholds, label_regimes
from fitted_simulator import LatentOracle, simulate_days, simulation_model
from pbvi import PBVIPlanner
from pomdp import BeliefPlanner, RegimeModel
from regime_hmm import predict_proxy, sequences


ROOT = Path(__file__).resolve().parents[1]
INPUTS = tuple(ROOT / "data" / name for name in (
    "caiso_load_2025-11_to_2026-11.csv",
    "caiso_load_forecast_2025-11_to_2026-11_complete.csv",
    "caiso_lmp_rt_5min_2025-11_to_2026-11_complete.csv",
))
METRICS = ["cost", "energy_cost", "unserved", "alerts"]
FEES = (0, 50, 150)
ACCURACIES = (.8, .9, 1.)
BUDGETS = (3, 24)
NOISE_SEEDS = (0, 1, 2)
BOOTSTRAP_SEED = 238
BOOTSTRAP_DRAWS = 3000


@dataclass(frozen=True)
class Setting:
    environment: str
    method: str
    model: str = ""
    budget: int = 0
    fee: float = 50
    accuracy: float = .9
    horizon: int = 24

    @property
    def name(self):
        policy = "_".join(filter(None, (self.model, self.method)))
        suffix = f"_k{self.budget}_fee{self.fee:g}_acc{self.accuracy:g}" if self.budget else ""
        return policy + suffix

    @property
    def seeds(self):
        return NOISE_SEEDS if self.budget and self.accuracy < 1 else (0,)


def experiment_settings():
    replay = [Setting("replay", "rule", horizon=0), Setting("replay", "mpc", horizon=6)]
    for model in ("hmm", "proxy"):
        replay.append(Setting("replay", "grid", model))
        replay.extend(Setting("replay", "grid", model, k, fee, accuracy)
                      for k, fee, accuracy in product(BUDGETS, FEES, ACCURACIES))
    replay.extend([Setting("replay", "pbvi", "hmm"), Setting("replay", "pbvi", "hmm", 3)])
    simulation = [
        Setting("simulation", "rule", horizon=0), Setting("simulation", "mpc", horizon=6),
        Setting("simulation", "oracle"), Setting("simulation", "grid", "hmm"),
        Setting("simulation", "grid", "hmm", 3), Setting("simulation", "grid", "hmm", 3, 0, 1),
        Setting("simulation", "pbvi", "hmm"), Setting("simulation", "pbvi", "hmm", 3),
    ]
    return replay + simulation


def initialize_worker(train, replay, simulation, models, scale):
    global worker_train, worker_days, worker_models, worker_scale
    worker_train, worker_models, worker_scale = train, models, scale
    worker_days = {}
    for name, frame in (("replay", replay), ("simulation", simulation)):
        days = [(i, date, day) for i, (date, day) in enumerate(frame.groupby(frame.index.date))]
        if name == "simulation":
            # Repeated forecast profiles share planner suffixes within a worker.
            days.sort(key=lambda entry: entry[2].forecast_date.iat[0])
        worker_days[name] = days


def run_task(task):
    setting, start, stop = task
    train, scale = worker_train, worker_scale
    params = Params(k0=setting.budget, kappa=setting.fee, eps=1 - setting.accuracy)
    if setting.method == "rule":
        policy = baseline1.RuleBasedPolicy(use_alerts=False).fit(train)
    elif setting.method == "mpc":
        policy = baseline2.MPCPolicy(setting.horizon, False, params, scale)
    elif setting.method == "oracle":
        policy = LatentOracle(worker_models["simulation_hmm"], params, scale, setting.horizon)
    else:
        planner = {"grid": BeliefPlanner, "pbvi": PBVIPlanner}[setting.method]
        key = "simulation_hmm" if setting.environment == "simulation" else setting.model
        policy = planner(worker_models[key], params, scale, setting.horizon, 16, bool(setting.budget))

    x = params.n_levels // 2
    results = []
    # Preserve seed 0's historical replay noise, including hours without queries.
    replay_rngs = {seed: np.random.default_rng(seed) for seed in setting.seeds}
    for rng in replay_rngs.values():
        if setting.environment == "replay":
            for _ in range(start):
                rng.random(24)
                rng.integers(len(Regime) - 1, size=24)
    for number, date, day in worker_days[setting.environment][start:stop]:
        high_hours = (day.z == Regime.HIGH_DEMAND).sum()
        if setting.method != "oracle" and setting.environment == "simulation":
            day = day.drop(columns=["latent", "forecast_date"])
        for seed in setting.seeds:
            rng = (replay_rngs[seed] if setting.environment == "replay"
                   else np.random.default_rng([seed, number]))
            if setting.method == "rule":
                totals = baseline1.run_day(day, policy, params, scale, rng, x)
            elif setting.method == "mpc":
                totals = baseline2.run_day(day, policy, train, scale, params, x, rng)
            else:
                totals = policy.run_day(day, x, rng)
            totals = {metric: float(total) if metric == "alerts" else float(total / scale)
                      for metric, total in totals.items()}
            results.append(dict(environment=setting.environment, policy=setting.name,
                                day=str(date), seed=seed, high_demand_hours=high_hours, **totals))
    return results


def calibrate_high_demand(train, test, hmm, proxy):
    # The calibration window is chronologically later than the preliminary fit.
    if train.index.date[-1] >= test.index.date[0]:
        raise ValueError("calibration requires a held-out test window")
    fitting, validation = baseline2.split_days(train, .8)
    thresholds = fit_regime_thresholds(fitting)
    fit_model = RegimeModel.fit(fitting.assign(z=label_regimes(fitting, thresholds)))

    def probability(model, frame):
        bins, groups = sequences(frame, model.residual_edges, model.price_edges)
        return predict_proxy(model, bins, groups)[:, :, Regime.HIGH_DEMAND].ravel()

    validation_truth = label_regimes(validation, thresholds).to_numpy() == Regime.HIGH_DEMAND
    validation_log_odds = logit(np.clip(probability(fit_model, validation), 1e-12, 1 - 1e-12))
    # A half-count keeps the intercept finite even if validation has no positives.
    frequency = (validation_truth.sum() + .5) / (len(validation_truth) + 1)
    offset = brentq(lambda shift: expit(validation_log_odds + shift).mean() - frequency, -40, 40)
    raw = probability(hmm, test)
    probabilities = {"hmm": raw, "calibrated_hmm": expit(logit(np.clip(raw, 1e-12, 1 - 1e-12)) + offset),
                     "proxy": probability(proxy, test)}
    truth = test.z.to_numpy() == Regime.HIGH_DEMAND
    scores, reliability = [], []
    edges = [0, .0025, .005, .01, .02, .04, .08, .16, .32, 1]
    for name, prediction in probabilities.items():
        scores.append(dict(model=name, hours=len(truth), actual=truth.mean(), predicted=prediction.mean(),
                           brier=np.square(prediction - truth).mean(),
                           log_loss=-np.log(np.maximum(np.where(truth, prediction, 1 - prediction), 1e-12)).mean()))
        bins = np.minimum(np.searchsorted(edges, prediction, side="right") - 1, len(edges) - 2)
        for i in np.unique(bins):
            mask = bins == i
            reliability.append(dict(model=name, lower=edges[i], upper=edges[i + 1], hours=mask.sum(),
                                    predicted=prediction[mask].mean(), actual=truth[mask].mean()))
    metadata = dict(fit_start=str(fitting.index.date[0]), fit_end=str(fitting.index.date[-1]),
                    validation_start=str(validation.index.date[0]), validation_end=str(validation.index.date[-1]),
                    validation_high_demand_hours=int(validation_truth.sum()),
                    validation_hours=len(validation_truth), log_odds_offset=offset)
    return pd.DataFrame(scores), pd.DataFrame(reliability), metadata


def summarize(daily, settings):
    by_day = daily.groupby(["environment", "policy", "day"])[METRICS].mean()
    summary, comparisons = [], []
    for environment in ("replay", "simulation"):
        frame = by_day.loc[environment]
        dates = frame.loc["rule"].index
        count = len(dates)
        block = 7 if environment == "replay" else 1
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        starts = rng.integers(count, size=(BOOTSTRAP_DRAWS, (count + block - 1) // block))
        draws = ((starts[:, :, None] + np.arange(block)) % count).reshape(BOOTSTRAP_DRAWS, -1)[:, :count]
        for setting in settings:
            if setting.environment != environment:
                continue
            values = frame.loc[setting.name]
            if not values.index.equals(dates):
                raise ValueError(f"paired days do not match for {setting.name}")
            summary.append(dict(**asdict(setting), policy=setting.name, days=count,
                                seeds=len(setting.seeds), **values.mean().to_dict()))
            references = []
            if setting.method != "rule":
                references.append(("rule", "rule"))
            if setting.budget:
                references.append((f"{setting.model}_{setting.method}", "alerts_disabled"))
            if environment == "simulation" and setting.method != "oracle":
                references.append(("oracle", "latent_oracle"))
            if setting.method == "grid" and setting.budget == 24:
                capped = Setting(environment, setting.method, setting.model, 3, setting.fee, setting.accuracy)
                references.append((capped.name, "three_alert_budget"))
            for reference, comparison in references:
                difference = values - frame.loc[reference]
                for metric in METRICS:
                    delta = difference[metric].to_numpy()
                    ci = np.quantile(delta[draws].mean(axis=1), [.025, .975])
                    comparisons.append(dict(environment=environment, policy=setting.name, reference=reference,
                                            comparison=comparison, metric=metric, days=count,
                                            difference=delta.mean(), lower_95=ci[0], upper_95=ci[1]))
    return pd.DataFrame(summary), pd.DataFrame(comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/post_milestone")
    parser.add_argument("--sim-days", type=int, default=1000)
    parser.add_argument("--sim-seed", type=int, default=238)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--replay-days", type=int, help="Limit held-out days for a smoke run")
    args = parser.parse_args()
    if min(args.sim_days, args.workers, args.replay_days or 1) < 1 or args.replay_days == 0:
        parser.error("workers and day counts must be positive")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    train, test = baseline2.split_days(baseline2.complete_days(build_hourly(*INPUTS)), .75)
    thresholds = fit_regime_thresholds(train)
    train = train.assign(z=label_regimes(train, thresholds))
    test = test.assign(z=label_regimes(test, thresholds))
    if args.replay_days is not None:
        test = test.iloc[:24 * args.replay_days]
    scale = float(train.load.mean())
    hmm, proxy = RegimeModel.fit(train), RegimeModel.fit(train, "proxy")
    fitted_simulation = simulation_model(hmm)
    simulation = simulate_days(fitted_simulation, train, args.sim_days, args.sim_seed)
    settings = experiment_settings()
    scores, reliability, calibration = calibrate_high_demand(train, test, hmm, proxy)
    scores.to_csv(out / "calibration_scores.csv", index=False)
    reliability.to_csv(out / "calibration_bins.csv", index=False)
    source_files = [path for path in (ROOT / "model").glob("*.py") if not path.name.startswith("test_")]
    manifest = dict(
        training=dict(days=train.index.normalize().nunique(), start=str(train.index.date[0]), end=str(train.index.date[-1])),
        replay=dict(days=test.index.normalize().nunique(), start=str(test.index.date[0]), end=str(test.index.date[-1])),
        simulation=dict(days=args.sim_days, seed=args.sim_seed,
                        high_demand_hours=int((simulation.z == Regime.HIGH_DEMAND).sum()),
                        forecast_profiles=int(simulation.forecast_date.nunique()),
                        forecast_source="whole training-day forecast profiles, sampled with replacement"),
        calibration=calibration, thresholds=asdict(thresholds), params=asdict(Params()),
        training_mean_load=scale, grid_resolution=16,
        runtime=dict(python=platform.python_version(), **{name: version(name) for name in ("numpy", "pandas", "scipy")}),
        metrics="Daily cost, energy cost and unserved energy divided by training mean load; alerts are daily counts",
        hmm_initialization=hmm.fit_info["selected_seed"],
        paired_ci=dict(draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, replay_block_days=7, simulation_block_days=1,
                       sampling="Average seeds within each day, then resample paired days"),
        settings=[dict(**asdict(s), policy=s.name, seeds=s.seeds) for s in settings],
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in (*INPUTS, *sorted(source_files))},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    tasks = []
    for setting in settings:
        count = args.sim_days if setting.environment == "simulation" else len(test) // 24
        batches = min(count, args.workers) if setting.environment == "simulation" or setting.method == "pbvi" else 1
        edges = np.linspace(0, count, batches + 1, dtype=int)
        tasks.extend((setting, int(start), int(stop)) for start, stop in zip(edges, edges[1:]))
    # Start the slower PBVI batches early to reduce idle workers at the end.
    tasks.sort(key=lambda task: task[0].method != "pbvi")
    worker_args = (train, test, simulation, {"hmm": hmm, "proxy": proxy, "simulation_hmm": fitted_simulation}, scale)
    print(f"Running {len(settings)} settings across {len(tasks)} batches", flush=True)
    results = []
    if args.workers == 1:
        initialize_worker(*worker_args)
        for task in tasks:
            results.extend(run_task(task))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker, initargs=worker_args) as pool:
            for i, rows in enumerate(pool.map(run_task, tasks), 1):
                results.extend(rows)
                if i % 8 == 0 or i == len(tasks):
                    print(f"Collected {i}/{len(tasks)} batches", flush=True)
    daily = pd.DataFrame(results).sort_values(["environment", "policy", "day", "seed"])
    daily.to_csv(out / "daily.csv.gz", index=False)
    summary, comparisons = summarize(daily, settings)
    summary.to_csv(out / "summary.csv", index=False)
    comparisons.to_csv(out / "paired_differences.csv", index=False)
    print(f"Saved {len(daily)} daily policy/seed results to {out}", flush=True)


if __name__ == "__main__":
    main()
