"""Reproduce HMM/proxy replay comparisons with the unchanged baseline environment."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from baseline2 import complete_days, split_days
from definitions import Params, build_hourly, fit_regime_thresholds, label_regimes
from pomdp import BeliefPlanner, RegimeModel, evaluate_days
from pbvi import PBVIPlanner
from regime_hmm import model_diagnostics, save_model


def replay(task):
    name, method, horizon, alerts, seed, model, params, scale, test, destination = task
    planner_class = BeliefPlanner if method == "grid" else PBVIPlanner
    planner = planner_class(model, params, scale, horizon, 16, alerts)
    start = time.perf_counter()
    result = evaluate_days(test, planner.run_day, params, scale, seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination)
    return dict(name=name, method=method, horizon=horizon, alerts_enabled=alerts, seed=seed,
                source=result_source(destination),
                test_days=len(result), mean_cost=float(result.cost_per_avg_load_unit.mean()),
                mean_energy_cost=float(result.energy_cost_per_avg_load_unit.mean()),
                mean_unserved=float(result.unserved_per_avg_load_unit.mean()),
                mean_alerts=float(result.alerts.mean()), replay_seconds=time.perf_counter() - start)


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def result_source(path):
    root = Path(__file__).resolve().parent.parent
    try:
        return str(path.resolve().relative_to(root))
    except ValueError:
        return str(path.resolve())


def deduplicate_results(results, output):
    """Retain each experiment row, sharing identical per-day output files."""
    root = Path(__file__).resolve().parent.parent
    seen, replacements = {}, {}
    for row in sorted(results, key=lambda r: (r['method'], r['horizon'], not r['alerts_enabled'], r['seed'])):
        path = (root / row['source']).resolve()
        if path in replacements:
            row['source'] = replacements[path]
            continue
        fingerprint = sha256(path)
        if fingerprint in seen:
            canonical = seen[fingerprint]
            if path != (root / canonical).resolve() and path.parent == output.resolve():
                path.unlink()
                row['source'] = canonical
                replacements[path] = canonical
        else:
            seen[fingerprint] = row['source']


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=root / "results/hmm_comparison")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--restarts", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=150)
    parser.add_argument("--rerun-proxy", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    data = root / "data"
    inputs = [data / name for name in (
        "caiso_load_2025-11_to_2026-11.csv",
        "caiso_load_forecast_2025-11_to_2026-11_complete.csv",
        "caiso_lmp_rt_5min_2025-11_to_2026-11_complete.csv")]
    frame = complete_days(build_hourly(*inputs))
    train, test = split_days(frame, .75)
    thresholds = fit_regime_thresholds(train)
    train = train.assign(z=label_regimes(train, thresholds))
    test = test.assign(z=label_regimes(test, thresholds))
    params, scale = Params(), float(train.load.mean())
    print("Fitting HMM; selection uses training observations only ...", flush=True)
    start = time.perf_counter()
    hmm = RegimeModel.fit(train, restarts=args.restarts, max_iter=args.max_iter)
    proxy = RegimeModel.fit(train, "proxy")
    diagnostics = dict(hmm=model_diagnostics(hmm, test), proxy=model_diagnostics(proxy, test))
    save_model(hmm, output / "hmm_model.json", diagnostics)
    print(f"HMM fit in {time.perf_counter()-start:.2f}s; selected seed {hmm.fit_info['selected_seed']}; "
          f"converged={hmm.fit_info['converged']}", flush=True)
    print("Predictive diagnostics:", json.dumps(diagnostics), flush=True)
    source_files = [root / name for name in ("model/regime_hmm.py", "model/pomdp.py", "model/pbvi.py",
                    "model/definitions.py", "model/baseline1.py", "model/baseline2.py", "model/compare_hmm.py")]
    fingerprints = {str(path.relative_to(root)): sha256(path) for path in inputs + source_files}
    metadata = dict(train_days=len(set(train.index.date)), test_days=len(set(test.index.date)),
                    test_start=str(test.index.date.min()), test_end=str(test.index.date.max()),
                    params=asdict(params), training_mean_load=scale, seeds=args.seeds,
                    grid_resolution=16, thresholds=asdict(thresholds),
                    source_sha256=fingerprints, diagnostics=diagnostics,
                    scoring="Original proxy labels, shortage caps, reward and alert truth unchanged",
                    fitting="Three latent states; passive-observation EM; chronological validation selection",
                    alignment="Soft training proxy contingency; no learned state ID sets a purchase cap")
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    tasks, results = [], []
    for model_name, model in (("hmm", hmm), ("proxy", proxy)):
        for method in ("grid", "pbvi"):
            for horizon in (6, 24):
                for alerts in (False, True):
                    seeds = args.seeds if alerts else [0]
                    for seed in seeds:
                        name = f"{model_name}_{method}_h{horizon}_{'alerts' if alerts else 'no_alerts'}_seed{seed}"
                        previous = root / f"results/pomdp_comparison/{method}_h{horizon}_{'alerts' if alerts else 'no_alerts'}.csv"
                        if model_name == "proxy" and seed == 0 and previous.exists() and not args.rerun_proxy:
                            original = pd.read_csv(previous, index_col="date")
                            if list(original.index) != [str(day) for day in sorted(set(test.index.date))]:
                                raise ValueError("Previous proxy results have different test dates")
                            old_metadata = json.loads((previous.parent / "metadata.json").read_text())
                            for path in inputs:
                                key = str(path.relative_to(root))
                                if old_metadata["source_sha256"][key] != fingerprints[key]:
                                    raise ValueError("Old proxy benchmark used different inputs; use --rerun-proxy")
                            # Recheck the exact current proxy policy and accounting on the first day.
                            cls = BeliefPlanner if method == "grid" else PBVIPlanner
                            first = cls(proxy, params, scale, horizon, 16, alerts).run_day(
                                test.iloc[:24], params.n_levels//2, np.random.default_rng(seed))
                            np.testing.assert_allclose(first["cost"], original.iloc[0]["cost"], rtol=0, atol=1e-7)
                            results.append(dict(name=name, method=method, horizon=horizon,
                                                source=result_source(previous),
                                                alerts_enabled=alerts, seed=seed, test_days=len(original),
                                                mean_cost=float(original.cost_per_avg_load_unit.mean()),
                                                mean_energy_cost=float(original.energy_cost_per_avg_load_unit.mean()),
                                                mean_unserved=float(original.unserved_per_avg_load_unit.mean()),
                                                mean_alerts=float(original.alerts.mean()),
                                                replay_seconds=0., reused_previous_proxy=True))
                        else:
                            destination = previous if model_name == 'proxy' and seed == 0 else output / f'{name}.csv'
                            tasks.append((name, method, horizon, alerts, seed, model, params, scale, test, destination))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(replay, task): task[0] for task in tasks}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"{result['name']}: cost={result['mean_cost']:.4f}, "
                  f"unserved={result['mean_unserved']:.6f}, alerts={result['mean_alerts']:.3f}", flush=True)
    deduplicate_results(results, output)
    table = pd.DataFrame(results)
    table["regime_model"] = table.name.str.split("_").str[0]
    table.sort_values(["regime_model", "method", "horizon", "alerts_enabled", "seed"]).to_csv(output / "summary.csv", index=False)
    print("Saved complete results to", output, flush=True)


if __name__ == "__main__":
    main()
