"""Compare load-first dispatch with physical battery carryover across days."""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd

import baseline1
import baseline2
from compare_hmm import sha256
from definitions import Params, build_hourly, fit_regime_thresholds, label_regimes
from forecast_storage import ForecastGridPlanner, ForecastOutcomes
from pomdp import RegimeModel
from post_milestone import INPUTS, METRICS, ROOT
from review_experiments import paired_results


class CarryoverGrid(ForecastGridPlanner):
    def _prepare_day(self, forecasts, start_level):
        # Value a common next-day target independently of today's realized opening balance.
        return super()._prepare_day(forecasts, self.params.n_levels // 2)


def evaluate(name, policy, params, frame, scale):
    previous = None
    level = params.n_levels // 2
    rows = []
    for i, (date, day) in enumerate(frame.groupby(frame.index.date)):
        if previous is not None and date != previous + timedelta(days=1):
            raise ValueError("battery carryover requires consecutive complete days")
        previous = date
        initial, trace = level, []
        rng = np.random.default_rng(i)
        if name == "rule":
            totals = baseline1.run_day(day, policy, params, scale, rng, level, trace=trace)
        else:
            totals = policy.run_day(day, level, rng, trace=trace)
        level = trace[-1]["next_level"]
        metrics = {key: total if key == "alerts" else total / scale for key, total in totals.items()}
        rows.append(dict(date=str(date), policy=name, start_level=initial, end_level=level, refill=0., **metrics))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/review_experiments")
    parser.add_argument("--holdout", type=Path, default=ROOT / "data/holdout_nov2026")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train, test = baseline2.split_days(baseline2.complete_days(build_hourly(*INPUTS)), .75)
    thresholds = fit_regime_thresholds(train)
    train = train.assign(z=label_regimes(train, thresholds))
    holdout = tuple(args.holdout / filename for filename in ("load.csv", "forecast.csv", "lmp.csv"))
    new = baseline2.complete_days(build_hourly(*holdout))
    if new.empty or new.index[0] <= test.index[-1]:
        raise ValueError("carryover holdout must follow the original replay")
    model = RegimeModel.fit(train)
    scale = float(train.load.mean())
    target_price = max(0., float(train.loc[train.hour == 0, "price"].mean()))
    outcomes = ForecastOutcomes(model, train, thresholds)
    params = Params(k0=0, load_first=True)
    records = []
    for environment, raw in (("original_replay", test), ("november_holdout", new)):
        frame = raw.assign(z=label_regimes(raw, thresholds))
        for name in ("rule", "forecast_grid"):
            policy = (baseline1.RuleBasedPolicy(use_alerts=False).fit(train) if name == "rule" else
                      CarryoverGrid(model, params, scale, outcomes, forecast_aware=True, refill_price=target_price))
            records.extend(dict(environment=environment, **row) for row in evaluate(name, policy, params, frame, scale))
    daily = pd.DataFrame(records).sort_values(["environment", "policy", "date"])
    daily.to_csv(args.out / "carryover_daily.csv", index=False)
    aggregation = daily.groupby(["environment", "policy"]).agg(
        days=("date", "size"), first_level=("start_level", "first"), last_level=("end_level", "last"),
        **{metric: (metric, "mean") for metric in METRICS},
    )
    aggregation.to_csv(args.out / "carryover_summary.csv")
    paired_results(daily).to_csv(args.out / "carryover_paired.csv", index=False)
    code = (Path(__file__), ROOT / "model/forecast_storage.py", ROOT / "model/review_experiments.py")
    hashes = {str(path.resolve().relative_to(ROOT)) if path.resolve().is_relative_to(ROOT) else str(path.resolve()):
              sha256(path) for path in (*INPUTS, *holdout, *code)}
    manifest = dict(start_level=params.n_levels // 2, grid_terminal_target=params.n_levels // 2,
                    grid_terminal_price=target_price, load_first=True, hashes=hashes)
    (args.out / "carryover_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {len(daily)} days of uninterrupted dispatch to {args.out}", flush=True)


if __name__ == "__main__":
    main()
