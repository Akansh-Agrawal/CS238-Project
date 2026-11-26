"""MPC baseline for ``Watt Comes Next?``.

The controller plans over a deterministic six-hour forecast, applies only the
first action, and replans at the next hourly step.  The replay helpers mirror
``baseline1.py`` so policy comparisons use the same split and accounting.
"""
from __future__ import annotations

import argparse
import os
import tempfile
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

import definitions as defs

Regime, Batt, State, Action, Params = (
    defs.Regime, defs.Batt, defs.State, defs.Action, defs.Params
)
build_hourly, label_regimes, reward, battery_step = (
    defs.build_hourly, defs.label_regimes, defs.reward, defs.battery_step
)


@dataclass(frozen=True)
class ForecastStep:
    load_mwh: float
    expected_price: float
    expected_cap_frac: float
    regime_probs: tuple[float, ...]
    regime_prices: tuple[float, ...]
    regime_caps: tuple[float, ...]


@dataclass(frozen=True)
class MPCPlan:
    actions: tuple[Action, ...]
    objective: float


class MPCPolicy:
    """Finite-horizon deterministic MPC with optional alert decisions."""

    def __init__(
        self,
        horizon: int = 6,
        allow_alerts: bool = False,
        params: Params | None = None,
        load_scale: float = 1.0,
    ):
        if horizon < 1:
            raise ValueError("horizon must be positive")
        if load_scale <= 0:
            raise ValueError("load_scale must be positive")
        self.horizon = horizon
        self.allow_alerts = allow_alerts
        self.params = params or Params()
        self.load_scale = load_scale
        self.last_alert: int | None = None
        self.alert_age = 99

    def reset_day(self) -> None:
        self.last_alert = None
        self.alert_age = 99

    def observe_alert(self, reported_regime: int | None) -> None:
        self.alert_age += 1
        if reported_regime is not None:
            self.last_alert = reported_regime
            self.alert_age = 0

    def plan(self, state: State, forecast: list[ForecastStep]) -> MPCPlan:
        if not forecast:
            raise ValueError("forecast must contain at least one step")
        steps = tuple(forecast[: self.horizon])
        p = self.params
        actions = (Batt.HOLD, Batt.CHARGE, Batt.DISCHARGE)
        q_values = (0, 1) if self.allow_alerts else (0,)

        def conditioned_steps(
            remaining: tuple[ForecastStep, ...], posterior: np.ndarray
        ) -> tuple[ForecastStep, ...]:
            return tuple(ForecastStep(
                step.load_mwh,
                float(posterior @ np.asarray(step.regime_prices)),
                float(posterior @ np.asarray(step.regime_caps)),
                tuple(posterior),
                step.regime_prices,
                step.regime_caps,
            ) for step in remaining)

        def alert_outcomes(step: ForecastStep) -> list[tuple[float, np.ndarray]]:
            prior = np.asarray(step.regime_probs)
            outcomes = []
            for reported in range(len(Regime)):
                likelihood = np.full(len(Regime), p.eps / 2)
                likelihood[reported] = 1 - p.eps
                probability = float(prior @ likelihood)
                if probability == 0:
                    continue
                posterior = prior * likelihood / probability
                outcomes.append((probability, posterior))
            return outcomes

        @lru_cache(maxsize=None)
        def solve(
            t: int, x: int, k: int, scenario: tuple[ForecastStep, ...]
        ) -> tuple[float, tuple[Action, ...]]:
            if t == len(scenario):
                return 0.0, ()
            best: tuple[float, tuple[Action, ...]] | None = None
            step = scenario[t]
            for u in actions:
                for q in q_values:
                    if q and k == 0:
                        continue
                    next_x, delta = battery_step(x, u, p)
                    need = max(0.0, step.load_mwh + delta)
                    purchased = min(
                        need, step.expected_cap_frac * step.load_mwh
                    )
                    unserved = need - purchased
                    value = -(
                        step.expected_price * purchased
                        + p.lam * unserved
                        + (p.kappa / self.load_scale) * q
                    )
                    if q:
                        expected_future = 0.0
                        tail: tuple[Action, ...] = ()
                        best_branch_value = -np.inf
                        for probability, posterior in alert_outcomes(step):
                            updated = scenario[:t + 1] + conditioned_steps(
                                scenario[t + 1:], posterior
                            )
                            branch_value, branch_tail = solve(
                                t + 1, next_x, k - 1, updated
                            )
                            expected_future += probability * branch_value
                            if branch_value > best_branch_value:
                                best_branch_value = branch_value
                                tail = branch_tail
                        future = expected_future
                    else:
                        future, tail = solve(
                            t + 1, next_x, k, scenario
                        )
                    candidate = (value + future, (Action(u, q),) + tail)
                    # Stable ordering makes HOLD win exact ties over charge and
                    # discharge, which avoids arbitrary battery cycling.
                    if best is None or candidate[0] > best[0]:
                        best = candidate
            if best is None:
                raise RuntimeError("no feasible MPC action")
            return best

        objective, planned_actions = solve(0, state.x, state.k, steps)
        return MPCPlan(planned_actions, objective)

    def act(self, state: State, forecast: list[ForecastStep]) -> Action:
        """Return the first receding-horizon action."""
        return self.plan(state, forecast).actions[0]


def _concat_csvs(paths: list[str]) -> str:
    if len(paths) == 1:
        return paths[0]
    frame = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    fd, output = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    frame.to_csv(output, index=False)
    return output


def complete_days(df: pd.DataFrame) -> pd.DataFrame:
    day = pd.Series(df.index.date, index=df.index)
    counts = day.map(day.value_counts())
    return df[counts == 24]


def split_days(df: pd.DataFrame, train_frac: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be strictly between 0 and 1")
    days = np.array(sorted(set(df.index.date)))
    cut = int(len(days) * train_frac)
    mask = pd.Series(df.index.date, index=df.index)
    return df[mask.isin(days[:cut])], df[mask.isin(days[cut:])]


def _regime_forecast(train: pd.DataFrame, tau: int) -> np.ndarray:
    """Estimate a regime distribution using training data and hour only."""
    counts = train.loc[train["hour"] == tau, "z"].value_counts()
    probabilities = np.ones(len(Regime), dtype=float)
    for regime in Regime:
        probabilities[int(regime)] += counts.get(int(regime), 0)
    return probabilities / probabilities.sum()


def make_forecast(
    rows: pd.DataFrame,
    train: pd.DataFrame,
    load_scale: float,
    params: Params,
    alert_y: int | None = None,
) -> list[ForecastStep]:
    """Convert future point forecasts into deterministic MPC inputs.

    Regime probabilities come only from the training split.  The current/test
    rows contribute point load forecasts, but their realized labels and prices
    are never used to construct the MPC forecast.
    """
    price_by_regime = train.groupby("z")["price"].mean()
    result: list[ForecastStep] = []
    for _, row in rows.iterrows():
        probabilities = _regime_forecast(train, int(row["hour"]))
        if alert_y is not None:
            likelihood = np.full(len(Regime), params.eps / 2)
            likelihood[alert_y] = 1 - params.eps
            probabilities = probabilities * likelihood
            probabilities /= probabilities.sum()
        expected_price = sum(
            probabilities[int(regime)] * price_by_regime.get(int(regime), 0.0)
            for regime in Regime
        )
        expected_cap = sum(
            probabilities[int(regime)] * params.cap_frac[regime]
            for regime in Regime
        )
        result.append(ForecastStep(
            load_mwh=float(row["fcst"]) / load_scale,
            expected_price=float(expected_price),
            expected_cap_frac=float(expected_cap),
            regime_probs=tuple(probabilities),
            regime_prices=tuple(
                float(price_by_regime.get(int(regime), 0.0))
                for regime in Regime
            ),
            regime_caps=tuple(float(params.cap_frac[regime]) for regime in Regime),
        ))
    return result


def run_day(
    day: pd.DataFrame,
    policy: MPCPolicy,
    train: pd.DataFrame,
    load_scale: float,
    params: Params,
    x0: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    x, k = x0, params.k0
    policy.reset_day()
    totals = {"cost": 0.0, "energy_cost": 0.0, "unserved": 0.0, "alerts": 0}
    for position, (_, row) in enumerate(day.iterrows()):
        state = State(x, Regime(int(row["z"])), int(row["hour"]), k)
        forecast = make_forecast(
            day.iloc[position:position + policy.horizon],
            train,
            load_scale,
            params,
            policy.last_alert if policy.alert_age < 2 else None,
        )
        action = policy.act(state, forecast)
        load = float(row["load"]) / load_scale
        rew, info = reward(
            state, action, load, float(row["price"]), params, load_scale
        )
        totals["cost"] += -rew
        totals["energy_cost"] += (
            float(row["price"]) * info["m"] * load_scale
        )
        totals["unserved"] += info["U"] * load_scale
        totals["alerts"] += action.q
        x, k = info["x_next"], info["k_next"]
        reported_regime = None
        if action.q:
            true_regime = int(row["z"])
            if rng.random() > params.eps:
                reported_regime = true_regime
            else:
                reported_regime = int(rng.choice(
                    [i for i in range(len(Regime)) if i != true_regime]
                ))
        policy.observe_alert(reported_regime)
    return totals


def evaluate(
    df: pd.DataFrame,
    train: pd.DataFrame,
    policy: MPCPolicy,
    params: Params,
    load_scale: float,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for date, day in df.groupby(df.index.date):
        result = run_day(day, policy, train, load_scale, params,
                         x0=params.n_levels // 2, rng=rng)
        result["date"] = date
        result["n_highdemand_hours"] = int(
            (day["z"] == int(Regime.HIGH_DEMAND)).sum()
        )
        rows.append(result)
    result = pd.DataFrame(rows).set_index("date")
    result["cost_per_avg_load_unit"] = result["cost"] / load_scale
    result["energy_cost_per_avg_load_unit"] = result["energy_cost"] / load_scale
    result["unserved_per_avg_load_unit"] = result["unserved"] / load_scale
    return result


def summarize(name: str, result: pd.DataFrame) -> None:
    print(f"\n[{name}] days={len(result)}")
    print("  normalized benchmark metrics (per training-period mean load, MW):")
    print(f"  mean cost/day      : "
          f"{result['cost_per_avg_load_unit'].mean():10.4f}")
    print(f"  mean energy cost   : "
          f"{result['energy_cost_per_avg_load_unit'].mean():10.4f}")
    print(f"  mean unserved/day  : "
          f"{result['unserved_per_avg_load_unit'].mean():10.6f}")
    print(f"  CAISO-scaled modeled cost/day (not a local bill): "
          f"{result['cost'].mean():,.2f}")
    print(f"  mean alerts/day    : {result['alerts'].mean():10.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_data_dir = os.path.join(project_root, "data")
    parser.add_argument(
        "--load",
        nargs="+",
        default=[os.path.join(default_data_dir,
                              "caiso_load_2025-11_to_2026-11.csv")],
    )
    parser.add_argument(
        "--fcst",
        nargs="+",
        default=[os.path.join(
            default_data_dir,
            "caiso_load_forecast_2025-11_to_2026-11_complete.csv",
        )],
    )
    parser.add_argument(
        "--price",
        default=os.path.join(
            default_data_dir,
            "caiso_lmp_rt_5min_2025-11_to_2026-11_complete.csv",
        ),
        help="Complete CAISO 5-minute real-time LMP CSV",
    )
    parser.add_argument(
        "--price-location",
        choices=["average", *defs.PRICE_LOCATIONS],
        default="average",
        help="Use the equal three-hub proxy or one CAISO trading hub",
    )
    parser.add_argument("--train-frac", type=float, default=0.75)
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--allow-alerts", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out",
        default=os.path.join(project_root, "results", "baseline2_results.csv"),
    )
    args = parser.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    df = build_hourly(
        _concat_csvs(args.load), _concat_csvs(args.fcst), args.price,
        args.price_location,
    )
    defs.check_coverage(df)
    df = complete_days(df)
    train_unlabeled, _ = split_days(df, args.train_frac)
    thresholds = defs.fit_regime_thresholds(train_unlabeled)
    df["z"] = label_regimes(df, thresholds)
    train, test = split_days(df, args.train_frac)
    params = Params()
    load_scale = float(train["load"].mean())
    policy = MPCPolicy(args.horizon, args.allow_alerts, params, load_scale)
    train_result = evaluate(train, train, policy, params, load_scale, args.seed)
    result = evaluate(test, train, policy, params, load_scale, args.seed)
    summarize("TRAIN", train_result)
    summarize("TEST", result)
    result.to_csv(args.out)
    print(f"\nsaved per-day test results -> {args.out}")


if __name__ == "__main__":
    main()
