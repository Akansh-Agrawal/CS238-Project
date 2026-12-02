"""POMDP planners for CAISO storage hedging and alert purchases.

Fit a three-state HMM to training observations (or use the proxy-model ablation).
Plan on the belief simplex and replay with actual load and real-time prices.
Select grid (default), PBVI, POMCP, DESPOT, or the prior-only control.
The day-ahead load forecast is known when planning. An hour's observations
arrive after acting and describe that hour's regime, before its transition.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

from baseline2 import complete_days, split_days, summarize
from definitions import (
    PRICE_LOCATIONS, Action, Batt, Obs, Params, Regime, State, battery_step,
    build_hourly, fit_regime_thresholds,
    fit_transitions, label_regimes, reward, time_bin,
)

BATTERY_ACTIONS = (Batt.HOLD, Batt.CHARGE, Batt.DISCHARGE)


@dataclass(frozen=True)
class RegimeModel:
    initial_belief: np.ndarray
    transitions: dict[tuple[int, int], np.ndarray]
    residual_edges: np.ndarray
    price_edges: np.ndarray
    emissions: np.ndarray
    samples: tuple[np.ndarray, ...]
    sample_weights: tuple[np.ndarray, ...] | None = None
    sample_labels: np.ndarray | None = None
    proxy_given_bin: np.ndarray | None = None
    fit_info: dict | None = None

    @classmethod
    def fit(cls, train: pd.DataFrame, method: str = "hmm", **options) -> RegimeModel:
        if method == "hmm":
            from regime_hmm import fit_regime_hmm
            return fit_regime_hmm(train, **options)
        if method != "proxy":
            raise ValueError("regime model must be 'hmm' or 'proxy'")
        return cls.fit_proxy(train)

    @classmethod
    def fit_proxy(cls, train: pd.DataFrame) -> RegimeModel:
        quantiles = (0.2, 0.5, 0.8)
        residual_edges = np.unique(train["resid"].quantile(quantiles))
        price_edges = np.unique(train["price"].quantile(quantiles))
        n_price_bins = len(price_edges) + 1
        n_bins = (len(residual_edges) + 1) * n_price_bins
        bins = (
            np.searchsorted(residual_edges, train["resid"]) * n_price_bins
            + np.searchsorted(price_edges, train["price"])
        )
        pooled_counts = np.bincount(bins, minlength=n_bins) + 1
        pooled = pooled_counts / pooled_counts.sum()
        emissions, samples = [], []
        for regime in Regime:
            mask = train["z"] == regime
            if not mask.any():
                raise ValueError(f"Training split has no {regime.name} hours")
            samples.append(train.loc[mask, ["resid", "price"]].to_numpy())
            counts = np.bincount(bins[mask], minlength=n_bins) + pooled
            emissions.append(counts / counts.sum())

        midnight = train.loc[train["hour"] == 0, "z"].to_numpy(dtype=int)
        initial = np.bincount(midnight, minlength=len(Regime)) + 1
        return cls(initial / initial.sum(), fit_transitions(train["z"]),
                   residual_edges, price_edges, np.array(emissions), tuple(samples))

    def observation_index(self, obs: Obs) -> int:
        passive = (
            np.searchsorted(self.residual_edges, obs.r) * (len(self.price_edges) + 1)
            + np.searchsorted(self.price_edges, obs.price)
        )
        return passive if obs.y is None else passive * len(Regime) + obs.y

    def observation_likelihoods(self, error: float, query: int) -> np.ndarray:
        if not query:
            return self.emissions
        alert = np.full((len(Regime), len(Regime)), error / (len(Regime) - 1))
        np.fill_diagonal(alert, 1 - error)
        if self.proxy_given_bin is not None:
            # The real alert still reports the original benchmark proxy label.
            # Learned latent states need not coincide with those three labels.
            reports = self.proxy_given_bin @ alert
            return (self.emissions[:, :, None] * reports).reshape(len(Regime), -1)
        return (self.emissions[:, :, None] * alert[:, None, :]).reshape(len(Regime), -1)


def observation_branches(
    beliefs: np.ndarray, likelihoods: np.ndarray, transition: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return observation probabilities and predictive beliefs for the next hour."""
    weighted = beliefs[:, None, :] * likelihoods.T
    probabilities = weighted.sum(axis=-1)
    predicted = weighted @ transition
    denominators = probabilities[:, :, None]
    np.divide(predicted, denominators, out=predicted, where=denominators > 0)
    return probabilities, predicted


@dataclass(frozen=True)
class GridPlan:
    action: Action
    expected_cost: float  # normalized cost, with interpolated continuation


class BeliefPolicy:
    """Shared fitted model, observation timing, costs and replay for belief solvers."""

    supports_charge_curtailment = False

    def __init__(
        self, model: RegimeModel, params: Params, load_scale: float,
        horizon: int = 6, grid_resolution: int = 16, allow_alerts: bool = False,
    ):
        if horizon < 1 or grid_resolution < 1 or load_scale <= 0:
            raise ValueError("horizon, grid resolution and load scale must be positive")
        if not 0 <= params.eps <= 1 or params.kappa < 0:
            raise ValueError("alert error must be in [0, 1] and alert cost nonnegative")
        if params.load_first and not self.supports_charge_curtailment:
            raise ValueError("load-first planning requires a charge-outcome model")
        self.model, self.params, self.load_scale = model, params, load_scale
        self.horizon, self.allow_alerts = horizon, allow_alerts
        self.alert_fee = params.kappa / load_scale
        self.likelihoods = tuple(
            model.observation_likelihoods(params.eps, q) for q in (0, 1)
        )
        self.next_levels = np.array([
            [battery_step(x, action, params)[0] for action in BATTERY_ACTIONS]
            for x in range(params.n_levels)
        ])
        self.effective_actions = np.where(
            self.next_levels == np.arange(params.n_levels)[:, None],
            0, np.arange(len(BATTERY_ACTIONS)),
        )

    def planning_costs(self, x, k, hour, belief, costs):
        if not 0 <= x < self.params.n_levels or not 0 <= k <= self.params.k0:
            raise ValueError("battery level or alert budget outside configured bounds")
        if not 0 <= hour < 24:
            raise ValueError("planning hour must be in 0..23")
        belief = np.asarray(belief)
        if (belief.shape != (3,) or not np.isfinite(belief).all()
                or (belief < 0).any() or not np.isclose(belief.sum(), 1)):
            raise ValueError("belief must contain three probabilities summing to one")
        costs = np.asarray(costs[:min(self.horizon, 24 - hour)], dtype=float)
        if (costs.ndim != 4 or costs.shape[1:] != (self.params.n_levels, 3, 3)
                or not len(costs) or not np.isfinite(costs).all()):
            raise ValueError("costs must have shape (hours, battery levels, 3 actions, 3 regimes)")
        return costs

    def update(self, belief: np.ndarray, hour: int, obs: Obs) -> np.ndarray:
        likelihood = self.likelihoods[int(obs.y is not None)]
        column = self.model.observation_index(obs)
        probabilities, predicted = observation_branches(
            belief[None, :], likelihood[:, column:column + 1],
            self.model.transitions[time_bin(hour)],
        )
        if probabilities[0, 0] == 0:
            raise ValueError("Observed signal has zero probability under the belief")
        return predicted[0, 0]

    def stage_costs(self, forecasts: np.ndarray) -> np.ndarray:
        """Expected normalized cost indexed by hour, battery level, action and regime."""
        p = self.params
        deltas = np.array([battery_step(x, u, p)[1] for x, u in (
            (0, Batt.HOLD), (0, Batt.CHARGE), (p.n_levels - 1, Batt.DISCHARGE),
        )])
        costs = np.empty((len(forecasts), len(BATTERY_ACTIONS), len(Regime)))
        sample_caps = (None if self.model.sample_labels is None else
                       np.array([p.cap_frac[Regime(int(z))] for z in self.model.sample_labels]))
        for regime, samples in zip(Regime, self.model.samples):
            residuals, prices = samples.T
            loads = forecasts[:, None, None] * (1 + residuals)
            need = np.maximum(0.0, loads + deltas[:, None])
            caps = p.cap_frac[regime] if sample_caps is None else sample_caps
            if np.any(caps * loads < deltas[1]):
                raise ValueError("a purchase cap can curtail charging, which requires a charge-outcome model")
            purchased = np.minimum(need, caps * loads)
            unserved = need - purchased
            sample_costs = prices * purchased + p.lam * unserved
            if self.model.sample_weights is None:
                costs[:, :, regime] = sample_costs.mean(axis=-1)
            else:
                costs[:, :, regime] = np.einsum(
                    "tui,i->tu", sample_costs, self.model.sample_weights[regime])
        return costs[:, self.effective_actions, :]

    def alert_truth(self, row) -> int:
        return int(row.z)

    def passive_report(self, row):
        return None

    def observe_dispatch(self, belief, row, level, action, next_level, report):
        return self.update(belief, row.hour, Obs(row.resid, row.price, report))

    def run_day(self, day: pd.DataFrame, x: int, rng: np.random.Generator, *, trace=None, costs=None) -> dict[str, float]:
        p, scale = self.params, self.load_scale
        k, belief = p.k0, self.model.initial_belief
        if costs is None:
            costs = self.stage_costs(day["fcst"].to_numpy() / scale)
        # Give each replay hour the same potential alert across policy variants.
        alert_errors = rng.random(len(day)) < p.eps
        incorrect_reports = rng.integers(len(Regime) - 1, size=len(day))
        totals = dict(cost=0.0, energy_cost=0.0, unserved=0.0, alerts=0)
        for t, row in enumerate(day.itertuples()):
            action = self.act(x, k, row.hour, belief, costs[t:])
            regime = Regime(row.z)
            rew, info = reward(State(x, regime, row.hour, k), action,
                               row.load / scale, row.price, p, scale)
            totals["cost"] -= rew
            totals["energy_cost"] += row.price * info["m"] * scale
            totals["unserved"] += info["U"] * scale
            totals["alerts"] += action.q
            if trace is not None:
                trace.append(dict(hour=row.hour, level=x, next_level=info["x_next"],
                                  action=action.u.name, alert=action.q, unserved=info["U"], belief=belief.copy()))
            reported = self.passive_report(row)
            if action.q:
                reported = self.alert_truth(row)
                if alert_errors[t]:
                    alternatives = [z for z in Regime if z != reported]
                    reported = int(alternatives[incorrect_reports[t]])
            belief = self.observe_dispatch(belief, row, x, action, info["x_next"], reported)
            x, k = info["x_next"], info["k_next"]
        return totals


class BeliefPlanner(BeliefPolicy):
    """Receding-horizon dynamic programming with interpolation on the simplex."""

    def __init__(
        self, model: RegimeModel, params: Params, load_scale: float,
        horizon: int = 6, grid_resolution: int = 16, allow_alerts: bool = False,
    ):
        super().__init__(model, params, load_scale, horizon, grid_resolution, allow_alerts)
        self.grid = np.array([
            (i, j, grid_resolution - i - j)
            for i in range(grid_resolution + 1)
            for j in range(grid_resolution - i + 1)
        ]) / grid_resolution
        self.triangles = Delaunay(self.grid[:, :2])
        self.grid_weights = {
            time: tuple(self.continuation_weights(self.grid, transition, q)
                        for q in range(1 + allow_alerts))
            for time, transition in model.transitions.items()
        }
        self._day_costs = None
        self._day_values = None

    def continuation_weights(
        self, beliefs: np.ndarray, transition: np.ndarray, query: int,
    ) -> np.ndarray:
        return self.likelihood_weights(beliefs, transition, self.likelihoods[query])

    def likelihood_weights(self, beliefs, transition, likelihoods):
        probabilities, predicted = observation_branches(beliefs, likelihoods, transition)
        points = predicted[:, :, :2]
        cells = self.triangles.find_simplex(points, tol=1e-10)
        if (cells < 0).any():
            raise ValueError("Predicted belief lies outside the simplex")
        transform = self.triangles.transform[cells]
        offsets = points - transform[..., 2, :]
        first_two = np.einsum("...ij,...j->...i", transform[..., :2, :], offsets)
        barycentric = np.concatenate((first_two, 1 - first_two.sum(-1, keepdims=True)), axis=-1)
        barycentric = np.maximum(0, barycentric)
        barycentric /= barycentric.sum(axis=-1, keepdims=True)
        weights = np.zeros((len(beliefs), len(self.grid)))
        np.add.at(weights, (np.arange(len(beliefs))[:, None, None], self.triangles.simplices[cells]),
                  probabilities[:, :, None] * barycentric)
        return weights

    def _backup(self, values: np.ndarray, costs: np.ndarray, hour: int) -> np.ndarray:
        weights = self.grid_weights[time_bin(hour)]
        stage = costs @ self.grid.T
        continuation = values @ weights[0].T
        no_alert = stage + continuation[:, self.next_levels, :]
        if len(values) > 1:
            continuation = values[:-1] @ weights[1].T
            with_alert = stage + self.alert_fee + continuation[:, self.next_levels, :]
            no_alert[1:] = np.minimum(no_alert[1:], with_alert)
        return no_alert.min(axis=2)

    def _continuation_values(self, costs: np.ndarray, hour: int, k: int) -> np.ndarray:
        if self.horizon >= 24 and hour == 0 and len(costs) == 24:
            if not np.array_equal(costs, self._day_costs):
                budgets = self.params.k0 + 1 if self.allow_alerts else 1
                values = np.zeros((25, budgets, self.params.n_levels, len(self.grid)))
                for t in range(23, 0, -1):
                    values[t] = self._backup(values[t + 1], costs[t], t)
                self._day_costs, self._day_values = costs.copy(), values
        if (self._day_costs is not None and len(costs) == 24 - hour
                and np.array_equal(costs, self._day_costs[hour:])):
            return self._day_values[hour + 1, :k + 1]

        values = np.zeros((k + 1, self.params.n_levels, len(self.grid)))
        for offset in range(len(costs) - 1, 0, -1):
            values = self._backup(values, costs[offset], hour + offset)
        return values

    def plan(
        self, x: int, k: int, hour: int, belief: np.ndarray, costs: np.ndarray,
    ) -> GridPlan:
        costs = self.planning_costs(x, k, hour, belief, costs)
        k = k if self.allow_alerts else 0
        values = self._continuation_values(costs, hour, k)

        # The live belief is continuous. Only the continuation is interpolated.
        transition = self.model.transitions[time_bin(hour)]
        stage = costs[0, x] @ belief
        weights = self.continuation_weights(belief[None, :], transition, 0)[0]
        no_alert = stage + values[k, self.next_levels[x]] @ weights
        best = int(no_alert.argmin())
        if k:
            weights = self.continuation_weights(belief[None, :], transition, 1)[0]
            with_alert = stage + self.alert_fee + values[k - 1, self.next_levels[x]] @ weights
            alert_best = int(with_alert.argmin())
            if with_alert[alert_best] < no_alert[best] - 1e-9:
                return GridPlan(Action(BATTERY_ACTIONS[alert_best], 1), float(with_alert[alert_best]))
        return GridPlan(Action(BATTERY_ACTIONS[best], 0), float(no_alert[best]))

    def act(self, x, k, hour, belief, costs) -> Action:
        return self.plan(x, k, hour, belief, costs).action


def evaluate_days(df, run_day, params, load_scale, seed=0):
    """Same daily reset and accounting as baseline2.evaluate; no baseline edits."""
    rng, rows = np.random.default_rng(seed), []
    for date, day in df.groupby(df.index.date):
        result = run_day(day, params.n_levels // 2, rng)
        result["date"] = date
        result["n_highdemand_hours"] = int((day["z"] == int(Regime.HIGH_DEMAND)).sum())
        rows.append(result)
    if not rows:
        raise ValueError("evaluation requires at least one complete day")
    result = pd.DataFrame(rows).set_index("date")
    for metric in ("cost", "energy_cost", "unserved"):
        result[f"{metric}_per_avg_load_unit"] = result[metric] / load_scale
    return result


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data = root / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load", type=Path, default=data / "caiso_load_2025-11_to_2026-11.csv")
    parser.add_argument("--fcst", type=Path,
                        default=data / "caiso_load_forecast_2025-11_to_2026-11_complete.csv")
    parser.add_argument("--price", type=Path,
                        default=data / "caiso_lmp_rt_5min_2025-11_to_2026-11_complete.csv")
    parser.add_argument("--price-location", choices=["average", *PRICE_LOCATIONS], default="average")
    parser.add_argument("--train-frac", type=float, default=0.75)
    parser.add_argument("--solver", choices=["grid", "pbvi", "prior", "pomcp", "despot"], default="grid")
    parser.add_argument("--regime-model", choices=["hmm", "proxy"], default="hmm")
    parser.add_argument("--hmm-restarts", type=int, default=5)
    parser.add_argument("--hmm-max-iter", type=int, default=150)
    parser.add_argument("--hmm-model-out", type=Path, help="Save fitted model parameters and diagnostics")
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--grid-resolution", type=int, default=16)
    parser.add_argument("--allow-alerts", action="store_true")
    parser.add_argument("--alert-cost", type=float, default=Params.kappa)
    parser.add_argument("--alert-error", type=float, default=Params.eps)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--planner-seed", type=int, default=0, help="Random seed for online search")
    parser.add_argument("--search-depth", type=int, default=4, help="POMCP/DESPOT search depth before rollout")
    parser.add_argument("--trajectories", type=int, default=128, help="POMCP simulations per decision")
    parser.add_argument("--scenarios", type=int, default=48, help="DESPOT scenarios per decision")
    parser.add_argument("--expansions", type=int, default=12, help="DESPOT tree expansion cap per decision")
    parser.add_argument("--max-days", type=int, help="Limit held-out replay days for a smoke run")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    days = complete_days(build_hourly(args.load, args.fcst, args.price, args.price_location))
    train, test = split_days(days, args.train_frac)
    if train.empty or test.empty:
        parser.error("train and test splits must each contain at least one complete day")
    thresholds = fit_regime_thresholds(train)
    train = train.assign(z=label_regimes(train, thresholds))
    test = test.assign(z=label_regimes(test, thresholds))
    params = Params(kappa=args.alert_cost, eps=args.alert_error)
    scale = float(train["load"].mean())
    options = (dict(restarts=args.hmm_restarts, max_iter=args.hmm_max_iter)
               if args.regime_model == "hmm" else {})
    model = RegimeModel.fit(train, args.regime_model, **options)
    if args.regime_model == "hmm":
        from regime_hmm import model_diagnostics
        diagnostics = model_diagnostics(model, test)
        print(f"HMM validation-selected initialization: {model.fit_info['selected_seed']}; "
              f"test log-likelihood/hour: {diagnostics['passive_log_likelihood_per_hour']:.5f}")
        if args.hmm_model_out is not None:
            from regime_hmm import save_model
            save_model(model, args.hmm_model_out, diagnostics)
    if args.solver == "pbvi":
        from pbvi import PBVIPlanner
        planner = PBVIPlanner(model, params, scale, args.horizon, args.grid_resolution, args.allow_alerts)
    elif args.solver == "prior":
        from information_ablation import PriorPlanner
        planner = PriorPlanner(model, params, scale, args.horizon)
    elif args.solver in ("pomcp", "despot"):
        from online_planning import DESPOTPlanner, POMCPPlanner
        planner_class, search_options = (
            (POMCPPlanner, {"trajectories": args.trajectories}) if args.solver == "pomcp"
            else (DESPOTPlanner, {"scenarios": args.scenarios, "expansions": args.expansions})
        )
        planner = planner_class(model, params, scale, args.horizon, args.allow_alerts,
                                depth=args.search_depth, seed=[args.planner_seed, 517], **search_options)
    else:
        planner = BeliefPlanner(model, params, scale, args.horizon, args.grid_resolution, args.allow_alerts)
    if args.max_days is not None:
        if args.max_days < 1:
            parser.error("--max-days must be positive")
        dates = sorted(set(test.index.date))[:args.max_days]
        test = test[np.isin(test.index.date, dates)]
    print(f"train days={len(set(train.index.date))}, test days={len(set(test.index.date))}, "
          f"horizon={args.horizon}, alerts={planner.allow_alerts}")
    result = evaluate_days(test, planner.run_day, params, scale, args.seed)
    summarize(f"{args.solver.upper()} {args.regime_model.upper()} POMDP TEST (H={args.horizon})", result)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.out)
        print(f"\nsaved per-day test results -> {args.out}")


if __name__ == "__main__":
    main()
