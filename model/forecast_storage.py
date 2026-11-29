"""Forecast-aware HMM outcomes and grid dispatch with observed charge curtailment."""
from __future__ import annotations

import numpy as np

from definitions import Action, Batt, Obs, Regime, battery_step, time_bin
from pomdp import BATTERY_ACTIONS, BeliefPlanner, GridPlan
from regime_hmm import encode


CHARGE = BATTERY_ACTIONS.index(Batt.CHARGE)


class ForecastOutcomes:
    """Within-bin empirical outcome law matched to the HMM emissions."""

    def __init__(self, model, train, thresholds):
        self.thresholds = thresholds
        self.residual, self.price = model.samples[0].T
        if (model.sample_weights is None or model.sample_labels is None
                or not np.array_equal(self.residual, train.resid.to_numpy())):
            raise ValueError("forecast outcomes require the fitted HMM and its training rows")
        self.raw_labels = model.sample_labels
        self.ramp_labels = np.where((train.ramp > thresholds.ramp_hi) | (train.resid > thresholds.resid_ramp),
                                    Regime.RAMP, Regime.NORMAL)
        self.bins = encode(train, model.residual_edges, model.price_edges)
        self.indicators = np.eye(model.emissions.shape[1])[self.bins]
        weights = np.asarray(model.sample_weights)
        observed_mass = weights @ self.indicators
        if np.any((observed_mass == 0) & (model.emissions > 0)):
            raise ValueError("every fitted emission bin with positive mass needs a training observation")
        ratio = np.divide(model.emissions, observed_mass, out=np.zeros_like(observed_mass), where=observed_mass > 0)
        self.weights = weights * ratio[:, self.bins]

    def high_demand(self, forecasts):
        thresholds = self.thresholds
        return ((forecasts[:, None] * (1 + self.residual) > thresholds.load_hi)
                & (self.residual > thresholds.resid_hi))

    def forecast_risk(self, forecasts):
        return self.high_demand(np.asarray(forecasts)) @ self.weights.T

    def dispatch(self, forecasts, scale, params, *, forecast_aware):
        """Cost and observation/charge-outcome mass conditional on each latent state."""
        loads = forecasts[:, None] * (1 + self.residual) / scale
        labels = (np.where(self.high_demand(forecasts), Regime.HIGH_DEMAND, self.ramp_labels)
                  if forecast_aware else self.raw_labels)
        caps = np.array([params.cap_frac[regime] for regime in Regime])[labels] * loads
        charge = battery_step(0, Batt.CHARGE, params)[1]
        discharge = battery_step(params.n_levels - 1, Batt.DISCHARGE, params)[1]
        available = np.maximum(0., caps - loads) if params.load_first else caps
        succeeds = (available >= charge) & (charge > 0)
        deltas = np.array([np.zeros_like(loads), np.where(succeeds, charge, 0.), np.full_like(loads, discharge)])
        need = np.maximum(loads + deltas, 0.)
        purchases = np.minimum(need, caps)
        costs = (purchases * self.price + params.lam * (need - purchases)) @ self.weights.T

        success = np.stack([(succeeds * weights) @ self.indicators for weights in self.weights], axis=1)
        fail = np.stack([(~succeeds * weights) @ self.indicators for weights in self.weights], axis=1)
        return costs.transpose(1, 0, 2), np.stack((fail, success), axis=1)


def refill_cost(params, price, level, start_level):
    """Normalized cost to replace the energy used from the starting inventory."""
    return np.maximum(start_level - level, 0) * params.batt_step_mwh / params.eta * price


class ForecastGridPlanner(BeliefPlanner):
    """Passive grid planning with forecast-specific costs and stochastic charge success."""

    supports_charge_curtailment = True

    def __init__(self, model, params, scale, outcomes, *, forecast_aware=False, refill_price=0.):
        super().__init__(model, params, scale, 24, 16, False)
        self.outcomes, self.forecast_aware, self.refill_price = outcomes, forecast_aware, refill_price
        self.out_of_support = 0

    def stage_costs(self, forecasts):
        stage, self.charge_likelihoods = self.outcomes.dispatch(
            forecasts * self.load_scale, self.load_scale, self.params, forecast_aware=self.forecast_aware,
        )
        return stage[:, self.effective_actions, :]

    def _future_cost(self, values, hour, beliefs, on_grid):
        transition = self.model.transitions[time_bin(hour)]
        passive = (self.grid_weights[time_bin(hour)][0] if on_grid
                   else self.continuation_weights(beliefs, transition, 0))
        continuation = (values @ passive.T)[self.next_levels]
        fail, success = self.charge_likelihoods[hour]
        if fail.any():
            failed = self.likelihood_weights(beliefs, transition, fail)
            succeeded = self.likelihood_weights(beliefs, transition, success)
            continuation[:-1, CHARGE] = values[:-1] @ failed.T + values[1:] @ succeeded.T
        return continuation

    def _prepare_day(self, forecasts, start_level):
        costs = self.stage_costs(forecasts)
        values = np.empty((25, self.params.n_levels, len(self.grid)))
        terminal = refill_cost(self.params, self.refill_price, np.arange(self.params.n_levels), start_level)
        values[24] = terminal[:, None]
        for hour in range(23, 0, -1):
            candidates = costs[hour] @ self.grid.T + self._future_cost(values[hour + 1], hour, self.grid, True)
            values[hour] = candidates.min(axis=1)
        self.day_values = values
        return costs

    def plan(self, x, k, hour, belief, costs):
        continuation = self._future_cost(self.day_values[hour + 1], hour, belief[None, :], False)
        costs = costs[0, x] @ belief + continuation[x, :, 0]
        choice = int(costs.argmin())
        return GridPlan(Action(BATTERY_ACTIONS[choice], 0), float(costs[choice]))

    def observe_dispatch(self, belief, row, level, action, next_level, report):
        if action.u == Batt.CHARGE and level < self.params.n_levels - 1:
            column = self.model.observation_index(Obs(row.resid, row.price, None))
            likelihood = self.charge_likelihoods[row.hour, int(next_level > level), :, column]
            posterior = belief * likelihood
            if posterior.sum() > 0:
                return (posterior / posterior.sum()) @ self.model.transitions[time_bin(row.hour)]
            # A measured outcome outside the empirical bin support still supplies its passive bin.
            self.out_of_support += 1
        return super().observe_dispatch(belief, row, level, action, next_level, report)

    def run_day(self, day, x, rng, *, trace=None):
        if not np.array_equal(day.hour, np.arange(24)):
            raise ValueError("forecast grid needs a full 24-hour day")
        costs = self._prepare_day(day.fcst.to_numpy() / self.load_scale, x)
        self.out_of_support = 0
        return super().run_day(day, x, rng, trace=trace, costs=costs)
