"""Matched prior-only and delayed latent-alert variants of the HMM model."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from definitions import Action, Regime, time_bin
from pomdp import BATTERY_ACTIONS, BeliefPlanner, BeliefPolicy, GridPlan


def prior_policy(costs, belief, transitions, next_levels):
    """Open-loop information with feedback on the observed battery level.

    Choose actions using time-indexed predictive beliefs. Also return each
    chosen policy's conditional tail cost for every possible latent state.
    """
    priors = [belief]
    for transition in transitions[:-1]:
        priors.append(priors[-1] @ transition)
    n_hours, n_levels = costs.shape[:2]
    levels = np.arange(n_levels)
    actions = np.empty((n_hours, n_levels), dtype=int)
    conditional = np.zeros((n_hours + 1, n_levels, len(Regime)))
    for t in range(n_hours - 1, -1, -1):
        expected = costs[t] @ priors[t] + (conditional[t + 1] @ (priors[t] @ transitions[t]))[next_levels]
        chosen = actions[t] = expected.argmin(axis=1)
        conditional[t] = costs[t, levels, chosen] + conditional[t + 1, next_levels[levels, chosen]] @ transitions[t].T
    return actions, conditional


class PriorPlanner(BeliefPolicy):
    def update(self, belief, hour, obs):
        return belief @ self.model.transitions[time_bin(hour)]

    def plan(self, x, k, hour, belief, costs):
        costs = self.planning_costs(x, k, hour, belief, costs)
        transitions = [self.model.transitions[time_bin(t)] for t in range(hour, hour + len(costs))]
        actions, conditional = prior_policy(costs, belief, transitions, self.next_levels)
        return GridPlan(Action(BATTERY_ACTIONS[actions[0, x]], 0), float(conditional[0, x] @ belief))

    def act(self, x, k, hour, belief, costs):
        return self.plan(x, k, hour, belief, costs).action


class DelayedLatentPlanner(BeliefPlanner):
    """Simulation-only planner whose alert reveals the hour's latent state."""

    def __init__(self, model, params, load_scale, horizon=24, grid_resolution=16):
        labels = np.broadcast_to(np.eye(len(Regime))[:, None, :], (*model.emissions.shape, len(Regime)))
        super().__init__(replace(model, proxy_given_bin=labels), params, load_scale,
                         horizon, grid_resolution, allow_alerts=True)

    def alert_truth(self, row):
        return int(row.latent)


class ReconstructedProxyPlanner(BeliefPlanner):
    """Replay control that decodes the proxy from the free post-dispatch feed."""

    def __init__(self, model, params, scale, thresholds, horizon=24):
        self.thresholds = thresholds
        super().__init__(model, replace(params, eps=0., k0=0), scale, horizon, allow_alerts=False)

    def continuation_weights(self, beliefs, transition, query):
        # Planning assumes every future raw observation supplies the proxy.
        return super().continuation_weights(beliefs, transition, 1)

    def passive_report(self, row):
        thresholds = self.thresholds
        load = row.fcst * (1 + row.resid)
        if load > thresholds.load_hi and row.resid > thresholds.resid_hi:
            return int(Regime.HIGH_DEMAND)
        if row.ramp > thresholds.ramp_hi or row.resid > thresholds.resid_ramp:
            return int(Regime.RAMP)
        return int(Regime.NORMAL)
