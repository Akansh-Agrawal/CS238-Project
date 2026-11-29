"""Finite-horizon, reachable-belief SARSOP adaptation for the project POMDP.

The classic discounted infinite-horizon SARSOP setup does not match the
project's daily finite horizon. This adaptation uses a fully-observed QMDP
lower bound and a no-alert/hold policy upper bound to prioritize reachable
beliefs, then performs PBVI alpha-vector backups on those beliefs.
"""
from __future__ import annotations

from heapq import heappop, heappush
from itertools import count

import numpy as np

from definitions import Action, Batt, Params, time_bin
from pbvi import PBVIPlanner
from pomdp import BATTERY_ACTIONS, RegimeModel, observation_branches


class SARSOPPlanner(PBVIPlanner):
    """Finite-horizon SARSOP-style planner with adaptive reachable beliefs.

    The value bounds guide which observation branches are expanded. This is a
    finite-horizon adaptation, not the canonical discounted infinite-horizon
    SARSOP algorithm or a certified convergence-gap implementation.
    """

    def __init__(
        self,
        model: RegimeModel,
        params: Params,
        load_scale: float,
        horizon: int = 6,
        grid_resolution: int = 16,
        allow_alerts: bool = False,
        max_beliefs: int = 32,
        max_expansions: int | None = None,
    ):
        if max_beliefs < 1:
            raise ValueError("max_beliefs must be positive")
        if max_expansions is not None and max_expansions < 1:
            raise ValueError("max_expansions must be positive")
        self.max_beliefs = max_beliefs
        self.max_expansions = max_expansions or max_beliefs * 8
        super().__init__(
            model, params, load_scale, horizon, grid_resolution, allow_alerts,
            belief_points=np.asarray(model.initial_belief, dtype=float)[None, :],
        )

    def _value_bounds(self, costs: np.ndarray, hour: int) -> tuple[np.ndarray, np.ndarray]:
        """Return QMDP lower and feasible hold-policy upper cost bounds."""
        horizon = len(costs)
        lower = np.zeros((horizon + 1, self.params.n_levels, 3))
        upper = np.zeros_like(lower)
        hold = BATTERY_ACTIONS.index(Batt.HOLD)
        for t in range(horizon - 1, -1, -1):
            transition = self.model.transitions[time_bin(hour + t)]
            for x in range(self.params.n_levels):
                candidates = []
                for ui, xn in enumerate(self.next_levels[x]):
                    candidates.append(
                        costs[t, x, ui] + transition @ lower[t + 1, xn]
                    )
                lower[t, x] = np.min(candidates, axis=0)
                upper[t, x] = costs[t, x, hold] + transition @ upper[t + 1, x]
        return lower, upper

    def _optimistic_action(
        self,
        t: int,
        x: int,
        k: int,
        belief: np.ndarray,
        costs: np.ndarray,
        lower: np.ndarray,
        hour: int,
    ) -> Action:
        """Choose a one-step query/control using an optimistic QMDP tail."""
        transition = self.model.transitions[time_bin(hour + t)]
        next_transition = (
            self.model.transitions[time_bin(hour + t + 1)]
            if t + 1 < len(costs) else None
        )
        best_value, best_action = np.inf, Action(Batt.HOLD, 0)
        for q in (0, 1):
            if q and (not self.allow_alerts or k == 0 or t + 1 >= len(costs)):
                continue
            probabilities, predicted = observation_branches(
                belief[None, :], self.likelihoods[q], transition
            )
            for ui, (action, xn) in enumerate(zip(BATTERY_ACTIONS, self.next_levels[x])):
                value = float(belief @ costs[t, x, ui]) + q * self.alert_fee
                if t + 1 < len(costs):
                    expected_future = 0.0
                    for observation, probability in enumerate(probabilities[0]):
                        if probability <= 0:
                            continue
                        next_belief = predicted[0, observation]
                        best_next = np.inf
                        for next_ui, next_x in enumerate(self.next_levels[xn]):
                            continuation = (
                                next_transition @ lower[t + 2, next_x]
                                if t + 2 < len(lower) else 0.0
                            )
                            candidate = float(
                                next_belief @ (costs[t + 1, xn, next_ui] + continuation)
                            )
                            best_next = min(best_next, candidate)
                        expected_future += probability * best_next
                    value += expected_future
                if value < best_value - 1e-12:
                    best_value = value
                    best_action = Action(action, q)
        return best_action

    def reachable_beliefs(
        self,
        x: int,
        k: int,
        hour: int,
        belief: np.ndarray,
        costs: np.ndarray,
    ) -> np.ndarray:
        """Expand high-probability, high-bound-gap beliefs from the live root."""
        lower, upper = self._value_bounds(costs, hour)
        root = np.asarray(belief, dtype=float)
        point_key = lambda value: tuple(np.round(value, 10))
        points = [root.copy()]
        point_keys = {point_key(root)}
        expanded = set()
        sequence = count()

        def gap(t: int, level: int, current: np.ndarray) -> float:
            return max(0.0, float(current @ (upper[t, level] - lower[t, level])))

        queue = [(-gap(0, x, root), next(sequence), 0, x, k, root, 1.0)]
        expansions = 0
        while queue and len(points) < self.max_beliefs and expansions < self.max_expansions:
            _, _, t, level, budget, current, reach_probability = heappop(queue)
            node_key = (t, level, budget, point_key(current))
            if node_key in expanded:
                continue
            expanded.add(node_key)
            current_key = point_key(current)
            if current_key not in point_keys:
                points.append(current.copy())
                point_keys.add(current_key)
                if len(points) >= self.max_beliefs:
                    break
            expansions += 1
            if t + 1 >= len(costs):
                continue

            action = self._optimistic_action(
                t, level, budget, current, costs, lower, hour
            )
            ui = BATTERY_ACTIONS.index(action.u)
            next_level = int(self.next_levels[level, ui])
            next_budget = budget - action.q
            transition = self.model.transitions[time_bin(hour + t)]
            probabilities, predicted = observation_branches(
                current[None, :], self.likelihoods[action.q], transition
            )
            for observation, probability in enumerate(probabilities[0]):
                if probability <= 0:
                    continue
                next_belief = predicted[0, observation]
                next_t = t + 1
                priority = (
                    reach_probability * probability
                    * gap(next_t, next_level, next_belief)
                )
                if priority <= 0:
                    continue
                heappush(
                    queue,
                    (-priority, next(sequence), next_t, next_level, next_budget,
                     next_belief, reach_probability * probability),
                )
        return np.asarray(points)

    def plan(
        self, x: int, k: int, hour: int, belief: np.ndarray, costs: np.ndarray,
    ):
        costs = self.planning_costs(x, k, hour, belief, costs)
        self.points = self.reachable_beliefs(x, k, hour, belief, costs)
        self._cache.clear()
        return super().plan(x, k, hour, belief, costs)
