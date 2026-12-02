"""Finite-horizon point-based value iteration with cost alpha-vectors.

For each fully observed (SoC, query budget, hour), retain a set Gamma of
three-component conditional-plan costs: V(b) = min_alpha b @ alpha.
Back up one best plan at each selected belief; remove exact duplicate plans.
The default belief set is the same fixed simplex lattice used by the grid
planner. This is fixed-point-set PBVI, not interpolated grid value iteration
or the adaptive belief-expansion variant of PBVI.

Observations describe z_t BEFORE its transition. Consequently the projection
of a continuation vector is L_q(z, o) * sum_z' T_t(z, z') alpha(z').
All forecasts, costs, filtering and replay are shared with the grid planner.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from definitions import Action, Params, time_bin
from pomdp import BATTERY_ACTIONS, BeliefPolicy, RegimeModel


@dataclass(frozen=True)
class PBVIPlan:
    action: Action
    expected_cost: float  # normalized cost, including the approximate continuation


class PBVIPlanner(BeliefPolicy):
    def __init__(
        self, model: RegimeModel, params: Params, load_scale: float,
        horizon: int = 6, grid_resolution: int = 16, allow_alerts: bool = False,
        belief_points: np.ndarray | None = None,
    ):
        super().__init__(model, params, load_scale, horizon, grid_resolution, allow_alerts)
        if belief_points is None:
            belief_points = np.array([
                (i, j, grid_resolution - i - j)
                for i in range(grid_resolution + 1)
                for j in range(grid_resolution - i + 1)
            ]) / grid_resolution
        self.points = np.asarray(belief_points, dtype=float)
        if (self.points.ndim != 2 or self.points.shape[1] != 3
                or not len(self.points) or not np.isfinite(self.points).all()
                or (self.points < 0).any()
                or not np.allclose(self.points.sum(axis=1), 1)):
            raise ValueError("belief_points must be a nonempty array of probability vectors")
        self.max_budget = params.k0 if allow_alerts else 0
        self._cache: dict[tuple[int, bytes], list[list[np.ndarray]]] = {}
        self._forecast: np.ndarray | None = None

    def _continuation(
        self, points: np.ndarray, vectors: np.ndarray, hour: int, query: int,
    ) -> np.ndarray:
        """One observation-contingent continuation alpha-vector per belief."""
        transition = self.model.transitions[time_bin(hour)]
        # [observation, continuation plan, current regime].
        projected = self.likelihoods[query].T[:, None, :] * (vectors @ transition.T)
        scores = np.einsum("bz,onz->bon", points, projected)
        choices = scores.argmin(axis=-1)
        return projected[np.arange(len(projected))[None, :], choices].sum(axis=1)

    def _backup(
        self, future: list[list[np.ndarray]], costs: np.ndarray, hour: int,
    ) -> list[list[np.ndarray]]:
        # Continuation depends on the resulting SoC, not on which action reached it.
        continuations = {
            (k, x, q): self._continuation(self.points, future[k - q][x], hour, q)
            for k in range(self.max_budget + 1)
            for x in range(self.params.n_levels)
            for q in range(1 + int(k > 0))
        }
        result = []
        for k in range(self.max_budget + 1):
            levels = []
            for x in range(self.params.n_levels):
                candidates = np.array([
                    costs[x, ui] + q * self.alert_fee + continuations[k, xn, q]
                    for q in range(1 + int(k > 0))
                    for ui, xn in enumerate(self.next_levels[x])
                ])
                scores = np.einsum("abz,bz->ab", candidates, self.points)
                best = scores.argmin(axis=0)
                chosen = candidates[best, np.arange(len(self.points))]
                levels.append(np.unique(chosen, axis=0))
            result.append(levels)
        return result

    def plan(self, x: int, k: int, hour: int, belief: np.ndarray,
             costs: np.ndarray) -> PBVIPlan:
        costs = self.planning_costs(x, k, hour, belief, costs)
        k = k if self.allow_alerts else 0
        future = [[np.zeros((1, 3)) for _ in range(self.params.n_levels)]
                  for _ in range(self.max_budget + 1)]
        for offset in range(len(costs) - 1, 0, -1):
            # Reuse full-day suffixes across replanning decisions. The key contains
            # every remaining stage cost, so a different forecast cannot reuse it.
            key = (hour + offset, costs[offset:].tobytes())
            if key not in self._cache:
                self._cache[key] = self._backup(future, costs[offset], hour + offset)
            future = self._cache[key]

        best_value, best_action = np.inf, None
        for q in range(1 + int(k > 0)):
            for ui, (u, xn) in enumerate(zip(BATTERY_ACTIONS, self.next_levels[x])):
                alpha = (costs[0, x, ui] + q * self.alert_fee
                         + self._continuation(belief[None, :], future[k - q][xn], hour, q)[0])
                value = float(belief @ alpha)
                if value < best_value - 1e-9:
                    best_value, best_action = value, Action(u, q)
        return PBVIPlan(best_action, best_value)

    def act(self, x: int, k: int, hour: int, belief: np.ndarray,
            costs: np.ndarray) -> Action:
        return self.plan(x, k, hour, belief, costs).action

    def run_day(self, day, x, rng, *, trace=None):
        forecast = day.fcst.to_numpy()
        if not np.array_equal(forecast, self._forecast):
            self._cache.clear()
            self._forecast = forecast.copy()
        return super().run_day(day, x, rng, trace=trace)
