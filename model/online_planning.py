"""Finite-depth POMCP and regularized DESPOT for the storage POMDP."""
from __future__ import annotations

from dataclasses import dataclass, field
from time import process_time_ns

import numpy as np

from definitions import Action, time_bin
from information_ablation import prior_policy
from pomdp import BATTERY_ACTIONS, BeliefPolicy


N_ACTIONS = len(BATTERY_ACTIONS)


@dataclass(frozen=True)
class SearchPlan:
    action: Action
    objective: float
    work: int


@dataclass(frozen=True)
class Paths:
    states: np.ndarray             # time x scenario
    observations: tuple[np.ndarray, np.ndarray]
    default: np.ndarray            # time x battery level x scenario


class OnlinePlanner(BeliefPolicy):
    def __init__(self, model, params, load_scale, horizon=24, allow_alerts=True, *, depth=4, seed=0):
        super().__init__(model, params, load_scale, horizon, allow_alerts=allow_alerts)
        if depth < 1:
            raise ValueError("search depth must be positive")
        self.depth = depth
        self.rng = np.random.default_rng(seed)
        self.transition_cdf = {period: matrix.cumsum(axis=-1)[:, :-1]
                               for period, matrix in model.transitions.items()}
        self.passive_cdf = model.emissions.cumsum(axis=-1)[:, :-1]
        joint = self.likelihoods[1].reshape(*model.emissions.shape, -1)
        pooled = model.emissions.sum(axis=0)[:, None]
        report_given_bin = np.divide(joint.sum(axis=0), pooled, out=np.zeros_like(joint[0]), where=pooled > 0)
        self.informative_alerts = not np.allclose(
            joint, model.emissions[:, :, None] * report_given_bin, rtol=0., atol=1e-12,
        )
        conditional = np.divide(joint, model.emissions[:, :, None], out=np.zeros_like(joint),
                                where=model.emissions[:, :, None] > 0)
        self.report_cdf = conditional.cumsum(axis=-1)[:, :, :-1]
        self.dispatches = [np.flatnonzero((next_levels != x) | (np.arange(N_ACTIONS) == 0)).tolist()
                           for x, next_levels in enumerate(self.next_levels)]
        self.planning_ns = self.planning_calls = self.search_work = 0

    def _actions(self, x, k, t, depth):
        dispatches = self.dispatches[x]
        # At the search frontier the fixed continuation cannot use an alert.
        if k and self.informative_alerts and t + 1 < depth:
            return dispatches + [N_ACTIONS + ui for ui in dispatches]
        return dispatches

    def _paths(self, belief, hour, depth, n, costs, default_actions, conditional):
        # A row is one independently seeded scenario. All actions at that
        # scenario's hour use the same transition and potential observation.
        random = self.rng.random((n, 1 + 3 * depth))
        states = np.empty((depth + 1, n), dtype=int)
        passive = np.empty((depth, n), dtype=int)
        queried = np.empty_like(passive)
        states[0] = np.searchsorted(belief.cumsum()[:-1], random[:, 0], side="right")
        for d in range(depth):
            z = states[d]
            u = random[:, 1 + 3 * d:4 + 3 * d].T
            passive[d] = (u[0, :, None] >= self.passive_cdf[z]).sum(axis=-1)
            reported = (u[1, :, None] >= self.report_cdf[z, passive[d]]).sum(axis=-1)
            queried[d] = passive[d] * (self.report_cdf.shape[-1] + 1) + reported
            states[d + 1] = (u[2, :, None] >= self.transition_cdf[time_bin(hour + d)][z]).sum(axis=-1)

        default = np.empty((depth + 1, self.params.n_levels, n))
        default[-1] = conditional[depth][:, states[-1]]
        levels = np.arange(self.params.n_levels)
        for d in range(depth - 1, -1, -1):
            ui = default_actions[d]
            next_x = self.next_levels[levels, ui]
            default[d] = costs[d, levels, ui][:, states[d]] + default[d + 1, next_x]
        return Paths(states, (passive, queried), default)

    def plan(self, x, k, hour, belief, costs):
        costs = self.planning_costs(x, k, hour, belief, costs)
        k = k if self.allow_alerts else 0
        # Subtract the exogenous holding bill. It is the same for every policy
        # on each trajectory and would otherwise dominate sampling variance.
        costs = costs - costs[:, :1, :1, :]
        transitions = [self.model.transitions[time_bin(t)] for t in range(hour, hour + len(costs))]
        default_actions, conditional = prior_policy(costs, belief, transitions, self.next_levels)
        depth = min(self.depth, len(costs))
        if depth == 1:
            return SearchPlan(Action(BATTERY_ACTIONS[default_actions[0, x]], 0), float(conditional[0, x] @ belief), 0)
        paths = self._paths(belief, hour, depth, self.path_count, costs, default_actions, conditional)
        action, objective, work = self.search(x, k, costs, paths, default_actions)
        query, ui = divmod(action, N_ACTIONS)
        return SearchPlan(Action(BATTERY_ACTIONS[ui], query), objective, work)

    def act(self, x, k, hour, belief, costs):
        start = process_time_ns()
        plan = self.plan(x, k, hour, belief, costs)
        self.planning_ns += process_time_ns() - start
        self.planning_calls += 1
        self.search_work += plan.work
        return plan.action


@dataclass(slots=True)
class History:
    actions: list[int]
    counts: np.ndarray = field(init=False)
    values: np.ndarray = field(init=False)
    children: dict = field(default_factory=dict)
    visits: int = 0

    def __post_init__(self):
        self.counts = np.zeros(len(self.actions), dtype=int)
        self.values = np.zeros(len(self.actions))


class POMCPPlanner(OnlinePlanner):
    """Root-sampled PO-UCT with exact filtering between real actions."""

    def __init__(self, *args, trajectories=128, exploration=3., **kwargs):
        super().__init__(*args, **kwargs)
        if trajectories < 2 * N_ACTIONS or exploration <= 0:
            raise ValueError("POMCP requires at least six trajectories and positive exploration")
        self.path_count, self.exploration = trajectories, exploration

    def search(self, x, k, costs, paths, default_actions):
        depth = len(paths.states) - 1
        root = History(self._actions(x, k, 0, depth))

        def visit(node, battery, budget, t, particle):
            if node.visits < len(node.actions):
                index = node.visits
            else:
                bonus = self.exploration * np.sqrt(np.log(node.visits) / node.counts)
                index = int((node.values - bonus).argmin())
            query, ui = divmod(node.actions[index], N_ACTIONS)
            following = self.next_levels[battery, ui]
            z = paths.states[t, particle]
            value = costs[t, battery, ui, z] + query * self.alert_fee
            obs = paths.observations[query][t, particle]
            key = (index, obs)
            child = node.children.get(key)
            if child is None:
                value += paths.default[t + 1, following, particle]
                if t + 1 < depth:
                    node.children[key] = History(self._actions(following, budget - query, t + 1, depth))
            else:
                value += visit(child, following, budget - query, t + 1, particle)
            node.visits += 1
            node.counts[index] += 1
            node.values[index] += (value - node.values[index]) / node.counts[index]
            return value

        for particle in range(self.path_count):
            visit(root, x, k, 0, particle)
        chosen = int(root.values.argmin())
        return root.actions[chosen], float(root.values[chosen]), root.visits


@dataclass(slots=True)
class ScenarioNode:
    t: int
    x: int
    k: int
    scenarios: np.ndarray
    default_action: int
    default: float
    lower: float
    upper: float
    best: int = 0
    optimistic: int = 0
    branches: list = field(default_factory=list)


class DESPOTPlanner(OnlinePlanner):
    """Bound-guided search of a regularized determinized sparse belief tree."""

    def __init__(self, *args, scenarios=48, expansions=12, regularization=.005, **kwargs):
        super().__init__(*args, **kwargs)
        if scenarios < 1 or expansions < 1 or regularization < 0:
            raise ValueError("positive DESPOT scenario and expansion budgets and nonnegative regularization required")
        self.path_count, self.expansions, self.regularization = scenarios, expansions, regularization

    def search(self, x, k, costs, paths, default_actions):
        depth = len(paths.states) - 1
        # Per-scenario clairvoyance gives a lower bound on empirical cost.
        # The fixed, feasible prior policy gives an upper bound.
        hindsight = np.empty_like(paths.default)
        hindsight[-1] = paths.default[-1]
        for t in range(depth - 1, -1, -1):
            stage = costs[t][:, :, paths.states[t]]
            hindsight[t] = (stage + hindsight[t + 1, self.next_levels]).min(axis=1)

        def node(t, battery, budget, ids):
            upper = paths.default[t, battery, ids].sum() / self.path_count
            lower = hindsight[t, battery, ids].sum() / self.path_count
            action = int(default_actions[t, battery]) if t < depth else 0
            return ScenarioNode(t, battery, budget, ids, action, upper, min(lower, upper), upper, best=action)

        def expand(parent):
            t, ids = parent.t, parent.scenarios
            for action in self._actions(parent.x, parent.k, t, depth):
                q, ui = divmod(action, N_ACTIONS)
                following = self.next_levels[parent.x, ui]
                values = costs[t, parent.x, ui, paths.states[t, ids]] + q * self.alert_fee
                stage = values.sum() / self.path_count + self.regularization
                if t + 1 == depth:
                    children = [node(t + 1, following, parent.k - q, ids)]
                else:
                    obs = paths.observations[q][t, ids]
                    children = [node(t + 1, following, parent.k - q, ids[obs == signal])
                                for signal in np.unique(obs)]
                parent.branches.append((action, stage, children))

        def backup(parent):
            parent.lower = parent.upper = parent.default
            parent.best = parent.default_action
            for i, (action, stage, children) in enumerate(parent.branches):
                lower = stage + sum(child.lower for child in children)
                upper = stage + sum(child.upper for child in children)
                if lower < parent.lower:
                    parent.lower, parent.optimistic = lower, i
                if upper < parent.upper:
                    parent.upper, parent.best = upper, action

        root = node(0, x, k, np.arange(self.path_count))
        expansions = 0
        while expansions < self.expansions and root.upper - root.lower > 1e-10:
            current, ancestors = root, []
            while current.branches:
                ancestors.append(current)
                current = max(current.branches[current.optimistic][2], key=lambda child: child.upper - child.lower)
            expand(current)
            expansions += 1
            backup(current)
            for parent in reversed(ancestors):
                backup(parent)
        return root.best, float(root.upper), expansions
