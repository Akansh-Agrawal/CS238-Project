"""Checks for information timing and online finite-horizon searches."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from definitions import Action, Batt, Obs, Params, time_bin
from information_ablation import DelayedLatentPlanner, PriorPlanner
from online_planning import DESPOTPlanner, POMCPPlanner
from pomdp import BeliefPlanner
from test_fitted_simulator import fitted_model


def information_problem():
    """A delayed signal enables different dispatches at the second hour."""
    model = replace(fitted_model(), initial_belief=np.array([.5, .5, 0.]),
                    emissions=np.full((3, 2), .5),
                    transitions={time_bin(h): np.eye(3) for h in (0, 6, 12, 18)},
                    proxy_given_bin=np.broadcast_to(np.eye(3)[:, None, :], (3, 2, 3)))
    params = Params(n_levels=3, k0=1, kappa=0., eps=0.)
    costs = np.zeros((2, 3, 3, 3))
    costs[0, :, 1:] = 100.
    costs[1, :, 1] = [-10., 20., 20.]
    costs[1, :, 2] = [20., -10., 20.]
    return model, params, costs


class OnlinePlannerTest(unittest.TestCase):
    def test_prior_filters_time_only_and_solves_with_no_observations(self):
        model, params, costs = information_problem()
        prior = PriorPlanner(model, params, 1., 24)
        belief = model.initial_belief
        np.testing.assert_allclose(prior.update(belief, 0, Obs(.1, 100., 1)), belief)
        plan = prior.plan(1, 1, 0, belief, costs)
        self.assertEqual(plan.action, Action(Batt.HOLD, 0))
        self.assertAlmostEqual(plan.expected_cost, 0.)

    def test_delayed_latent_signal_changes_only_future_dispatch(self):
        model, params, costs = information_problem()
        ordinary_model = replace(model, proxy_given_bin=np.full((3, 2, 3), 1 / 3))
        proxy = BeliefPlanner(ordinary_model, params, 1., 24, allow_alerts=True)
        latent = DelayedLatentPlanner(ordinary_model, params, 1.)
        self.assertEqual(proxy.act(1, 1, 0, model.initial_belief, costs), Action(Batt.HOLD, 0))
        self.assertEqual(latent.act(1, 1, 0, model.initial_belief, costs), Action(Batt.HOLD, 1))
        self.assertEqual(latent.alert_truth(SimpleNamespace(latent=1, z=2)), 1)
        posterior = latent.update(model.initial_belief, 0, Obs(.1, 100., 1))
        np.testing.assert_allclose(posterior, [0, 1, 0])
        self.assertEqual(latent.act(1, 0, 1, posterior, costs[1:]), Action(Batt.DISCHARGE, 0))

    def test_despot_uses_fixed_scenarios_and_pays_for_informative_branch(self):
        model, params, costs = information_problem()
        planner = DESPOTPlanner(model, params, 1., scenarios=128, expansions=256, seed=12)
        result = planner.plan(1, 1, 0, model.initial_belief, costs)
        self.assertEqual(result.action, Action(Batt.HOLD, 1))
        self.assertGreater(result.work, 1)
        self.assertLessEqual(result.work, 256)
        penalized = DESPOTPlanner(model, params, 1., scenarios=128, expansions=256,
                                  seed=12, regularization=1000.)
        self.assertEqual(penalized.plan(1, 1, 0, model.initial_belief, costs).action, Action(Batt.HOLD, 0))

    def test_pomcp_reproducible_and_respects_query_limits(self):
        model, params, costs = information_problem()
        planner = POMCPPlanner(model, params, 1., trajectories=512, seed=12)
        same = POMCPPlanner(model, params, 1., trajectories=512, seed=12)
        result = planner.plan(1, 1, 0, model.initial_belief, costs)
        self.assertEqual(result, same.plan(1, 1, 0, model.initial_belief, costs))
        self.assertEqual(result.work, 512)
        self.assertEqual(result.action, Action(Batt.HOLD, 1))
        for cls in (POMCPPlanner, DESPOTPlanner):
            controller = cls(model, params, 1., seed=12)
            self.assertEqual(controller.plan(1, 0, 0, model.initial_belief, costs).action.q, 0)
            self.assertEqual(controller.plan(1, 1, 23, model.initial_belief, costs[1:]).action.q, 0)


if __name__ == "__main__":
    unittest.main()
