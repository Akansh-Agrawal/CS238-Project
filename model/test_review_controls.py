"""Regression checks for the corrected information and battery experiments."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from baseline2 import ForecastStep, MPCPolicy
from definitions import Action, Batt, Params, Regime, RegimeThresholds, State, reward
from forecast_storage import CHARGE, ForecastOutcomes, refill_cost
from information_ablation import ReconstructedProxyPlanner
from online_planning import DESPOTPlanner, POMCPPlanner
from review_experiments import exact_two_hour_values
from test_fitted_simulator import fitted_model
from test_online_planning import information_problem


class ReviewControlsTest(unittest.TestCase):
    def test_uniform_reports_are_pruned_in_both_online_searches(self):
        model, params, costs = information_problem()
        params = replace(params, eps=2 / 3, kappa=.01)
        for cls in (POMCPPlanner, DESPOTPlanner):
            policy = cls(model, params, 1., seed=52)
            self.assertFalse(policy.informative_alerts)
            self.assertEqual(policy.plan(1, 1, 0, model.initial_belief, costs).action.q, 0)

    def test_exact_root_prices_delayed_information(self):
        model, params, costs = information_problem()
        planner = POMCPPlanner(model, params, 1., depth=2)
        values = exact_two_hour_values(planner, 1, 1, 0, model.initial_belief, costs)
        self.assertAlmostEqual(values[(Batt.HOLD, 0)], 0.)
        self.assertAlmostEqual(values[(Batt.HOLD, 1)], -10.)

    def test_mpc_conditions_only_two_hours_after_a_report(self):
        probabilities, prices, caps = (1 / 3,) * 3, (10., 20., 30.), (1.,) * 3
        forecast = [ForecastStep(1., 20., 1., probabilities, prices, caps)] * 3
        planner = MPCPolicy(3, False, Params(n_levels=1, k0=0, eps=0.))
        planner.observe_alert(Regime.HIGH_DEMAND)
        state = State(0, Regime.NORMAL, 0, 0)
        self.assertAlmostEqual(planner.plan(state, forecast).objective, -80.)
        planner.observe_alert(None)
        self.assertAlmostEqual(planner.plan(state, forecast).objective, -70.)
        planner.observe_alert(None)
        self.assertAlmostEqual(planner.plan(state, forecast).objective, -60.)

    def test_load_first_books_no_charge_when_native_load_is_unserved(self):
        state = State(1, Regime.HIGH_DEMAND, 0, 0)
        charge = Action(Batt.CHARGE, 0)
        _, priority = reward(state, charge, 1., 50., Params())
        params = Params(load_first=True)
        _, curtailed = reward(state, charge, 1., 50., params)
        self.assertEqual(priority["x_next"], 2)
        self.assertEqual(curtailed["x_next"], 1)
        self.assertAlmostEqual(curtailed["U"], .1)
        self.assertAlmostEqual(curtailed["m"], .9)
        self.assertAlmostEqual(refill_cost(params, 50., 1, 3), 50. * .16 / params.eta)

    def test_forecast_threshold_changes_both_costs_and_charge_outcome_mass(self):
        model = fitted_model()
        residuals, prices = model.samples[0].T
        train = pd.DataFrame(dict(resid=residuals, price=prices, ramp=np.zeros(len(prices))))
        thresholds = RegimeThresholds(.1, .09, .08, 1.2)
        outcomes = ForecastOutcomes(model, train, thresholds)
        forecasts = np.array([.9, 1.2])
        risks = outcomes.forecast_risk(forecasts)
        np.testing.assert_allclose(risks[:, 1], [0., 1.])
        costs, joint = outcomes.dispatch(forecasts, 1., Params(load_first=True), forecast_aware=True)
        np.testing.assert_allclose(joint.sum(axis=1), np.broadcast_to(model.emissions, (2, *model.emissions.shape)))
        self.assertGreater(costs[0, CHARGE, 1], costs[0, 0, 1])
        self.assertEqual(costs[1, CHARGE, 1], costs[1, 0, 1])
        self.assertAlmostEqual(joint[1, 0, 1].sum(), 1.)

    def test_free_proxy_reconstruction_uses_raw_forecast_residual_and_ramp(self):
        model = fitted_model()
        planner = ReconstructedProxyPlanner(model, Params(), 1., RegimeThresholds(.1, .09, .08, 1.2))
        row = SimpleNamespace(fcst=1.2, resid=.1, ramp=0., z=Regime.NORMAL)
        self.assertEqual(planner.passive_report(row), Regime.HIGH_DEMAND)
        self.assertEqual(planner.params.k0, 0)
        self.assertFalse(planner.allow_alerts)


if __name__ == "__main__":
    unittest.main()
