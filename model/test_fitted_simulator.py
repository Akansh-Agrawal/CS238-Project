"""Deterministic checks for the fitted simulator and its oracle."""
import unittest

import numpy as np
import pandas as pd

from definitions import Batt, Obs, Params, Regime, time_bin
from fitted_simulator import LatentOracle, simulate_days, simulation_model
from pomdp import BATTERY_ACTIONS, BeliefPlanner, RegimeModel


def fitted_model():
    samples = np.array([[-.1, 20], [.1, 100], [.2, 110]])
    transitions = {time_bin(h): np.eye(3) for h in (0, 6, 12, 18)}
    transitions[time_bin(0)] = np.array([[0, 1, 0], [0, 1, 0], [0, 0, 1]])
    return RegimeModel(
        np.array([1., 0., 0.]), transitions, np.array([0.]), np.array([]),
        np.array([[1., 0.], [0., 1.], [.5, .5]]), (samples,) * 3,
        (np.array([.5, .25, .25]),) * 3, np.array([2, 0, 1]),
        np.broadcast_to(np.array([.2, .3, .5]), (3, 2, 3)),
    )


class FittedSimulatorTest(unittest.TestCase):
    def test_sample_law_matches_filter(self):
        model = simulation_model(fitted_model())
        observed = np.zeros((3, 2, 3))
        for i, ((residual, price), label) in enumerate(zip(model.samples[0], model.sample_labels)):
            index = model.observation_index(Obs(residual, price, None))
            observed[:, index, label] += np.asarray(model.sample_weights)[:, i]
        np.testing.assert_allclose(observed, model.emissions[:, :, None] * model.proxy_given_bin)
        np.testing.assert_allclose(observed.reshape(3, -1), model.observation_likelihoods(0., 1))

    def test_midnight_reset_deterministic_transition_and_forecast_blocks(self):
        dates = pd.date_range("2025-01-01", periods=48, freq="h")
        training = pd.DataFrame(dict(fcst=np.arange(100., 148.), hour=dates.hour), index=dates)
        model = simulation_model(fitted_model())
        simulation = simulate_days(model, training, 8, 21)
        pd.testing.assert_frame_equal(simulation, simulate_days(model, training, 8, 21))
        for _, day in simulation.groupby(simulation.index.date):
            np.testing.assert_array_equal(day.hour, np.arange(24))
            np.testing.assert_array_equal(day.latent, [0] + [1] * 23)
            np.testing.assert_allclose(day.resid, (day.load - day.fcst) / day.fcst)
            np.testing.assert_allclose(day.fcst, training.loc[str(day.forecast_date.iat[0]), "fcst"])
            self.assertLess(day.resid.iloc[0], 0)
            self.assertTrue((day.resid.iloc[1:] > 0).all())

    def test_oracle_dp_values_future_charge_using_transition_from_current_hour(self):
        model = simulation_model(fitted_model())
        oracle = LatentOracle(model, Params(n_levels=2), 1.)
        costs = np.zeros((2, 2, 3, 3))
        costs[0, 0, BATTERY_ACTIONS.index(Batt.CHARGE)] = 2
        costs[1, 1, BATTERY_ACTIONS.index(Batt.DISCHARGE), 1] = -10
        actions = oracle.day_actions(costs)
        self.assertEqual(BATTERY_ACTIONS[actions[0, 0, 0]], Batt.CHARGE)
        self.assertEqual(BATTERY_ACTIONS[actions[0, 0, 2]], Batt.HOLD)
        self.assertEqual(BATTERY_ACTIONS[actions[1, 1, 1]], Batt.DISCHARGE)

    def test_oracle_uses_latent_for_action_and_proxy_for_accounting(self):
        model = simulation_model(fitted_model())
        oracle = LatentOracle(model, Params(n_levels=2), 1.)
        day = pd.DataFrame(dict(fcst=[1.], load=[1.], price=[100.],
                                hour=[0], z=[Regime.HIGH_DEMAND], latent=[0]))
        totals = oracle.run_day(day, 1, np.random.default_rng(0))
        self.assertAlmostEqual(totals["unserved"], .1 - .08 * .92)
        self.assertAlmostEqual(totals["cost"], 90 + 500 * totals["unserved"])
        self.assertEqual(totals["alerts"], 0)

    def test_grid_day_suffix_matches_uncached_plan(self):
        model = simulation_model(fitted_model())
        planner = BeliefPlanner(model, Params(), 1., 24, 4, True)
        costs = planner.stage_costs(np.linspace(.9, 1.3, 24))
        prior = np.array([.2, .5, .3])
        planner.plan(3, 3, 0, prior, costs)
        cached = planner.plan(2, 1, 4, prior, costs[4:])
        planner._day_costs = None
        uncached = planner.plan(2, 1, 4, prior, costs[4:])
        self.assertEqual(cached.action, uncached.action)
        self.assertAlmostEqual(cached.expected_cost, uncached.expected_cost)


if __name__ == "__main__":
    unittest.main()
