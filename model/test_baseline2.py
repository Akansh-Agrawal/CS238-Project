import math
import unittest
import warnings

from baseline2 import ForecastStep, MPCPolicy
from definitions import Batt, Params, Regime, State


def forecast(price: float = 100.0) -> list[ForecastStep]:
    return [
        ForecastStep(1.0, price, 1.0, (1.0, 0.0, 0.0),
                     (price, price, price), (1.0, 1.0, 1.0))
        for _ in range(6)
    ]


class MPCPolicyTest(unittest.TestCase):
    def test_plan_has_configured_horizon_and_first_action_matches(self):
        policy = MPCPolicy(horizon=6)
        plan = policy.plan(State(3, Regime.NORMAL, 12, 0), forecast())
        self.assertEqual(len(plan.actions), 6)
        self.assertEqual(policy.act(State(3, Regime.NORMAL, 12, 0), forecast()),
                         plan.actions[0])

    def test_no_alert_policy_never_buys_alerts(self):
        policy = MPCPolicy(horizon=6, allow_alerts=False)
        plan = policy.plan(State(3, Regime.NORMAL, 12, 3), forecast())
        self.assertTrue(all(action.q == 0 for action in plan.actions))

    def test_alert_policy_respects_budget(self):
        policy = MPCPolicy(horizon=6, allow_alerts=True)
        plan = policy.plan(State(3, Regime.NORMAL, 12, 1), forecast())
        self.assertLessEqual(sum(action.q for action in plan.actions), 1)

    def test_perfect_alert_accuracy_skips_impossible_reports(self):
        policy = MPCPolicy(
            horizon=2, allow_alerts=True, params=Params(eps=0.0, kappa=0.0)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            plan = policy.plan(State(3, Regime.NORMAL, 12, 3), forecast())
        self.assertTrue(math.isfinite(plan.objective))

    def test_high_price_forecast_prefers_preserving_energy_until_needed(self):
        policy = MPCPolicy(horizon=2, params=Params(lam=500.0))
        plan = policy.plan(
            State(1, Regime.NORMAL, 12, 0),
            [
                ForecastStep(1.0, 1.0, 1.0, (1.0, 0.0, 0.0),
                             (1.0, 1.0, 1.0), (1.0, 1.0, 1.0)),
                ForecastStep(1.0, 500.0, 0.9, (1.0, 0.0, 0.0),
                             (500.0, 500.0, 500.0), (0.9, 0.9, 0.9)),
            ],
        )
        self.assertEqual(plan.actions[0].u, Batt.HOLD)


if __name__ == "__main__":
    unittest.main()
