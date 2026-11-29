"""Simulate independent 24-hour episodes from a training-fitted HMM."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from definitions import Action, Regime, State, reward, time_bin
from pomdp import BATTERY_ACTIONS, BeliefPolicy, RegimeModel


def simulation_model(model: RegimeModel) -> RegimeModel:
    """Match reward samples to the fitted passive-bin and proxy-label law.

    Keep residuals and prices paired. Within each bin and label, use empirical
    pairs weighted by the latent state's training responsibilities. A smoothed
    label with no pairs in its bin borrows the bin's pairs and keeps its label.
    """
    if (model.sample_weights is None or model.sample_labels is None
            or model.proxy_given_bin is None):
        raise ValueError("simulation requires a fitted HMM with weighted training samples")

    raw = model.samples[0]
    labels = model.sample_labels
    weights = np.asarray(model.sample_weights)
    bins = (np.searchsorted(model.residual_edges, raw[:, 0]) * (len(model.price_edges) + 1)
            + np.searchsorted(model.price_edges, raw[:, 1]))
    joint = model.emissions[:, :, None] * model.proxy_given_bin
    pairs, proxy_labels, probabilities = [], [], []
    for bin_id in range(model.emissions.shape[1]):
        in_bin = np.flatnonzero(bins == bin_id)
        if not len(in_bin) and joint[:, bin_id].any():
            raise ValueError(f"passive bin {bin_id} has probability but no observed pairs")
        for label in Regime:
            mass = joint[:, bin_id, label]
            if not mass.any():
                continue
            matching = in_bin[labels[in_bin] == label]
            pool = matching if len(matching) else in_bin
            conditional = weights[:, pool].copy()
            conditional[conditional.sum(axis=1) == 0] = 1
            conditional /= conditional.sum(axis=1, keepdims=True)
            pairs.append(raw[pool])
            proxy_labels.append(np.full(len(pool), label, dtype=int))
            probabilities.append(mass[:, None] * conditional)

    samples = np.concatenate(pairs)
    return replace(model, samples=(samples,) * len(Regime),
                   sample_labels=np.concatenate(proxy_labels),
                   sample_weights=tuple(np.concatenate(probabilities, axis=1)))


def simulate_days(model: RegimeModel, training: pd.DataFrame, n_days: int, seed: int) -> pd.DataFrame:
    """Draw training forecast profiles and independent state/emission trajectories."""
    if n_days < 1 or model.sample_labels is None or model.sample_weights is None:
        raise ValueError("provide a simulation model and a positive number of days")
    forecasts = training.assign(date=training.index.date).pivot(index="date", columns="hour", values="fcst")
    if (forecasts.empty or not np.array_equal(forecasts.columns, np.arange(24))
            or not np.isfinite(forecasts.to_numpy()).all() or (forecasts <= 0).any().any()):
        raise ValueError("training forecasts must be positive, finite and complete")

    rng = np.random.default_rng(seed)
    profile_ids = rng.integers(len(forecasts), size=n_days)
    fcst = forecasts.to_numpy()[profile_ids]
    latent = np.empty((n_days, 24), dtype=int)
    latent[:, 0] = rng.choice(len(Regime), size=n_days, p=model.initial_belief)
    for hour in range(23):
        transition = model.transitions[time_bin(hour)]
        for state in Regime:
            mask = latent[:, hour] == state
            latent[mask, hour + 1] = rng.choice(len(Regime), size=mask.sum(), p=transition[state])

    pairs = np.empty_like(latent)
    for state in Regime:
        mask = latent == state
        weights = model.sample_weights[state]
        pairs[mask] = rng.choice(len(weights), size=mask.sum(), p=weights)
    residual, price = model.samples[0][pairs.ravel()].T
    return pd.DataFrame({
        "fcst": fcst.ravel(), "load": fcst.ravel() * (1 + residual),
        "resid": residual, "price": price, "z": model.sample_labels[pairs.ravel()],
        "hour": np.tile(np.arange(24), n_days), "latent": latent.ravel(),
        "forecast_date": np.repeat(forecasts.index.to_numpy()[profile_ids], 24),
    }, index=pd.date_range("2000-01-01", periods=n_days * 24, freq="h", name="simulation_time"))


class LatentOracle(BeliefPolicy):
    """Optimal 24-hour DP given current latent state and the day's forecasts."""

    def day_actions(self, costs: np.ndarray) -> np.ndarray:
        values = np.zeros((self.params.n_levels, len(Regime)))
        actions = np.empty_like(costs[:, :, 0, :], dtype=int)
        for hour in range(len(costs) - 1, -1, -1):
            transition = self.model.transitions[time_bin(hour)]
            candidates = costs[hour] + values[self.next_levels] @ transition.T
            actions[hour] = candidates.argmin(axis=1)
            values = candidates.min(axis=1)
        return actions

    def run_day(self, day: pd.DataFrame, x: int, rng: np.random.Generator) -> dict[str, float]:
        p, scale = self.params, self.load_scale
        actions = self.day_actions(self.stage_costs(day.fcst.to_numpy() / scale))
        totals = dict(cost=0.0, energy_cost=0.0, unserved=0.0, alerts=0)
        for row in day.itertuples():
            action = Action(BATTERY_ACTIONS[actions[row.hour, x, row.latent]], 0)
            rew, info = reward(State(x, Regime(row.z), row.hour, 0), action,
                               row.load / scale, row.price, p, scale)
            totals["cost"] -= rew
            totals["energy_cost"] += row.price * info["m"] * scale
            totals["unserved"] += info["U"] * scale
            x = info["x_next"]
        return totals
