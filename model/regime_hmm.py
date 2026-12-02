"""Three-state categorical HMM with four time-of-day transition matrices.

Baum-Welch learns hidden states from passive residual/price bins. Complete
days are independent sequences. Initialization is selected on a chronological
validation subset of training days, then refitted on all training days.

Replay shortage labels and paid alerts retain the original benchmark meaning.
Soft training responsibilities calibrate P(proxy | hidden, passive bin) and
weight original-reward samples; latent state IDs never set the purchase cap.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from definitions import fit_regime_thresholds, fit_transitions, label_regimes, time_bin

TIME_BINS = tuple(time_bin(h) for h in (0, 6, 12, 18))


@dataclass(frozen=True)
class HMMParameters:
    initial: np.ndarray
    transitions: np.ndarray  # four x current x next
    emissions: np.ndarray   # hidden x passive bin


def normalize(array, axis=-1):
    array = np.asarray(array, dtype=float)
    return array / array.sum(axis=axis, keepdims=True)


def forward_backward(observations, groups, parameters, *, posterior=True):
    """Scaled forward/backward, vectorized across independent equal-length sequences.

    groups[n,t] selects the transition out of hour t. No transition connects
    the end of one sequence to the beginning of another.
    """
    observations, groups = np.asarray(observations, int), np.asarray(groups, int)
    if observations.ndim != 2 or groups.shape != observations.shape or observations.size == 0:
        raise ValueError("observations and transition groups need equal nonempty (days,hours) shapes")
    pi, transitions, emissions = parameters.initial, parameters.transitions, parameters.emissions
    if (observations < 0).any() or (observations >= emissions.shape[1]).any():
        raise ValueError("observation index outside emission alphabet")
    if (groups < 0).any() or (groups >= len(transitions)).any():
        raise ValueError("transition group out of range")
    likelihood = emissions[:, observations].transpose(1, 2, 0)
    n, length = observations.shape
    alpha, scales = np.empty((n, length, len(pi))), np.empty((n, length))
    alpha[:, 0] = pi * likelihood[:, 0]
    scales[:, 0] = alpha[:, 0].sum(axis=-1)
    if (scales[:, 0] <= 0).any():
        raise ValueError("zero-probability observation sequence")
    alpha[:, 0] /= scales[:, 0, None]
    for t in range(1, length):
        alpha[:, t] = np.einsum("ni,nij->nj", alpha[:, t - 1], transitions[groups[:, t - 1]])
        alpha[:, t] *= likelihood[:, t]
        scales[:, t] = alpha[:, t].sum(axis=-1)
        if (scales[:, t] <= 0).any():
            raise ValueError("zero-probability observation sequence")
        alpha[:, t] /= scales[:, t, None]
    log_likelihood = np.log(scales).sum(axis=1)
    if not posterior:
        return log_likelihood
    beta = np.ones_like(alpha)
    transition_counts = np.zeros_like(transitions)
    for t in range(length - 2, -1, -1):
        step = transitions[groups[:, t]]
        following = likelihood[:, t + 1] * beta[:, t + 1]
        beta[:, t] = np.einsum("nij,nj->ni", step, following) / scales[:, t + 1, None]
        xi = alpha[:, t, :, None] * step * following[:, None, :] / scales[:, t + 1, None, None]
        np.add.at(transition_counts, groups[:, t], xi)
    responsibilities = normalize(alpha * beta)
    return log_likelihood, responsibilities, transition_counts


def fit_em(observations, groups, initial, *, max_iter=150, tolerance=1e-6, pseudocount=1e-3):
    """MAP Baum-Welch with a small symmetric Dirichlet pseudocount.

    History records both data likelihood and the penalized objective maximized
    by the smoothed M-step. Tolerance is objective improvement per observation.
    """
    if max_iter < 1 or tolerance <= 0 or pseudocount <= 0:
        raise ValueError("positive max_iter, tolerance and pseudocount required")
    parameters, history, converged = initial, [], False
    for iteration in range(max_iter + 1):
        ll, gamma, counts = forward_backward(observations, groups, parameters)
        objective = float(ll.sum() + pseudocount * sum(
            np.log(value).sum() for value in (parameters.initial, parameters.transitions, parameters.emissions)))
        history.append(dict(iteration=iteration, log_likelihood=float(ll.sum()), objective=objective))
        if len(history) > 1:
            change = objective - history[-2]["objective"]
            if change < -1e-7 * (1 + abs(objective)):
                raise RuntimeError("Baum-Welch objective decreased")
            if change / observations.size < tolerance:
                converged = True
                break
        if iteration == max_iter:
            break
        emission_counts = np.zeros_like(parameters.emissions)
        np.add.at(emission_counts.T, observations.ravel(), gamma.reshape(-1, gamma.shape[-1]))
        parameters = HMMParameters(normalize(gamma[:, 0].sum(axis=0) + pseudocount),
                                   normalize(counts + pseudocount),
                                   normalize(emission_counts + pseudocount))
    return parameters, history, converged


def encode(frame, residual_edges, price_edges):
    return (np.searchsorted(residual_edges, frame.resid.to_numpy()) * (len(price_edges) + 1)
            + np.searchsorted(price_edges, frame.price.to_numpy()))


def sequences(frame, residual_edges, price_edges):
    if not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
        raise ValueError("HMM data must be sorted with unique hourly timestamps")
    observations, groups = [], []
    for _, day in frame.groupby(frame.index.date):
        if len(day) != 24 or not np.array_equal(day.hour.to_numpy(), np.arange(24)):
            raise ValueError("HMM fitting/scoring requires complete 24-hour local days")
        if not np.isfinite(day[["resid", "price"]].to_numpy()).all():
            raise ValueError("HMM observations must be finite")
        observations.append(encode(day, residual_edges, price_edges))
        groups.append(day.hour.to_numpy(dtype=int) // 6)
    if not observations:
        raise ValueError("at least one complete day required")
    return np.array(observations), np.array(groups)


def bin_edges(frame):
    return tuple(np.unique(frame[column].quantile([.2, .5, .8])) for column in ("resid", "price"))


def initialize(frame, residual_edges, price_edges, seed):
    """Use threshold initialization, a perturbed version, and random restarts."""
    n_bins = (len(residual_edges) + 1) * (len(price_edges) + 1)
    # Even initialization thresholds are fit only on this fitting subset.
    labels = label_regimes(frame, fit_regime_thresholds(frame)).to_numpy(dtype=int)
    observations = encode(frame, residual_edges, price_edges)
    emissions = np.ones((3, n_bins))
    np.add.at(emissions, (labels, observations), 1.)
    transition = fit_transitions(pd.Series(labels, index=frame.index))
    matrices = np.array([transition[b] for b in TIME_BINS])
    initial = np.bincount(labels[frame.hour.to_numpy() == 0], minlength=3) + 1.
    rng = np.random.default_rng(seed)
    if seed == 0:
        return HMMParameters(normalize(initial), matrices, normalize(emissions))
    if seed == 1:
        return HMMParameters(normalize(initial),
                             .75 * matrices + .25 * rng.dirichlet(np.ones(3), size=(4, 3)),
                             .75 * normalize(emissions) + .25 * rng.dirichlet(np.ones(n_bins), size=3))
    return HMMParameters(rng.dirichlet(np.ones(3)),
                         .75 * np.eye(3)[None] + .25 * rng.dirichlet(np.ones(3), size=(4, 3)),
                         rng.dirichlet(np.full(n_bins, .7), size=3))


def fit_regime_hmm(train, *, restarts=5, max_iter=150, validation_fraction=.2, tolerance=1e-6):
    from pomdp import RegimeModel
    if restarts < 1 or not 0 < validation_fraction < 1:
        raise ValueError("positive restarts and validation_fraction in (0,1) required")
    dates = np.array(sorted(set(train.index.date)))
    cut = int(len(dates) * (1 - validation_fraction))
    if cut < 2 or len(dates) - cut < 1:
        raise ValueError("HMM selection requires at least two fitting days and one validation day")
    fitting = train[np.isin(train.index.date, dates[:cut])]
    validation = train[np.isin(train.index.date, dates[cut:])]
    edges = bin_edges(fitting)
    fit_y, fit_g = sequences(fitting, *edges)
    val_y, val_g = sequences(validation, *edges)
    candidates = []
    for seed in range(restarts):
        start = initialize(fitting, *edges, seed)
        fitted, history, converged = fit_em(fit_y, fit_g, start, max_iter=max_iter, tolerance=tolerance)
        value = float(forward_backward(val_y, val_g, fitted, posterior=False).sum() / val_y.size)
        baseline_value = float(forward_backward(val_y, val_g, start, posterior=False).sum() / val_y.size)
        candidates.append(dict(seed=seed, validation_log_likelihood_per_hour=value,
                               initialization_validation_log_likelihood_per_hour=baseline_value,
                               iterations=len(history) - 1, converged=converged))
    selected = max(candidates, key=lambda item: item["validation_log_likelihood_per_hour"])["seed"]
    residual_edges, price_edges = bin_edges(train)
    y, g = sequences(train, residual_edges, price_edges)
    start = initialize(train, residual_edges, price_edges, selected)
    fitted, history, converged = fit_em(y, g, start, max_iter=max_iter, tolerance=tolerance)
    _, gamma, _ = forward_backward(y, g, fitted)
    gamma = gamma.reshape(-1, 3)
    proxy = train.z.to_numpy(dtype=int)
    if ((proxy < 0) | (proxy > 2)).any():
        raise ValueError("benchmark proxy labels must be in 0..2")
    contingency = np.einsum("nh,nz->hz", gamma, np.eye(3)[proxy])
    balanced = contingency / np.maximum(1., np.bincount(proxy, minlength=3))[None, :]
    hidden, labels = linear_sum_assignment(-balanced)
    order = hidden[np.argsort(labels)]
    gamma = gamma[:, order]
    fitted = HMMParameters(fitted.initial[order], fitted.transitions[:, order][:, :, order],
                           fitted.emissions[order])
    contingency = contingency[order]
    n_bins = fitted.emissions.shape[1]
    counts = np.zeros((3, n_bins, 3))
    bins = y.ravel()
    for h in range(3):
        np.add.at(counts[h], (bins, proxy), gamma[:, h])
    pooled = np.ones((n_bins, 3))
    np.add.at(pooled, (bins, proxy), 1.)
    # One pooled pseudo-observation per (hidden, passive-bin) calibrates rare cells.
    proxy_given_bin = normalize(counts + normalize(pooled)[None, :, :])
    raw_samples = train[["resid", "price"]].to_numpy()
    info = dict(method="categorical_time_dependent_hmm", selected_seed=selected,
                fitting_days=cut, validation_days=len(dates) - cut, final_training_days=len(dates),
                restarts=candidates, max_iter=max_iter, tolerance=tolerance,
                final_iterations=len(history) - 1, converged=converged, final_history=history,
                state_order=order.tolist(), state_occupancy=gamma.mean(axis=0).tolist(),
                proxy_given_hidden=normalize(contingency).tolist(),
                final_train_log_likelihood_per_hour=float(history[-1]["log_likelihood"] / y.size),
                validation_selection="passive likelihood only; no test data or control costs used")
    return RegimeModel(fitted.initial, dict(zip(TIME_BINS, fitted.transitions)),
                       residual_edges, price_edges, fitted.emissions, (raw_samples,) * 3,
                       tuple(normalize(gamma[:, h]) for h in range(3)), proxy,
                       proxy_given_bin, info)


def predict_proxy(model, observations, groups):
    """Predict each hour's proxy label before conditioning on that hour's bin."""
    calibration = (model.proxy_given_bin if model.proxy_given_bin is not None else
                   np.broadcast_to(np.eye(3)[:, None, :], (3, model.emissions.shape[1], 3)))
    emissions = np.einsum("hb,hbz->hz", model.emissions, calibration)
    transitions = np.array([model.transitions[b] for b in TIME_BINS])
    beliefs = np.broadcast_to(model.initial_belief, (len(observations), 3))
    predictions = np.empty((*observations.shape, 3))
    for hour in range(observations.shape[1]):
        predictions[:, hour] = beliefs @ emissions
        posterior = normalize(beliefs * model.emissions[:, observations[:, hour]].T)
        beliefs = np.einsum("di,dij->dj", posterior, transitions[groups[:, hour]])
    return predictions


def model_diagnostics(model, frame):
    """Causal predictive scores; smoothing is used only during training."""
    y, groups = sequences(frame, model.residual_edges, model.price_edges)
    parameters = HMMParameters(model.initial_belief,
                               np.array([model.transitions[b] for b in TIME_BINS]), model.emissions)
    passive_ll = forward_backward(y, groups, parameters, posterior=False).sum()
    predictions = predict_proxy(model, y, groups).reshape(-1, 3)
    truth = np.eye(3)[frame.z.to_numpy(dtype=int)]
    return dict(passive_log_likelihood_per_hour=float(passive_ll / frame.shape[0]),
                proxy_brier_score=float(np.square(predictions - truth).sum(axis=1).mean()),
                high_demand_brier_score=float(np.square(predictions[:, 2] - truth[:, 2]).mean()),
                mean_predicted_high_demand=float(predictions[:, 2].mean()),
                actual_high_demand_fraction=float(truth[:, 2].mean()),
                observation_hours=len(frame))


def save_model(model, path, diagnostics=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(initial_belief=model.initial_belief.tolist(),
                   transitions={f"{a}-{b}": matrix.tolist() for (a, b), matrix in model.transitions.items()},
                   emissions=model.emissions.tolist(), residual_edges=model.residual_edges.tolist(),
                   price_edges=model.price_edges.tolist(), proxy_given_bin=model.proxy_given_bin.tolist(),
                   fit=model.fit_info, diagnostics=diagnostics)
    path.write_text(json.dumps(payload, indent=2) + "\n")
