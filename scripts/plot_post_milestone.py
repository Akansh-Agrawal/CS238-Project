"""Render the post-milestone figures from the experiment tables."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


COLORS = {"hmm": "#146f73", "proxy": "#8656a6", "calibrated_hmm": "#d07a29"}
LABELS = {"hmm": "HMM", "proxy": "Proxy", "calibrated_hmm": "Calibrated HMM"}


def save(fig, path):
    fig.savefig(path, dpi=190, facecolor="white")
    plt.close(fig)


def frontier(summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, environment in zip(axes, ("replay", "simulation")):
        rows = summary[summary.environment == environment]
        for model, part in rows.groupby("model", dropna=False):
            label, color = LABELS.get(model, "Baselines and oracle"), COLORS.get(model, "#3b475a")
            ax.scatter(part.unserved, part.cost, color=color, label=label, s=36, alpha=.66, zorder=3)
        for row in rows.itertuples():
            names = {"rule": "Rule", "mpc": "MPC", "oracle": "Latent oracle"}
            if row.policy in names:
                ax.annotate(names[row.policy], (row.unserved, row.cost), xytext=(5, 6),
                            textcoords="offset points", fontsize=9)
        ordered = rows.sort_values(["unserved", "cost"])
        efficient = ordered[ordered.cost < ordered.cost.cummin().shift(fill_value=np.inf)]
        ax.plot(efficient.unserved, efficient.cost, color="#3b475a", linestyle="--",
                marker="o", markersize=4, label="Pareto frontier")
        ax.set(title={"replay": "Held-out CAISO replay", "simulation": "Fitted-HMM simulation"}[environment],
               xlabel="Mean normalized unserved energy per day", ylabel="Mean normalized cost per day")
        ax.margins(x=.14, y=.16)
        ax.legend(fontsize=8, loc="best", frameon=False)
        ax.grid(alpha=.2)
    save(fig, output / "cost_unserved_frontier.png")


def alert_heatmaps(summary, differences, output):
    rows = summary.query("environment == 'replay' and method == 'grid' and budget > 0").copy()
    paired = differences.query("environment == 'replay' and comparison == 'alerts_disabled'")
    changes = paired.pivot(index="policy", columns="metric", values="difference")
    rows = rows.join(changes[["cost", "unserved"]].add_prefix("delta_"), on="policy")
    columns = ("alerts", "delta_cost", "delta_unserved")
    titles = ("Alerts purchased per day", "Change in normalized cost", "Change in unserved energy")
    formats = (".1f", "+.2f", "+.4f")
    limits = [max(rows[column].abs().max(), 1e-7) for column in columns]
    norms = [Normalize(0, limits[0]), *(TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit) for limit in limits[1:])]
    fig, axes = plt.subplots(4, 3, figsize=(11, 10), layout="constrained")
    fig.suptitle("Value of purchased alerts in 24-hour grid replay", fontsize=15, weight="bold")
    for row_index, ((model, budget), part) in enumerate(rows.groupby(["model", "budget"])):
        for i, (column, title, fmt, norm) in enumerate(zip(columns, titles, formats, norms)):
            ax = axes[row_index, i]
            matrix = part.pivot(index="fee", columns="accuracy", values=column).sort_index(ascending=False)
            image = ax.imshow(matrix.to_numpy(), aspect="auto", norm=norm,
                              cmap="Blues" if i == 0 else "RdBu_r")
            for (y, x), value in np.ndenumerate(matrix.to_numpy()):
                color = "white" if abs(value) > .72 * limits[i] else "#1e2835"
                label = format(value if abs(value) >= .00005 else 0., fmt)
                ax.text(x, y, label, ha="center", va="center", color=color, fontsize=10)
            ax.set(xticks=np.arange(len(matrix.columns)), yticks=np.arange(len(matrix.index)),
                   xticklabels=[f"{value:.0%}" for value in matrix.columns],
                   yticklabels=[f"${value:g}" for value in matrix.index])
            if row_index == 0:
                ax.set_title(title, fontsize=11)
            if i == 0:
                ax.set_ylabel(f"{LABELS[model]}, K={budget}\nAlert fee", fontsize=10)
            if row_index == 3:
                ax.set_xlabel("Alert accuracy")
                fig.colorbar(image, ax=axes[:, i], orientation="horizontal", shrink=.80, pad=.02)
    save(fig, output / "alert_value_heatmaps.png")


def calibration(scores, reliability, output):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    limit = max(reliability[["predicted", "actual"]].max()) * 1.08
    left.plot([0, limit], [0, limit], "--", color="#858d96", label="Perfect calibration")
    for name, part in reliability.groupby("model"):
        left.plot(part.predicted, part.actual, "o-", label=LABELS[name], color=COLORS[name])
    left.set(xlabel="Mean predicted probability in bin", ylabel="Observed frequency in bin",
             xlim=(0, limit), ylim=(0, limit), title="Reliability on held-out hours")
    left.xaxis.set_major_formatter(PercentFormatter(1))
    left.yaxis.set_major_formatter(PercentFormatter(1))
    left.legend(fontsize=8, frameon=False)

    bar = right.bar([LABELS[name] for name in scores.model], scores.predicted,
                    color=[COLORS[name] for name in scores.model], width=.65)
    right.bar_label(bar, labels=[f"{value:.2%}" for value in scores.predicted], padding=3)
    right.axhline(scores.actual.iat[0], linestyle="--", color="#3b475a",
                  label=f"Observed ({scores.actual.iat[0]:.2%})")
    right.set(title="Overall high-demand frequency", ylabel="Share of hours",
              ylim=(0, max(scores.predicted.max(), scores.actual.max()) * 1.24))
    right.legend(fontsize=8, frameon=False)
    right.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in (left, right):
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    save(fig, output / "high_demand_calibration.png")


def oracle_gap(summary, differences, output):
    rows = summary.loc[summary.environment == "simulation"].set_index("policy")
    order = ["rule", "hmm_grid", "hmm_grid_k3_fee0_acc1", "oracle"]
    stages = ["Rule", "HMM grid", "HMM grid +\nfree perfect alerts", "Latent oracle"]
    costs = rows.loc[order, "cost"].to_numpy()
    gap = costs - costs[-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    left.plot(range(len(gap)), gap, "o-", color=COLORS["hmm"], linewidth=2)
    for i, value in enumerate(gap):
        left.annotate(f"{value:.2f}", (i, value), xytext=(0, 8), ha="center", textcoords="offset points")
    for i, saving in enumerate(-np.diff(costs)):
        left.annotate(f"{saving:+.2f} saved", (i + .5, (gap[i] + gap[i + 1]) / 2),
                      xytext=(0, -17), ha="center", textcoords="offset points", fontsize=8)
    left.set(xticks=range(len(stages)), xticklabels=stages, ylabel="Normalized cost above oracle per day",
             title="Rule-to-oracle cost decomposition")
    left.set_ylim(min(gap) - .14 * max(gap), max(gap) * 1.15)
    left.grid(axis="y", alpha=.2)
    results = differences.query("environment == 'simulation' and comparison == 'latent_oracle' and metric == 'cost'").set_index("policy")
    names = {"rule": "Rule", "mpc": "MPC", "hmm_grid": "HMM grid",
             "hmm_pbvi": "HMM PBVI", "hmm_grid_k3_fee0_acc1": "Grid + free perfect alerts"}
    results = results.loc[list(names)].iloc[::-1]
    right.errorbar(results.difference, range(len(results)), xerr=[results.difference - results.lower_95,
                   results.upper_95 - results.difference], fmt="o", color=COLORS["hmm"], capsize=3)
    right.axvline(0, linestyle="--", color="#858d96")
    right.set(yticks=range(len(results)), yticklabels=[names[name] for name in results.index],
              xlabel="Normalized cost above oracle per day", title="Paired 95% confidence intervals")
    right.grid(axis="x", alpha=.2)
    save(fig, output / "oracle_gap.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    results = args.results
    summary = pd.read_csv(results / "summary.csv")
    differences = pd.read_csv(results / "paired_differences.csv")
    frontier(summary, results)
    alert_heatmaps(summary, differences, results)
    calibration(pd.read_csv(results / "calibration_scores.csv"), pd.read_csv(results / "calibration_bins.csv"), results)
    oracle_gap(summary, differences, results)


if __name__ == "__main__":
    main()
