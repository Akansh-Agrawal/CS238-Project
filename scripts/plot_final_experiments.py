"""Plot the matched information, stress, and online planning results."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


TEAL = "#146f73"
GRAY = "#475569"
ORANGE = "#a95821"
PURPLE = "#7651a1"
COLORS = {"grid_passive": TEAL, "prior": ORANGE, "rule": GRAY}
LABELS = {"grid_passive": "HMM grid", "prior": "HMM prior only", "rule": "Rule"}


def store(fig, path):
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def stress_day_figure(output):
    differences = pd.read_csv(output / "replay_stress_differences.csv")
    days = differences.query("policy == 'grid_passive' and stress_day").reset_index(drop=True)
    traces = pd.read_csv(output / "stress_day_hourly.csv")
    cases = [("largest_unserved_gap", "Largest unserved-energy gap", "D", ORANGE),
             ("most_high_demand_hours", "Most high-demand hours", "s", PURPLE)]
    fig = plt.figure(figsize=(12, 8.1), layout="constrained")
    grid = fig.add_gridspec(4, 2, height_ratios=[1.35, 1, 1, 1])
    left, right = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    for ax, metric, label in ((left, "cost", "Normalized daily cost"),
                              (right, "unserved", "Normalized daily unserved energy")):
        ax.axhline(0, color=GRAY, linewidth=.9, linestyle="--")
        ax.scatter(days.index, days[metric], s=47, color=TEAL, zorder=3)
        for key, title, marker, color in cases:
            date = traces.loc[traces.case == key, "date"].iat[0]
            chosen = days[days.day == date]
            ax.scatter(chosen.index, chosen[metric], s=65, color=color, marker=marker, zorder=4, label=title)
        ax.set(xticks=days.index, xticklabels=days.day.str[5:], ylabel=f"Grid − rule\n{label}")
        ax.grid(axis="y", alpha=.18)
        ax.margins(x=.12, y=.2)
    left.set_title("Held-out days with high-demand proxy hours")
    right.set_title("Two stress-day cases")
    right.legend(fontsize=8, loc="upper right")

    left_timeline = (None, None, None)
    for col, (key, title, _, _) in enumerate(cases):
        levels = fig.add_subplot(grid[1, col], sharey=left_timeline[0])
        beliefs = fig.add_subplot(grid[2, col], sharex=levels, sharey=left_timeline[1])
        shortage = fig.add_subplot(grid[3, col], sharex=levels, sharey=left_timeline[2])
        hourly_timeline(traces[traces.case == key], (levels, beliefs, shortage), title)
        if col:
            for ax in (levels, beliefs, shortage):
                ax.set_ylabel("")
        else:
            left_timeline = (levels, beliefs, shortage)
    store(fig, output / "stress_day_analysis.png")


def hourly_timeline(hours, axes, title):
    levels, beliefs, shortage = axes
    stress = hours.query("policy == 'rule' and z == 2").hour
    for ax in axes:
        for i, hour in enumerate(stress):
            ax.axvspan(hour, hour + 1, color="#f6dba4", alpha=.65,
                       label="Realized high-demand proxy" if i == 0 else None)
        ax.grid(axis="y", alpha=.2)
        ax.set_xlim(0, 24)
    for policy in ("rule", "prior", "grid_passive"):
        rows = hours.loc[hours.policy == policy].sort_values("hour")
        color = COLORS[policy]
        style = "-" if policy == "grid_passive" else "--" if policy == "prior" else ":"
        levels.step(np.arange(len(rows) + 1), np.r_[rows.level.iat[0], rows.next_level],
                    where="post", label=LABELS[policy], color=color, linestyle=style, linewidth=1.8)
        if policy != "rule":
            beliefs.plot(rows.hour + .5, rows.predicted_high_demand, color=color,
                         linestyle=style, label=LABELS[policy], linewidth=1.8)
        if policy != "prior":
            shortage.bar(rows.hour + (.32 if policy == "rule" else .68), rows.unserved,
                         color=color, width=.30, label=LABELS[policy])
    levels.set(title=f"{hours.date.iat[0]} · {title}", ylabel="Battery level", yticks=np.arange(6))
    beliefs.set_ylabel("Pre-hour high-demand\nprobability")
    beliefs.yaxis.set_major_formatter(PercentFormatter(1))
    shortage.set(ylabel="Normalized unserved\nenergy", xlabel="Local hour starting", xticks=np.arange(0, 25, 3))
    levels.legend(fontsize=7.5, frameon=True, loc="upper left", ncols=2)
    for ax in (levels, beliefs):
        ax.tick_params(labelbottom=False)


def errorbars(ax, x, y, lo, hi, color):
    ax.vlines(x, lo, hi, color=color, linewidth=1.5)
    ax.scatter(x, y, color=color, zorder=3, s=32)


def information_figure(paired, output):
    contrasts = [
        ("Passive observations", "grid_passive", "prior"),
        ("Paid proxy alerts", "grid_paid", "grid_passive"),
        ("Free perfect proxy alert", "grid_perfect_proxy", "grid_passive"),
        ("Perfect latent vs. perfect proxy", "grid_perfect_latent", "grid_perfect_proxy"),
    ]
    frame = paired.query("metric == 'cost'").set_index(["environment", "policy", "reference"])
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9), layout="constrained")
    for ax, env, title in zip(axes, ("replay", "simulation"), ("Held-out replay", "Fitted-HMM simulation")):
        ax.axvline(0, color=GRAY, linestyle="--", linewidth=1)
        names = []
        for j, (label, policy, ref) in enumerate(contrasts):
            if (env, policy, ref) not in frame.index:
                continue
            row = frame.loc[(env, policy, ref)]
            ax.hlines(j, row.lower_95, row.upper_95, color=TEAL, linewidth=1.7)
            ax.scatter(row.difference, j, color=TEAL, zorder=3, s=34)
            names.append(label)
        ax.set(yticks=range(len(names)), yticklabels=names, ylim=(len(names) - .5, -.5), title=title,
               xlabel="Paired change in normalized daily cost")
        ax.grid(axis="x", alpha=.2)
    store(fig, output / "information_ablation.png")


def online_figure(summary, paired, output):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), layout="constrained")
    policies = {"grid_paid": ("Grid", GRAY), "pbvi_paid": ("PBVI", GRAY),
                "pomcp_128": ("POMCP 128", PURPLE), "pomcp_512": ("POMCP 512", PURPLE),
                "despot_48": ("DESPOT 48", TEAL), "despot_96": ("DESPOT 96", TEAL)}
    for ax, env, title in zip(axes, ("replay", "simulation"), ("Held-out replay", "Fitted-HMM simulation")):
        table = summary.query("environment == @env").set_index("policy")
        costs = paired.query("environment == @env and metric == 'cost' and reference == 'grid_paid'").set_index("policy")
        ax.axhline(0, color=GRAY, linestyle="--", linewidth=1)
        for policy, (label, color) in policies.items():
            elapsed = table.loc[policy, "mean_cpu_ms_per_day"]
            mean, lo, hi = (0., 0., 0.) if policy == "grid_paid" else costs.loc[policy, ["difference", "lower_95", "upper_95"]]
            errorbars(ax, elapsed, mean, lo, hi, color)
            offset = (-5, 8) if policy == "pbvi_paid" else (5, 8)
            if env == "replay" and policy == "despot_96":
                offset = (5, -15)
            if env == "replay" and policy == "pomcp_512":
                offset = (6, 16)
            ax.annotate(label, (elapsed, mean), xytext=offset, textcoords="offset points", fontsize=8,
                        ha="left" if policy != "pbvi_paid" else "right")
        ax.set(xscale="log", xlabel="Mean process CPU time per day (ms)", ylabel="Normalized daily cost above grid",
               title=title)
        ax.grid(alpha=.2)
        ax.margins(x=.17, y=.18)
    store(fig, output / "online_cost_runtime.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    out = parser.parse_args().results
    summary = pd.read_csv(out / "summary.csv")
    paired = pd.read_csv(out / "paired_differences.csv")
    stress_day_figure(out)
    information_figure(paired, out)
    online_figure(summary, paired, out)


if __name__ == "__main__":
    main()
