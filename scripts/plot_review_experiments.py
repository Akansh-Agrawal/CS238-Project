"""Plot the primary cost contrasts after the project review."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PANELS = (
    ("Belief tracking and forecast awareness", (
        ("Grid vs. rule", "grid_passive", "rule"),
        ("Grid vs. prior only", "grid_passive", "prior"),
        ("Forecast-aware vs. matched grid", "forecast_grid", "coherent_grid"),
    )),
    ("Information and battery accounting", (
        ("Paid proxy vs. binned passive", "proxy_paid", "proxy_passive"),
        ("Free proxy vs. paid proxy", "proxy_free", "proxy_paid"),
        ("Load-first grid vs. rule, refill priced", "forecast_both", "rule_both"),
        ("Load-first grid vs. rule, carryover", "forecast_grid", "rule"),
    )),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    out = parser.parse_args().results
    paired = pd.read_csv(out / "paired.csv")
    carryover = pd.read_csv(out / "carryover_paired.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), layout="constrained")
    for idx, (ax, (title, contrasts)) in enumerate(zip(axes, PANELS)):
        ax.axvline(0, linestyle="--", color="#667085", linewidth=1)
        for env, label, color, offset in (("original_replay", "Aug–Oct replay", "#146f73", -.13),
                                          ("november_holdout", "November holdout", "#a85823", .13)):
            for j, (_, policy, reference) in enumerate(contrasts):
                table = carryover if idx == 1 and j == len(contrasts) - 1 else paired
                row = table.query("environment == @env and policy == @policy and reference == @reference and metric == 'cost'").iloc[0]
                ax.hlines(j + offset, row.lower_95, row.upper_95, color=color, linewidth=1.7)
                ax.scatter(row.difference, j + offset, color=color, s=32, label=label if j == 0 else None)
        ax.set(title=title, yticks=np.arange(len(contrasts)), yticklabels=[c[0] for c in contrasts],
               ylim=(len(contrasts) - .45, -.5), xlabel="Change in normalized daily cost (paired 95% interval)")
        ax.grid(axis="x", alpha=.2)
        if idx == 0:
            ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.savefig(out / "project_cost_contrasts.png", facecolor="white", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
