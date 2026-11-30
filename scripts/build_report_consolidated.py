"""Build one traceable report dataset from the completed experiment summaries."""
from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "report_consolidated.csv"
FIELDS = [
    "experiment_sources", "regime_model", "planner", "horizon_hours",
    "alert_budget_per_day", "alert_cost_usd", "alert_accuracy",
    "unserved_penalty_usd_per_mwh", "seed", "test_days", "mean_cost",
    "mean_energy_cost", "mean_unserved_energy", "mean_alerts_per_day",
    "source_summary", "source_result", "notes",
]


def rows(path: Path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def add(row_list, family, row, *, budget, alert_cost, accuracy, penalty, notes=""):
    row_list.append({
        "experiment_sources": family,
        "regime_model": row["regime_model"],
        "planner": row["method"],
        "horizon_hours": row["horizon"],
        "alert_budget_per_day": budget,
        "alert_cost_usd": alert_cost,
        "alert_accuracy": accuracy,
        "unserved_penalty_usd_per_mwh": penalty,
        "seed": row["seed"],
        "test_days": row["test_days"],
        "mean_cost": row["mean_cost"],
        "mean_energy_cost": row["mean_energy_cost"],
        "mean_unserved_energy": row["mean_unserved"],
        "mean_alerts_per_day": row["mean_alerts"],
        "source_summary": str(path_relative(current_source)),
        "source_result": row["source"],
        "notes": notes,
    })


def path_relative(path: Path) -> Path:
    return path.relative_to(ROOT)


def number_key(value) -> str:
    """Make equivalent numeric CSV values comparable (for example 50 and 50.0)."""
    if value == "":
        return ""
    return f"{float(value):g}"


def configuration_key(row: dict[str, str]) -> tuple[str, ...]:
    """Identify one evaluated policy setting, independent of its source summary."""
    return (
        row["regime_model"], row["planner"],
        number_key(row["horizon_hours"]),
        number_key(row["alert_budget_per_day"]),
        number_key(row["alert_cost_usd"]),
        number_key(row["alert_accuracy"]),
        number_key(row["unserved_penalty_usd_per_mwh"]),
        number_key(row["seed"]), number_key(row["test_days"]),
    )


def unique_rows(records: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep one result per configuration and retain all original provenance."""
    merged: dict[tuple[str, ...], dict[str, str]] = {}
    for record in records:
        key = configuration_key(record)
        if key not in merged:
            merged[key] = record.copy()
            continue
        kept = merged[key]
        for field in ("experiment_sources", "source_summary", "source_result", "notes"):
            existing = kept[field].split("; ") if kept[field] else []
            if record[field] and record[field] not in existing:
                existing.append(record[field])
            kept[field] = "; ".join(existing)
    return list(merged.values())


def main() -> None:
    global current_source
    consolidated = []

    current_source = ROOT / "results/hmm_comparison/all_methods_summary.csv"
    for row in rows(current_source):
        enabled = row["alerts_enabled"] == "True"
        add(
            consolidated, "standard_benchmark", row,
            budget=3 if enabled else 0,
            # Cost and accuracy do not affect a K=0 run; map them to the
            # shared default so equivalent no-alert rows can be deduplicated.
            alert_cost=50,
            accuracy=0.9,
            penalty=500,
            notes="Original HMM/proxy benchmark; alerts-on uses the default three-alert budget.",
        )

    for family, filename, budget in (
        ("alert_cost_accuracy_k3", "results/alert_sensitivity/summary.csv", 3),
        ("alert_cost_accuracy_k24", "results/alert_sensitivity_budget24/summary.csv", 24),
    ):
        current_source = ROOT / filename
        for row in rows(current_source):
            add(
                consolidated, family, row,
                budget=budget, alert_cost=row["alert_cost"],
                accuracy=row["alert_accuracy"], penalty=500,
                notes="Alert cost and report-accuracy sensitivity.",
            )

    current_source = ROOT / "results/penalty_sensitivity/summary.csv"
    for row in rows(current_source):
        add(
            consolidated, "penalty_budget_ablation", row,
            budget=row["alert_budget"], alert_cost=row["alert_cost"],
            accuracy=row["alert_accuracy"], penalty=row["unserved_penalty"],
            notes="Unserved-energy penalty and daily alert-budget ablation.",
        )

    current_source = ROOT / "results/sarsop_comparison_budget24/summary.csv"
    for row in rows(current_source):
        if row["method"] != "sarsop":
            continue
        add(
            consolidated, "sarsop_budget24", row,
            budget=24, alert_cost=row["alert_cost"],
            accuracy=row["alert_accuracy"], penalty=500,
            notes="SARSOP comparison; only SARSOP rows retained to avoid duplicate prior results.",
        )

    consolidated = unique_rows(consolidated)
    consolidated.sort(key=lambda row: (
        float(row["unserved_penalty_usd_per_mwh"]),
        float(row["alert_budget_per_day"]), row["regime_model"], row["planner"],
        float(row["horizon_hours"]), float(row["alert_cost_usd"]),
        float(row["alert_accuracy"]),
    ))
    with OUTPUT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(consolidated)
    print(f"Wrote {len(consolidated)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
