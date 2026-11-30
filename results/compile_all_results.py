"""Compile experiment summaries into one tidy, provenance-preserving CSV."""
from pathlib import Path
import re

import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "all_results.csv"


def relative_source(value):
    if pd.isna(value) or not str(value).strip():
        return ""
    path = Path(str(value))
    if not path.is_absolute():
        path = ROOT.parent / path
    try:
        return path.resolve().relative_to(ROOT.parent).as_posix()
    except ValueError:
        return str(value)


def normalize(row, experiment, **extra):
    return {
        "experiment": experiment,
        "regime_model": row.get("regime_model", "baseline"),
        "solver": row.get("method", row.get("policy", "")),
        "horizon_hours": row.get("horizon", pd.NA),
        "alerts_enabled": row.get("alerts_enabled", pd.NA),
        "alert_budget": row.get("alert_budget", pd.NA),
        "alert_cost": row.get("alert_cost", pd.NA),
        "alert_accuracy": row.get("alert_accuracy", pd.NA),
        "unserved_penalty": row.get("unserved_penalty", pd.NA),
        "price_input": row.get("price_input", ""),
        "ablation": row.get("ablation", ""),
        "seed": row.get("seed", pd.NA),
        "test_days": row.get("test_days", pd.NA),
        "mean_cost_per_avg_load_unit": row.get("mean_cost", row.get("mean_cost_per_avg_load_unit", pd.NA)),
        "mean_energy_cost_per_avg_load_unit": row.get("mean_energy_cost", row.get("mean_energy_cost_per_avg_load_unit", pd.NA)),
        "mean_unserved_per_avg_load_unit": row.get("mean_unserved", row.get("mean_unserved_per_avg_load_unit", pd.NA)),
        "mean_alerts_per_day": row.get("mean_alerts", row.get("mean_alerts_per_day", pd.NA)),
        "source": relative_source(row.get("source", row.get("source_csv", ""))),
        "runtime_seconds": row.get("replay_seconds", pd.NA),
        **extra,
    }


def main():
    rows = []
    # Full alert-cost/accuracy grid at both the 3-alert cap and effectively uncapped.
    for folder in ("alert_sensitivity", "alert_sensitivity_budget24"):
        table = pd.read_csv(ROOT / folder / "summary.csv")
        metadata = pd.read_json(ROOT / folder / "metadata.json", typ="series")
        budget = metadata.get("alert_budget", 3 if folder == "alert_sensitivity" else 24)
        for _, row in table.iterrows():
            row["alert_budget"] = budget
            rows.append(normalize(row, folder))

    # SARSOP file's summary embeds the whole comparison; retain its new solver rows only.
    sarsop = pd.read_csv(ROOT / "sarsop_comparison_budget24" / "summary.csv")
    sarsop = sarsop[sarsop.method == "sarsop"]
    for _, row in sarsop.iterrows():
        row["alert_budget"] = 24
        rows.append(normalize(row, "sarsop_comparison_budget24"))

    # Unserved-penalty ablation.
    penalty = pd.read_csv(ROOT / "penalty_sensitivity" / "summary.csv")
    for _, row in penalty.iterrows():
        rows.append(normalize(row, "penalty_sensitivity"))

    # Original proxy and HMM planner comparisons, including the baseline controls.
    for folder, filename in (("pomdp_comparison", "summary.csv"),
                             ("hmm_comparison", "all_methods_summary.csv")):
        table = pd.read_csv(ROOT / folder / filename)
        for _, row in table.iterrows():
            if "regime_model" not in row or pd.isna(row.get("regime_model")):
                row["regime_model"] = "proxy" if folder == "pomdp_comparison" else "baseline"
            if "method" not in row or pd.isna(row.get("method")):
                row["method"] = row.get("policy", "")
            if "source" in row:
                row["source"] = relative_source(row["source"])
            rows.append(normalize(row, folder))

    # Historical price-input sensitivity summaries.
    legacy = pd.read_csv(ROOT / "baseline_sensitivity_summary.csv")
    for _, row in legacy.iterrows():
        policy = str(row.get("policy", ""))
        rows.append(normalize({
            "regime_model": "baseline", "method": policy,
            "test_days": row.get("test_days"),
            "mean_cost_per_avg_load_unit": row.get("mean_cost_per_avg_load_unit"),
            "mean_energy_cost_per_avg_load_unit": row.get("mean_energy_cost_per_avg_load_unit"),
            "mean_unserved_per_avg_load_unit": row.get("mean_unserved_per_avg_load_unit"),
            "mean_alerts_per_day": row.get("mean_alerts_per_day"),
            "source_csv": row.get("source_csv"),
        }, "baseline_price_sensitivity", price_input=row.get("price_input", ""),
            ablation=policy))

    columns = ["experiment", "regime_model", "solver", "horizon_hours", "alerts_enabled",
               "alert_budget", "alert_cost", "alert_accuracy", "unserved_penalty",
               "price_input", "ablation", "seed", "test_days",
               "mean_cost_per_avg_load_unit", "mean_energy_cost_per_avg_load_unit",
               "mean_unserved_per_avg_load_unit", "mean_alerts_per_day", "source",
               "runtime_seconds"]
    result = pd.DataFrame(rows).reindex(columns=columns)
    result["solver"] = result.solver.replace({"Rule": "rule", "MPC": "mpc", "Grid": "grid", "PBVI": "pbvi"})
    result = result.sort_values(["experiment", "regime_model", "solver", "horizon_hours",
                                 "alert_budget", "alert_cost", "alert_accuracy"],
                                na_position="first", kind="stable")
    result.to_csv(OUT, index=False, float_format="%.10g")
    print(f"Wrote {len(result)} experiment rows to {OUT}")


if __name__ == "__main__":
    main()
