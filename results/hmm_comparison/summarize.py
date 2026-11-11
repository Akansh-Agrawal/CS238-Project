"""Generate the HMM comparison report from saved complete-day replays."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    metadata_path = HERE / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    old = ROOT / "results/pomdp_comparison"
    old_metadata = json.loads((old / "metadata.json").read_text())
    if metadata["params"] != old_metadata["params"]:
        raise ValueError("Benchmark parameters differ")
    for name in ("model/definitions.py", "model/baseline1.py", "model/baseline2.py",
                 "data/caiso_load_2025-11_to_2026-11.csv",
                 "data/caiso_load_forecast_2025-11_to_2026-11_complete.csv",
                 "data/caiso_lmp_rt_5min_2025-11_to_2026-11_complete.csv"):
        if metadata["source_sha256"][name] != old_metadata["source_sha256"][name]:
            raise ValueError(f"Baseline model/input changed: {name}")
    rows, frames, baseline_refs = [], {}, {}
    for source, method, horizon, alerts in (
        ("results/baseline1_normalized_results_a.csv", "rule", 0, False),
        ("results/baseline1_alert_results_b.csv", "rule", 0, True),
        ("results/baseline2_normalized_results.csv", "mpc", 6, False),
        ("results/baseline2_alert_results.csv", "mpc", 6, True),
        ("results/pomdp_comparison/mpc_h24_no_alerts.csv", "mpc", 24, False)):
        frame = pd.read_csv(ROOT / source, index_col="date")
        frames[source] = frame
        rows.append(dict(regime_model="baseline", method=method, horizon=horizon,
                         alerts_enabled=alerts, seed=0, test_days=len(frame),
                         mean_cost=frame.cost_per_avg_load_unit.mean(),
                         mean_energy_cost=frame.energy_cost_per_avg_load_unit.mean(),
                         mean_unserved=frame.unserved_per_avg_load_unit.mean(),
                         mean_alerts=frame.alerts.mean(), source=source))
        key = f"{method}_h{horizon}_{'alerts' if alerts else 'no_alerts'}"
        baseline_refs[key] = dict(source=source, sha256=sha256(ROOT / source))
    model_rows = pd.read_csv(HERE / "summary.csv").to_dict("records")
    for item in model_rows:
        frame = pd.read_csv(ROOT / item["source"], index_col="date")
        frames[item["source"]] = frame
        rows.append(item)
    reference = frames["results/baseline1_normalized_results_a.csv"]
    for name, frame in frames.items():
        if len(frame) != 91 or not frame.index.equals(reference.index):
            raise ValueError(f"Nonmatching evaluation dates: {name}")
        np.testing.assert_array_equal(frame.n_highdemand_hours, reference.n_highdemand_hours)
    pd.DataFrame(rows).to_csv(HERE / "all_methods_summary.csv", index=False)
    metadata["baseline_references"] = baseline_refs
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    n = len(reference)
    starts = np.random.default_rng(238).integers(n, size=(10000, (n + 6)//7, 1))
    indices = ((starts + np.arange(7)) % n).reshape(10000, -1)[:, :n]
    paired = []
    for item in model_rows:
        if item["regime_model"] != "hmm" or not item["alerts_enabled"]:
            continue
        frame = frames[item["source"]]
        original = next(row for row in model_rows if row['regime_model'] == 'proxy'
                        and all(row[key] == item[key] for key in ('method','horizon','alerts_enabled','seed')))
        for baseline in ("results/baseline1_normalized_results_a.csv", "results/baseline1_alert_results_b.csv",
                         "results/baseline2_alert_results.csv", "results/pomdp_comparison/mpc_h24_no_alerts.csv",
                         original['source']):
            base = frames[baseline]
            difference = (frame.cost_per_avg_load_unit - base.cost_per_avg_load_unit).to_numpy()
            low, high = np.quantile(difference[indices].mean(axis=1), [.025, .975])
            paired.append(dict(policy=item["source"], baseline=baseline,
                               mean_cost_delta=difference.mean(),
                               cost_delta_pct=100*difference.mean()/base.cost_per_avg_load_unit.mean(),
                               block_ci95_low=low, block_ci95_high=high,
                               days_cheaper=int((difference < 0).sum()),
                               unserved_delta_pct=100*(frame.unserved_per_avg_load_unit.mean()
                                                      /base.unserved_per_avg_load_unit.mean()-1)))
    pd.DataFrame(paired).to_csv(HERE / "paired_differences.csv", index=False)

    selected = [row for row in rows if row["alerts_enabled"] and row["seed"] == 0]
    model = json.loads((HERE / "hmm_model.json").read_text())
    fit, diagnostics = model["fit"], metadata["diagnostics"]
    lines = ["# HMM POMDP results", "",
             "A three-state HMM is now the default regime model for grid and PBVI. Both 24-hour HMM policies have lower mean cost than the original rule baseline on this split, with slightly more unserved energy. They buy no alerts. The joint cost/shortage/probing objective is therefore not fully achieved.", "",
             "## Setup", "",
             "The same 271 training days and 91 test days (2026-08-02 through 2026-10-31) are used. The original baseline policies, proxy stress labels, purchase caps, battery parameters, reward, and true alert error are unchanged. No additional data were introduced.", "",
             f"HMM selection fits on {fit['fitting_days']} training days and validates on the following {fit['validation_days']} training days. Five initializations are compared by passive-observation likelihood. Initialization {fit['selected_seed']} is selected and refitted on all 271 training days; the final fit converges after {fit['final_iterations']} EM iterations. Test costs are not used for selection.", "",
             "Each complete day is an independent observation sequence. Baum-Welch fits the start probabilities, four time-of-day transition matrices, and residual/price-bin emission probabilities. There are 16 passive bins. The old threshold-trained model is retained with `--regime-model proxy`.", "",
             "## Full-test results", "",
             "Values are daily totals normalized by training-period mean load; lower cost and unserved energy are better. All rows in this table allow alerts. Baseline 24h MPC with alerts remains unevaluated because the unchanged original implementation is expensive.", "",
             "| Model | Controller | Horizon | Cost/day | Unserved/day | Alerts/day |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in selected:
        lines.append(f"| {row['regime_model']} | {row['method']} | {row['horizon'] or 'n/a'} | {row['mean_cost']:.4f} | {row['mean_unserved']:.6f} | {row['mean_alerts']:.3f} |")
    lines += ["", "`all_methods_summary.csv` includes the alerts-disabled variants and 24h MPC with alerts off. The `source` column records each canonical per-day CSV as a path relative to the project root. Proxy runs reference `results/pomdp_comparison/`; existing baselines reference their original files in `results/`. Identical HMM replay outputs are stored once, with separate summary rows preserving each experiment's alert and seed settings. The alerts-on/off HMM results coincide because none of these policies makes a query on the 91 replay days. Alert-noise seed 0 is used; with zero purchased alerts, no alert random draw influences these policies.", "",
              "`paired_differences.csv` includes paired differences and exploratory 95% intervals from 10,000 circular seven-day block resamples. These intervals are conditional on this one chronological test split and the fitted model, not evidence of robustness across years.", "",
              "## Prediction quality", "",
              "| Diagnostic on test observations | Previous proxy model | HMM |",
              "| --- | ---: | ---: |"]
    for label, key in (("Mean passive log likelihood (higher is better)", "passive_log_likelihood_per_hour"),
                       ("Proxy-regime Brier score (lower is better)", "proxy_brier_score"),
                       ("High-demand Brier score (lower is better)", "high_demand_brier_score"),
                       ("Mean predicted high-demand probability", "mean_predicted_high_demand"),
                       ("Observed high-demand frequency", "actual_high_demand_fraction")):
        lines.append(f"| {label} | {diagnostics['proxy'][key]:.6f} | {diagnostics['hmm'][key]:.6f} |")
    lines += ["", "The HMM predicts passive observations better, but its overall proxy-label calibration is worse. It underpredicts the test-period frequency of high demand. Only 32 test hours on five days have the high-demand proxy label. Its learned states should be interpreted as statistical observation regimes, not verified physical scarcity states.", "",
              "## Consistent alerts and rewards", "",
              "An unsupervised state number is not treated as a known shortage-cap label. Training forward-backward responsibilities weight the original empirical reward samples, preserving each sample's proxy-dependent cap. The same responsibilities calibrate `P(proxy label | HMM state, passive bin)`; the original alert confusion matrix is then applied to those proxy labels. Queried observation likelihoods marginalize to the passive likelihoods. Replayed alerts still report the original proxy regime with probability 1-epsilon.", "",
              "Training may use smoothing to estimate parameters. Test-time actions use causal filtering from completed hours only. The data loader and evaluation truth were not changed. Baseline source/input hashes are checked before their previous full-test outputs are reused; canonical source paths and fingerprints are recorded in metadata.", "",
              "## Reproduction", "", "```sh",
              "PYTHONDONTWRITEBYTECODE=1 python model/compare_hmm.py",
              "PYTHONDONTWRITEBYTECODE=1 python results/hmm_comparison/summarize.py",
              "```", "",
              "Use `--rerun-proxy` with the comparison runner to recompute the canonical proxy-model CSVs instead of reusing the verified previous outputs. `--seeds` supports additional alert-noise seeds. `hmm_model.json` saves the fitted probabilities, state alignment/calibration and training history; `metadata.json` records the benchmark configuration and input/source fingerprints.", ""]
    (HERE / "README.md").write_text("\n".join(lines))
    print(pd.DataFrame(selected)[["regime_model", "method", "horizon", "mean_cost", "mean_unserved", "mean_alerts"]].to_string(index=False))
    print("Paired HMM improvements:")
    print(pd.DataFrame(paired).to_string(index=False))


if __name__ == "__main__":
    main()
