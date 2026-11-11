# HMM POMDP results

A three-state HMM is now the default regime model for grid and PBVI. Both 24-hour HMM policies have lower mean cost than the original rule baseline on this split, with slightly more unserved energy. They buy no alerts. The joint cost/shortage/probing objective is therefore not fully achieved.

## Setup

The same 271 training days and 91 test days (2026-08-02 through 2026-10-31) are used. The original baseline policies, proxy stress labels, purchase caps, battery parameters, reward, and true alert error are unchanged. No additional data were introduced.

HMM selection fits on 216 training days and validates on the following 55 training days. Five initializations are compared by passive-observation likelihood. Initialization 0 is selected and refitted on all 271 training days; the final fit converges after 47 EM iterations. Test costs are not used for selection.

Each complete day is an independent observation sequence. Baum-Welch fits the start probabilities, four time-of-day transition matrices, and residual/price-bin emission probabilities. There are 16 passive bins. The old threshold-trained model is retained with `--regime-model proxy`.

## Full-test results

Values are daily totals normalized by training-period mean load; lower cost and unserved energy are better. All rows in this table allow alerts. Baseline 24h MPC with alerts remains unevaluated because the unchanged original implementation is expensive.

| Model | Controller | Horizon | Cost/day | Unserved/day | Alerts/day |
| --- | --- | ---: | ---: | ---: | ---: |
| baseline | rule | n/a | 1358.6128 | 0.050187 | 0.253 |
| baseline | mpc | 6 | 1362.3657 | 0.052613 | 3.000 |
| hmm | grid | 6 | 1359.4879 | 0.051289 | 0.000 |
| hmm | grid | 24 | 1356.8973 | 0.051289 | 0.000 |
| hmm | pbvi | 6 | 1359.4625 | 0.051289 | 0.000 |
| hmm | pbvi | 24 | 1356.9470 | 0.051289 | 0.000 |
| proxy | grid | 6 | 1360.8308 | 0.050187 | 2.571 |
| proxy | grid | 24 | 1359.9430 | 0.047760 | 1.912 |
| proxy | pbvi | 6 | 1360.9888 | 0.050187 | 2.989 |
| proxy | pbvi | 24 | 1361.3474 | 0.050995 | 2.989 |

`all_methods_summary.csv` includes the alerts-disabled variants and 24h MPC with alerts off. The `source` column records each canonical per-day CSV as a path relative to the project root. Proxy runs reference `results/pomdp_comparison/`; existing baselines reference their original files in `results/`. Identical HMM replay outputs are stored once, with separate summary rows preserving each experiment's alert and seed settings. The alerts-on/off HMM results coincide because none of these policies makes a query on the 91 replay days. Alert-noise seed 0 is used; with zero purchased alerts, no alert random draw influences these policies.

`paired_differences.csv` includes paired differences and exploratory 95% intervals from 10,000 circular seven-day block resamples. These intervals are conditional on this one chronological test split and the fitted model, not evidence of robustness across years.

## Prediction quality

| Diagnostic on test observations | Previous proxy model | HMM |
| --- | ---: | ---: |
| Mean passive log likelihood (higher is better) | -2.637522 | -2.189266 |
| Proxy-regime Brier score (lower is better) | 0.321977 | 0.441502 |
| High-demand Brier score (lower is better) | 0.015326 | 0.014519 |
| Mean predicted high-demand probability | 0.029205 | 0.003539 |
| Observed high-demand frequency | 0.014652 | 0.014652 |

The HMM predicts passive observations better, but its overall proxy-label calibration is worse. It underpredicts the test-period frequency of high demand. Only 32 test hours on five days have the high-demand proxy label. Its learned states should be interpreted as statistical observation regimes, not verified physical scarcity states.

## Consistent alerts and rewards

An unsupervised state number is not treated as a known shortage-cap label. Training forward-backward responsibilities weight the original empirical reward samples, preserving each sample's proxy-dependent cap. The same responsibilities calibrate `P(proxy label | HMM state, passive bin)`; the original alert confusion matrix is then applied to those proxy labels. Queried observation likelihoods marginalize to the passive likelihoods. Replayed alerts still report the original proxy regime with probability 1-epsilon.

Training may use smoothing to estimate parameters. Test-time actions use causal filtering from completed hours only. The data loader and evaluation truth were not changed. Baseline source/input hashes are checked before their previous full-test outputs are reused; canonical source paths and fingerprints are recorded in metadata.

## Reproduction

```sh
PYTHONDONTWRITEBYTECODE=1 python model/compare_hmm.py
PYTHONDONTWRITEBYTECODE=1 python results/hmm_comparison/summarize.py
```

Use `--rerun-proxy` with the comparison runner to recompute the canonical proxy-model CSVs instead of reusing the verified previous outputs. `--seeds` supports additional alert-noise seeds. `hmm_model.json` saves the fitted probabilities, state alignment/calibration and training history; `metadata.json` records the benchmark configuration and input/source fingerprints.
