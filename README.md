# Rolling-window-SSI

Rolling-window-SSI compares global SHAP explanations across consecutive retraining cycles and records whether to log the result, queue a documentation refresh, or revalidate immediately.

![Rolling retraining, calibration, and decision workflow](figures/monitoring-workflow.png)

## Quick start

From the repository root, use Python 3.11 or later.

```powershell
python -m pip install -r requirements.txt
```

Run against authorized local data by supplying an input path outside this repository.

```powershell
python -m ssi --input "<local input path>" --windows 5 --permutations 200 --splits 200
```

The input is comma-separated with one row per entity and feature year. It requires `YEAR`, `FUTURE_ROA`, `FUTURE_ROE`, and the numeric predictors in `ssi/data.py`. Split-half monitoring also requires the stable entity identifier `SNL_INSTN_KEY`. The primary specification uses 40 predictors. Use `--include-firm-age` for the calendar-variable sensitivity check. The loader excludes 2025 and clips future ROE at the sample's first and 99th percentiles.

The CLI defaults to five training years. Use `--windows 3 4 5 6 7` for window sensitivity. Use `--learner random-forest` or install `lightgbm` and pass `--learner lightgbm` to run the monitor with an alternative tree learner. Use `--reduced-features` for the optional correlation screen. Set either count to zero to skip that calibration check. Reference runs refit models many times.

## How the monitor works

1. Train on a rolling window and evaluate on the next feature year. Impute missing predictors with training medians and predict the outcomes realized one year after the test features. For example, the model tested on feature year 2023 trains on feature years 2018–2022 with a five-year window.
2. Compute mean absolute path-dependent TreeSHAP values on the test year. Normalize these values to shares and compute Jensen–Shannon similarity as one minus the base-2 divergence. Also report weighted Kendall rank agreement, cosine similarity, their equal-weight composite, the unweighted composite, Spearman, rank-biased overlap, and NDCG.
3. Build a pooled reference distribution by reordering whole years and repeating retraining and explanation. Each year's rows and targets stay together. Compute a lower-tail p-value using `(1 + count(null <= observed)) / (1 + number of null transitions)`.
4. Use an unadjusted Jensen–Shannon p-value of at most 0.05 to **revalidate**, at most 0.10 to **queue**, and above 0.10 to **log**. Report Benjamini–Hochberg values separately for retrospective review within each target, window length, and measure.
5. Split entities into disjoint halves and refit in each half. For each transition, compare the median cross-window agreement between opposing halves with pooled same-window agreement from both years. Report the resulting p-value alongside the decision.

## Outputs

Private outputs go to `runs/private/` by default. Git ignores this directory.

- `transitions.csv` records similarities, calibrated p-values, actions, and the accuracy, fixed-composite, and NDCG baselines.
- `metrics.csv` records training and test years, outcome realization year, RMSE, MAE, and R².
- `feature_audit.csv` records attribution values and shares for each transition, rank changes, and membership in the top five.
- Each run's `figures/` subdirectory contains similarity and prediction error plots, plus calibration plots when permutations are enabled.

## Bank-panel results

![Agreement and calibrated p-values for the U.S. bank panel](figures/bank-panel-calibration.png)

The figure shows explanation agreement and permutation p-values from the original bank-panel experiments for asset and equity returns. The underlying bank records are private.

The Jensen–Shannon policy escalated once per bank target at the 2022–2023 test-year transition. Neither permutation result survived retrospective adjustment. Accuracy monitoring acted earlier, and the explanation monitor often missed gradual drift in the simulation benchmark.

## Experiment results

The [experiment results index](results/reported/README.md) collects all nine tables and seven figures from the original project. The current code was checked separately with reduced bank-panel and simulation runs. A full rerun has yet to be compared with the original results.

## Code structure and reproducibility

- `ssi/data.py` loads local bank data.
- `ssi/modeling.py` fits rolling models and computes global SHAP vectors.
- `ssi/stability.py` implements similarity measures and multiple-testing adjustment.
- `ssi/monitoring.py` implements year-permutation calibration, split-half checks, and the feature audit.
- `ssi/robustness.py` screens highly correlated predictors.
- `ssi/plots.py` renders run-specific figures.
- `ssi/__main__.py` provides the command-line interface.
- `ssi/experiments.py` runs the empirical bank study and the independent simulation benchmark.
- `ssi/detectors.py` compares input, prediction, and explanation shift across adjacent test years.
- `ssi/benchmark.py` defines the drift scenarios, staged evaluation, paired comparison, and policy cost model.
- `ssi/study.py` and `ssi/study_figures.py` save experiment tables and generate study figures.

## Empirical bank study

Pass the private input from outside this repository. This command runs both bank targets and the empirical comparisons.

```powershell
python -m ssi.experiments bank --input "<local input path>"
```

- Runs window lengths 3–7 for the primary model and compares calibrated similarity measures, accuracy alerts, fixed thresholds, and the NDCG rule.
- Compares LightGBM, random forest, an MLP with permutation SHAP, interventional TreeSHAP with a training-only background, and year-demeaned targets at window length five.
- Checks firm age as a calendar variable and compares smaller and larger banks using the median of average total assets. Produces top-five overlap, feature audits, and agreement between attribution methods.
- Compares input and explanation shift using held-out entity groups and logistic-regression AUC. Both years are evaluated with the earlier model and its training medians. The prediction comparison uses a two-sample KS statistic. The empirical tests swap year labels within matched banks and adjust p-values across transitions.

See `runs/bank-full/` for window sensitivity, monitor actions and alert burden, a 2022–2023 robustness summary, and per-variant tables and figures. Add `--smoke` for a smaller, deterministic subset of the real panel with fewer reference runs. Its separate output is for checking execution. Use `--targets FUTURE_ROA` to run only the asset-return target.

## Staged drift benchmark

The selection, held-out, and confirmation experiments use simulated panels with known drift timing. The empirical study uses the private bank input.

```powershell
python -m ssi.experiments benchmark
python -m ssi.experiments benchmark --stages selection held-out confirmation --smoke
```

The full run uses disjoint stage seeds, 300 entities, 150 trees, and 20 permutations and splits per replicate. It tests changes in rank, magnitude, driver identity, calendar effects, gradual drift, covariate shifts, and sign changes. Outputs include per-cycle and per-history false alarms, detection within two cycles, alert timing, exact paired confirmation tests, and expected cost across stale-cycle costs with a queue cost of 0.25. The benchmark saves its seed plan and confirmation rule before fitting. A full run is computationally intensive.

The original random seeds and exact simulation coefficients were unavailable when restoring the code. The benchmark records the seeds it uses, defines the simulation coefficients in the source, and allocates the 90 selection runs evenly across five core scenarios. Full reruns can differ from the original results. Git ignores experiment outputs and local dependencies under `runs/`.
