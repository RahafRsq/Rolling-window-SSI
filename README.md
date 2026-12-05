# Rolling-window-SSI

Rolling-window-SSI monitors changes in global SHAP explanations. It compares global SHAP explanations across consecutive retraining cycles and records whether to log the result, queue a documentation refresh, or revalidate immediately.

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

The workflow diagram above shows how a retraining cycle produces an action and an audit record. The result figure shows explanation agreement and permutation p-values for the asset and equity return targets. It contains aggregate results from the study. The underlying bank records are private.

The original bank-panel experiments found one immediate Jensen–Shannon escalation per bank target at the 2022–2023 test-year transition. Those permutation results do not survive retrospective adjustment. In the experiments, accuracy monitoring acted earlier and that gradual drift was often missed.

## Code structure and reproducibility

- `ssi/data.py` loads local bank data.
- `ssi/modeling.py` fits rolling models and computes global SHAP vectors.
- `ssi/stability.py` implements similarity measures and multiple-testing adjustment.
- `ssi/monitoring.py` implements year-permutation calibration, split-half checks, and the feature audit.
- `ssi/robustness.py` screens highly correlated predictors.
- `ssi/plots.py` renders run-specific figures.
- `ssi/__main__.py` provides the command-line interface.

The runnable release covers the core monitor and selected baselines. The multi-stage benchmark, cost simulations, MLP and interventional-SHAP variants, and input, prediction, and explanation shift detectors are outside the current implementation.
