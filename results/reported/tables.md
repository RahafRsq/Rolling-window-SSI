# Experiment tables

[Back to experiment results](README.md)

## Table 1. Primary predictors

The primary specification uses 40 predictors.

| Predictor | Predictor | Predictor | Predictor |
| --- | --- | --- | --- |
| `TOTAL_ASSETS` | `TOTAL_EQUITY` | `TOTAL_LIAB` | `TOTAL_DEBT` |
| `CASH_EQUIV_CALC` | `NET_INC` | `EBIT` | `TOTAL_REV` |
| `TOTAL_EXP` | `INCOME_STATEMENT_INT_EXP` | `EPS_AFTER_EXTRA` | `RATIOS_DIL_EPS_AFTER_EXTRA` |
| `CF_FROM_OPER_ACTV` | `DIV_PAID` | `INC_TAXES_PAID` | `ROA` |
| `ROE` | `NIM_PROXY` | `SPREAD` | `EBIT_MARGIN` |
| `NET_PROFIT_MARGIN` | `COST_TO_INCOME` | `OCF_TO_ASSETS` | `EQUITY_MULTIPLIER` |
| `EQUITY_RATIO` | `DEBT_TO_EQUITY` | `DEBT_TO_ASSETS` | `LIAB_TO_ASSETS` |
| `INT_BURDEN` | `INT_EXP_TO_REV` | `CASH_TO_ASSETS` | `DIV_PAYOUT_RATIO` |
| `LOG_TOTAL_ASSETS` | `EFF_TAX_RATE` | `EPS_GROWTH` | `REVENUE_GROWTH` |
| `ASSET_GROWTH` | `NI_GROWTH` | `EQUITY_GROWTH` | `DEBT_GROWTH` |

## Table 2. Learner hyperparameters

Hyperparameters are fixed across windows, window lengths, and targets.

| Learner | Settings |
| --- | --- |
| Gradient boosted trees (XGBoost) | `n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_alpha=0.1, reg_lambda=1.0, random_state=42` |
| Histogram boosting (LightGBM) | `n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=20, reg_alpha=0.1, reg_lambda=1.0, random_state=42` |
| Random forest (scikit learn) | `n_estimators=300, max_depth=None, min_samples_leaf=5, max_features=0.33, random_state=42` |
| Multilayer perceptron (scikit learn) | `hidden_layer_sizes=[64, 32], alpha=0.001, learning_rate_init=0.001, max_iter=500, early_stopping=True, random_state=42` |

## Table 3. Held-out benchmark

False alarms use 100 drift-free replicates (1,100 cycles). Intervals are 95% Clopper–Pearson intervals. Per-history rates count replicates with any action over 11 cycles. Detection measures the first two post-break retraining cycles across 100 replicates per scenario at severity 1.0.

| Policy | Per cycle | 95% interval | Per history | Rank | Magnitude | Mixed | Calendar |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Calibrated, Jensen and Shannon | 0.009 | [0.004, 0.017] | 0.10 | 0.96 | 1.00 | 1.00 | 1.00 |
| Calibrated, weighted composite | 0.065 | [0.051, 0.081] | 0.53 | 0.78 | 0.80 | 1.00 | 1.00 |
| Calibrated, cosine | 0.005 | [0.002, 0.012] | 0.06 | 0.82 | 0.72 | 1.00 | 1.00 |
| Calibrated, unweighted composite | 0.099 | [0.082, 0.118] | 0.74 | 0.68 | 0.79 | 0.99 | 1.00 |
| Calibrated, NDCG | 0.014 | [0.008, 0.022] | 0.15 | 0.61 | 0.17 | 0.96 | 0.96 |
| Split half null only | 0.000 | [0.000, 0.003] | 0.00 | 0.86 | 0.02 | 1.00 | 1.00 |
| Either null | 0.065 | [0.051, 0.081] | 0.53 | 0.95 | 0.80 | 1.00 | 1.00 |
| Fixed boundaries (0.80, 0.90) | 0.472 | [0.442, 0.502] | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Deployed rule, NDCG below 0.9 | 0.000 | [0.000, 0.003] | 0.00 | 0.02 | 0.00 | 0.41 | 0.99 |
| Accuracy trigger | 0.001 | [0.000, 0.005] | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 |
| Explanation shift, relative rule | 0.070 | [0.056, 0.087] | 0.45 | 0.12 | 0.20 | 0.24 | 0.15 |
| Input shift, relative rule | 0.061 | [0.048, 0.077] | 0.49 | 0.17 | 0.15 | 0.14 | 0.00 |

The accuracy trigger detects all four scenarios in every replicate when the preceding cycle is included.

## Table 4. Additional drift scenarios

Detection rates across 50 replicates per scenario.

| Scenario | Jensen–Shannon | Weighted composite | Split half | Accuracy (b) | Explanation shift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rank, severity 0.5 | 0.36 | 0.34 | 0.06 | 1.00 | 0.12 |
| Magnitude, severity 0.5 | 0.80 | 0.42 | 0.00 | 1.00 | 0.28 |
| Mixed, severity 0.5 | 1.00 | 0.88 | 0.84 | 1.00 | 0.16 |
| Gradual (mixed coefficients) | 0.04 | 0.02 | 0.70 | 1.00 | 0.08 |
| Covariate shift, relevant feature | 0.00 | 0.00 | 0.92 | 1.00 | 0.00 |
| Covariate shift, irrelevant features (a) | 0.00 | 0.08 | 0.00 | 0.00 | 0.10 |
| Sign reversal, all informative | 1.00 | 1.00 | 1.00 | 1.00 | 0.20 |
| Sign reversal, two leading | 1.00 | 1.00 | 0.88 | 1.00 | 0.24 |

(a) Any action is a false alarm for the irrelevant-feature shift. (b) Accuracy includes the cycle when the old model first sees post-break data.

## Table 5. Confirmation benchmark

The confirmation benchmark uses 500 replicates. Exact two-sided McNemar tests are paired by replicate for detection and by transition for false alarms.

| Metric | Jensen–Shannon | Weighted composite | Paired test |
| --- | ---: | ---: | --- |
| False alarms per cycle, any action | 0.005 [0.001, 0.011] | 0.051 [0.039, 0.066] | 2 vs 53, p &lt;0.001 |
| False alarms per cycle, escalation | 0.004 | 0.021 | — |
| Drift free histories with any action | 0.05 | 0.40 | — |
| Detection, rank and magnitude pooled (primary) | 0.965 | 0.810 | 36 vs 5, p &lt;0.001 |
| Rank | 0.93 | 0.86 | 12 vs 5, p = 0.143 |
| Magnitude | 1.00 | 0.76 | 24 vs 0, p &lt;0.001 |
| Mixed | 1.00 | 1.00 | no discordant pairs |
| Calendar | 1.00 | 1.00 | no discordant pairs |

## Table 6. Bank window sensitivity

Mean R² is the out-of-sample coefficient of determination averaged across test years.

| Window | Target | Weighted composite min | Weighted lowest at | Jensen–Shannon min | Jensen–Shannon lowest at | Transitions | Mean R² |
| ---: | --- | ---: | --- | ---: | --- | ---: | ---: |
| 3 | Asset return | 0.707 | 2022–2023 | 0.846 | 2022–2023 | 13 | 0.329 |
| 3 | Equity return | 0.793 | 2022–2023 | 0.881 | 2022–2023 | 13 | 0.328 |
| 4 | Asset return | 0.825 | 2013–2014 | 0.912 | 2013–2014 | 12 | 0.336 |
| 4 | Equity return | 0.850 | 2012–2013 | 0.915 | 2022–2023 | 12 | 0.338 |
| 5 | Asset return | 0.828 | 2022–2023 | 0.920 | 2022–2023 | 11 | 0.341 |
| 5 | Equity return | 0.863 | 2022–2023 | 0.914 | 2022–2023 | 11 | 0.340 |
| 6 | Asset return | 0.852 | 2023–2024 | 0.942 | 2023–2024 | 10 | 0.370 |
| 6 | Equity return | 0.863 | 2022–2023 | 0.914 | 2022–2023 | 10 | 0.374 |
| 7 | Asset return | 0.885 | 2017–2018 | 0.950 | 2022–2023 | 9 | 0.378 |
| 7 | Equity return | 0.897 | 2015–2016 | 0.946 | 2022–2023 | 9 | 0.379 |

## Table 7. Bank agreement and p-values

Five-year windows. Permutation p-values use 200 year permutations and 2,200 null transitions. Split-half p-values use 200 random splits of banks. Unadjusted p-values at or below 0.05 are bold.

### Asset return

| Transition | JS value | JS permutation p | JS split-half p | Weighted value | Weighted permutation p | Weighted split-half p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2013–2014 | 0.966 | 0.625 | 0.392 | 0.918 | 0.585 | 0.436 |
| 2014–2015 | 0.940 | 0.169 | 0.292 | 0.873 | 0.160 | 0.327 |
| 2015–2016 | 0.977 | 0.885 | 0.444 | 0.942 | 0.901 | 0.476 |
| 2016–2017 | 0.979 | 0.907 | 0.471 | 0.943 | 0.912 | 0.496 |
| 2017–2018 | 0.949 | 0.277 | 0.192 | 0.874 | 0.162 | 0.135 |
| 2018–2019 | 0.967 | 0.631 | 0.374 | 0.916 | 0.563 | 0.344 |
| 2019–2020 | 0.968 | 0.666 | 0.279 | 0.932 | 0.788 | 0.354 |
| 2020–2021 | 0.967 | 0.647 | 0.384 | 0.930 | 0.759 | 0.362 |
| 2021–2022 | 0.976 | 0.857 | 0.409 | 0.941 | 0.890 | 0.387 |
| 2022–2023 | 0.920 | **0.036** | 0.062 | 0.828 | **0.037** | **0.050** |
| 2023–2024 | 0.967 | 0.643 | 0.461 | 0.925 | 0.700 | 0.511 |

### Equity return

| Transition | JS value | JS permutation p | JS split-half p | Weighted value | Weighted permutation p | Weighted split-half p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2013–2014 | 0.962 | 0.402 | 0.177 | 0.911 | 0.366 | 0.207 |
| 2014–2015 | 0.958 | 0.316 | 0.294 | 0.890 | 0.145 | 0.294 |
| 2015–2016 | 0.975 | 0.715 | 0.514 | 0.930 | 0.646 | 0.506 |
| 2016–2017 | 0.988 | 0.990 | 0.476 | 0.958 | 0.980 | 0.494 |
| 2017–2018 | 0.956 | 0.260 | 0.075 | 0.904 | 0.279 | 0.072 |
| 2018–2019 | 0.980 | 0.854 | 0.439 | 0.944 | 0.859 | 0.389 |
| 2019–2020 | 0.982 | 0.887 | 0.374 | 0.945 | 0.871 | 0.374 |
| 2020–2021 | 0.965 | 0.457 | **0.040** | 0.915 | 0.417 | **0.045** |
| 2021–2022 | 0.938 | 0.070 | **0.002** | 0.889 | 0.143 | **0.002** |
| 2022–2023 | 0.914 | **0.006** | **0.010** | 0.863 | **0.032** | **0.035** |
| 2023–2024 | 0.978 | 0.785 | 0.434 | 0.942 | 0.830 | 0.436 |

## Table 8. Bank monitor alerts

Number of the 11 transitions where the monitor acted or was significant for five-year windows.

| Monitor | Asset return | Equity return |
| --- | ---: | ---: |
| Calibrated policy, Jensen and Shannon: revalidate | 1 | 1 |
| Calibrated policy, Jensen and Shannon: queue | 0 | 1 |
| Calibrated policy, weighted composite: revalidate | 1 | 1 |
| Calibrated policy, weighted composite: queue | 0 | 0 |
| Split half null, Jensen and Shannon, p ≤ 0.05 | 0 | 3 |
| Split half null, Jensen and Shannon, adjusted q ≤ 0.05 | 0 | 1 |
| Fixed boundaries (0.80, 0.90), unweighted composite | 9 | 7 |
| Deployed rule, NDCG below 0.9 | 1 | 0 |
| Explanation shift detector, label swap, q ≤ 0.05 | 11 | 10 |
| Input two sample test, label swap, q ≤ 0.05 | 10 | 10 |
| Explanation shift detector, relative rule | 1 | 0 |
| Input two sample test, relative rule | 1 | 1 |
| Prediction shift, q ≤ 0.05 | 7 | 4 |
| Accuracy trigger | 3 | 5 |

## Table 9. Bank robustness

Five-year windows. The table shows permutation p-values and actions for the 2022–2023 transition and counts actions at other transitions. Learner-family and interventional variants use the weighted composite.

| Variant | Asset p | Asset action | Asset other actions | Equity p | Equity action | Equity other actions |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| Jensen and Shannon (recommended) | 0.036 | revalidate | 0 | 0.006 | revalidate | 1 |
| Weighted composite | 0.037 | revalidate | 0 | 0.032 | revalidate | 0 |
| Unweighted composite | 0.045 | revalidate | 0 | 0.088 | queue | 0 |
| Cosine | 0.036 | revalidate | 0 | 0.020 | revalidate | 3 |
| NDCG | 0.019 | revalidate | 0 | 0.019 | revalidate | 0 |
| Rank biased overlap | 0.040 | revalidate | 0 | 0.099 | queue | 1 |
| Spearman | 0.280 | none | 0 | 0.418 | none | 1 |
| Histogram boosting (LightGBM) | 0.016 | revalidate | 0 | 0.054 | queue | 0 |
| Random forest | 0.020 | revalidate | 0 | 0.064 | queue | 0 |
| Multilayer perceptron | 0.430 | none | 0 | 0.778 | none | 0 |
| Year demeaned targets | 0.041 | revalidate | 0 | 0.005 | revalidate | 0 |
| Interventional SHAP, training background | 0.034 | revalidate | 0 | 0.015 | revalidate | 0 |

Permutation counts were 200 for the measure comparisons, 100 for LightGBM and year-demeaned targets, 50 for random forest and interventional SHAP, and 20 for the multilayer perceptron. After Benjamini–Hochberg adjustment, only the year-demeaned equity result reached the 0.05 threshold (q = 0.050).
