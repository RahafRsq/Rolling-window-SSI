# Original project results

This archive collects the model specifications, tables, and figures from the original experiments.

## Model specification

- [Table 1. Primary predictors](tables/table-01-primary-predictors.png)
- [Table 2. Learner hyperparameters](tables/table-02-learner-hyperparameters.png)
- [Figure 1. Monitoring workflow](../../figures/monitoring-workflow.png)
- [Figure 2. Timing of the two rolling windows](../../figures/rolling-window-timing.png)

## Simulation results

- [Table 3. Held-out benchmark](tables/table-03-held-out-benchmark.png)
- [Table 4. Additional drift scenarios](tables/table-04-additional-drift-scenarios.png)
- [Table 5. Confirmation benchmark and paired tests](tables/table-05-confirmation-benchmark.png)
- [Figure 3. False alarms and two-cycle detection](../../figures/held-out-benchmark.png)
- [Figure 4. Alert timing across drift scenarios](../../figures/drift-alert-timing.png)
- [Figure 5. Expected policy cost](../../figures/expected-policy-cost.png)

In Table 3, the accuracy trigger acts one cycle before the two-cycle detection window. Including that earlier cycle, it detects all four scenarios in every replicate.

Table 5 reports a false-alarm rate of 0.005 per cycle for the Jensen–Shannon policy and 0.051 for the weighted composite. Pooled detection for rank and magnitude drift was 0.965 and 0.810, respectively.

## Bank-panel results

- [Table 6. Sensitivity to window length](tables/table-06-bank-window-sensitivity.png)
- [Table 7. Agreement scores and calibrated p-values](tables/table-07-bank-agreement-and-p-values.png)
- [Table 8. Alert counts by monitor](tables/table-08-bank-monitor-alerts.png)
- [Table 9. Robustness at the 2022–2023 transition](tables/table-09-bank-robustness.png)
- [Figure 6. Agreement scores and permutation p-values](../../figures/bank-panel-calibration.png)
- [Figure 7. Timing of bank-panel alerts](../../figures/bank-monitor-actions.png)

At the 2022–2023 test-year transition, the Jensen–Shannon permutation p-values were 0.036 for asset returns and 0.006 for equity returns. Neither result survived retrospective adjustment across transitions.
