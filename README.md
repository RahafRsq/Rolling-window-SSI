# Rolling-window-SSI

Rolling-window-SSI monitors how SHAP feature importance changes as bank profitability models are retrained on rolling windows. It compares explanations between retraining cycles and flags changes for review.

![Monitoring workflow](figures/monitoring-workflow.png)

![Rolling-window training and test-year timing](figures/rolling-window-timing.png)

## Run locally

Use Python 3.11 or later. Keep the private bank input outside the repository.

```powershell
python -m pip install -r requirements.txt
python -m ssi --input "<local bank CSV path>"
```

## Results

![Bank-panel monitor actions across test years](figures/bank-monitor-actions.png)

The [results index](results/reported/README.md) contains the tables and figures from the original experiments.
