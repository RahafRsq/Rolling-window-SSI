# Rolling-window-SSI

Rolling-window-SSI monitors how SHAP feature importance changes as bank profitability models are retrained on rolling windows. It compares explanations between retraining cycles and flags changes for review.

![Monitoring workflow](figures/monitoring-workflow.png)

Each model trains on the previous five feature years and is tested on the next feature year, with profitability measured one year later.

![Rolling-window training and test-year timing](figures/rolling-window-timing.png)

## Run locally

Use Python 3.11 or later. Keep the private bank input outside the repository.

```powershell
python -m pip install -r requirements.txt
python -m ssi --input "<local bank CSV path>"
```

To run all experiments on the bank data, use `python -m ssi.experiments bank --input "<local bank CSV path>"`.

## Results

Dark cells show when each method flagged a change or recommended action for the asset and equity return models.

![Bank-panel monitor actions across test years](figures/bank-monitor-actions.png)

The [results index](results/reported/README.md) contains the tables and figures from the original experiments.
