# Rolling-window-SSI

Rolling-window-SSI monitors how SHAP feature importance changes as bank profitability models are retrained on rolling windows. It compares explanations between retraining cycles and flags changes for review.

![Monitoring workflow](figures/monitoring-workflow.png)

## Run locally

Use Python 3.11 or later. Keep the private bank input outside the repository.

```powershell
python -m pip install -r requirements.txt
python -m ssi --input "<local bank CSV path>"
```

For the full bank study, run `python -m ssi.experiments bank --input "<local bank CSV path>"`. For the separate drift benchmark, run `python -m ssi.experiments benchmark`. Both study commands accept `--smoke` for a reduced check.

## Results

![Bank-panel calibration results](figures/bank-panel-calibration.png)

The [results index](results/reported/README.md) contains the tables and figures from the original experiments. The current code was validated separately with reduced runs.
