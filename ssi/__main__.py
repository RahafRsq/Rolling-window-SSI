import argparse
import os
from pathlib import Path

import pandas as pd

from .data import FEATURES, TARGETS, load_panel
from .modeling import explain_windows, lightgbm_model, random_forest_model, xgboost_model
from .monitoring import add_baselines, audit_features, calibrate, score_transitions, split_half
from .plots import save_plots
from .robustness import reduced_features


def main():
    parser = argparse.ArgumentParser(description="Calibrated explanation monitoring for retrained models.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--windows", nargs="+", type=int, default=[5])
    parser.add_argument("--permutations", type=int)
    parser.add_argument("--splits", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learner", choices=["xgboost", "lightgbm", "random-forest"], default="xgboost")
    parser.add_argument("--lightgbm", dest="learner", action="store_const", const="lightgbm")
    parser.add_argument("--include-firm-age", action="store_true")
    parser.add_argument("--reduced-features", action="store_true")
    args = parser.parse_args()
    widths = sorted(set(args.windows))
    permutations = args.permutations if args.permutations is not None else 200
    splits = args.splits if args.splits is not None else 200
    if min(widths) < 1 or min(permutations, splits, args.seed) < 0:
        parser.error("Windows must be positive. Counts and the seed must be nonnegative.")

    repo = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if output.is_relative_to(repo) and not output.is_relative_to(repo / "runs"):
        parser.error("Inside the repository, write outputs under runs/.")
    if args.input.resolve().is_relative_to(repo):
        parser.error("Keep the private input outside the publication folder.")
    output /= "private"
    features = [name for name in FEATURES if args.include_firm_age or name != "FIRM_AGE"]
    panel = load_panel(args.input, features, splits > 0)
    factories = {"xgboost": xgboost_model, "lightgbm": lightgbm_model, "random-forest": random_forest_model}
    make_model = factories[args.learner]

    scores_all, metrics_all, audits = [], [], []
    for width in widths:
        selected = features
        if args.reduced_features:
            years = sorted(panel["YEAR"].unique())[:width]
            selected = reduced_features(panel.loc[panel["YEAR"].isin(years)], features)
        for target in TARGETS:
            print(f"Monitoring {target} (window: {width})", flush=True)
            explanations, metrics = explain_windows(panel, selected, target, width, make_model)
            scores = score_transitions(explanations)
            if scores.empty:
                continue
            add_baselines(scores, metrics)
            if permutations:
                scores = calibrate(panel, selected, target, width, make_model, scores, permutations, args.seed)
            if splits:
                check = split_half(panel, selected, target, width, make_model, scores, splits, args.seed)
                scores = scores.merge(check, on="year", validate="one_to_one")
            keys = {"target": target, "window": width}
            scores_all.append(scores.assign(**keys))
            metrics_all.append(metrics.assign(**keys))
            audits.append(audit_features(explanations, scores).assign(**keys))
    if not scores_all:
        parser.error("Insufficient years with observed targets for adjacent comparisons.")
    scores = pd.concat(scores_all, ignore_index=True)
    metrics = pd.concat(metrics_all, ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / "transitions.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    pd.concat(audits, ignore_index=True).to_csv(output / "feature_audit.csv", index=False)
    save_plots(scores, metrics, output / "figures")
    print(f"Results saved to {output}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    main()
