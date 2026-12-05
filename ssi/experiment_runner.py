"""Shared experiment execution and private output handling."""

from functools import partial
from pathlib import Path

import pandas as pd

from .modeling import explain_windows
from .monitoring import add_baselines, audit_features, calibrate, score_transitions, split_half
from .plots import save_plots


def output_directory(path: Path) -> Path:
    repo = Path(__file__).resolve().parents[1]
    path = path.resolve()
    if path.is_relative_to(repo) and not path.is_relative_to(repo / "runs"):
        raise ValueError("Inside the repository, write experiment outputs under runs/.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def evaluate(panel, features, target, width, factory, permutations, splits, seed, *, mode="path"):
    explain = partial(explain_windows, mode=mode)
    explanations, metrics = explain(panel, features, target, width, factory)
    scores = score_transitions(explanations)
    if scores.empty:
        raise ValueError(f"No adjacent test years for {target}, window {width}.")
    add_baselines(scores, metrics)
    if permutations:
        scores = calibrate(panel, features, target, width, factory, scores, permutations, seed, explain=explain)
    if splits:
        for measure, prefix in (("js_similarity", ""), ("weighted_composite", "weighted_")):
            check = split_half(panel, features, target, width, factory, scores, splits, seed, measure=measure)
            scores = scores.merge(check.add_prefix(prefix).rename(columns={f"{prefix}year": "year"}),
                                  on="year", validate="one_to_one")
    return scores, metrics, audit_features(explanations, scores)


def write_table(frame, destination):
    temporary = destination.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(destination)


def write_run(scores, metrics, audit, folder, target, width):
    folder.mkdir(parents=True, exist_ok=True)
    write_table(scores, folder / "transitions.csv")
    write_table(metrics, folder / "metrics.csv")
    write_table(audit, folder / "feature_audit.csv")
    save_plots(scores.assign(target=target, window=width), metrics.assign(target=target, window=width),
               folder / "figures")
