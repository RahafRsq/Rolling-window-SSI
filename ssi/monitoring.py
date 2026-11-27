import numpy as np
import pandas as pd

from .modeling import explain_windows
from .stability import MEASURES, adjust_bh, compare_importance


def score_transitions(explanations, year_order=None):
    rows = []
    positions = {} if year_order is None else dict(zip(year_order, range(len(year_order))))
    for (earlier, a), (later, b) in zip(explanations, explanations[1:]):
        gap = later - earlier if year_order is None else positions[later] - positions[earlier]
        if gap != 1:
            continue
        rows.append({"previous_year": earlier, "year": later, **compare_importance(a, b)})
    return pd.DataFrame(rows, columns=["previous_year", "year", *MEASURES])


def add_baselines(scores, metrics):
    indexed = metrics.set_index("year")
    earlier = indexed.loc[scores["previous_year"]].reset_index(drop=True)
    later = indexed.loc[scores["year"]].reset_index(drop=True)
    accuracy = (earlier["r2"] - later["r2"]).gt(0.10) | later["rmse"].gt(1.2 * earlier["rmse"])
    scores["accuracy_action"] = np.where(accuracy, "revalidate", "log")
    scores["fixed_action"] = np.select(
        [scores["ssi"].lt(0.80), scores["ssi"].lt(0.90)],
        ["revalidate", "queue"], default="log",
    )
    scores["ndcg_action"] = np.where(scores["ndcg"].lt(0.90), "revalidate", "log")


def lower_tail(reference, observed):
    reference = np.sort(np.asarray(reference, dtype=float))
    reference = reference[np.isfinite(reference)]
    values = np.asarray(observed, dtype=float)
    counts = np.searchsorted(reference, values, side="right")
    return np.where(np.isfinite(values) & (len(reference) > 0),
                    (1 + counts) / (1 + len(reference)), np.nan)


def add_q_values(frame, column):
    valid = frame[column].dropna()
    frame.loc[valid.index, f"{column}_bh"] = adjust_bh(valid)


def calibrate(panel, features, target, width, make_model, observed, count, seed):
    rng = np.random.default_rng(seed)
    years = np.sort(panel["YEAR"].unique())
    null_tables = []
    for _ in range(count):
        # Reorder whole cross-sections. YEAR and each row's target stay paired.
        order = rng.permutation(years)
        explanations, _ = explain_windows(panel, features, target, width, make_model, order)
        null_tables.append(score_transitions(explanations, order))
    reference = pd.concat(null_tables, ignore_index=True)
    result = observed.copy()
    for measure in MEASURES:
        column = f"{measure}_p"
        result[column] = lower_tail(reference[measure], result[measure])
        add_q_values(result, column)
    result["null_transitions"] = reference["js_similarity"].count()
    for measure in ("js_similarity", "weighted_composite"):
        p_values = result[f"{measure}_p"]
        result[f"{measure}_action"] = np.select(
            [p_values.le(0.05), p_values.le(0.10), p_values.notna()],
            ["revalidate", "queue", "log"], default="unavailable",
        )
    return result
