import numpy as np
import pandas as pd

from .stability import MEASURES, compare_importance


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
