"""Compare adjacent test years using one fixed, previously fitted model."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .modeling import attribution_function, fitted_windows
from .monitoring import add_q_values


def classifier_auc(values, labels, folds):
    predictions = np.empty(len(labels))
    for train, test in folds:
        classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        classifier.fit(values[train], labels[train])
        predictions[test] = classifier.predict_proba(values[test])[:, 1]
    return roc_auc_score(labels, predictions)


def swap_labels(labels, n_pairs, rng):
    return labels ^ np.tile(rng.integers(0, 2, n_pairs), 2)


def relative_alert(values):
    history, decisions = [], []
    for value in values:
        median = np.median(history) if history else np.nan
        mad = np.median(np.abs(np.asarray(history) - median)) if history else np.nan
        decisions.append(len(history) >= 4 and value > median + 2 * 1.4826 * mad)
        if np.isfinite(value):
            history.append(value)
    return decisions


def shift_detectors(panel, features, target, width, factory, permutations, seed):
    rng = np.random.default_rng(seed)
    records = []
    entities = "SNL_INSTN_KEY"
    if panel.duplicated(["YEAR", entities]).any() or panel[entities].isna().any():
        raise ValueError("Shift detectors require one row per entity and year and valid entity IDs.")
    indexed = panel.set_index("YEAR").sort_index()
    for year, _, model, medians, x_train, _, _ in fitted_windows(
        panel, features, target, width, factory,
    ):
        if year + 1 not in indexed.index:
            continue
        earlier = indexed.loc[[year]].set_index(entities)
        later = indexed.loc[[year + 1]].set_index(entities)
        common = earlier.index.intersection(later.index)
        n = len(common)
        if n < 4:
            continue
        inputs = pd.concat([earlier.loc[common, features], later.loc[common, features]]).fillna(medians)
        explanations = attribution_function(model, x_train, "path")(inputs)
        predictions = model.predict(inputs)
        labels = np.repeat([0, 1], n)
        groups = np.tile(np.arange(n), 2)
        folds = list(GroupKFold(n_splits=min(5, n)).split(inputs, labels, groups))
        input_values = inputs.to_numpy()
        labelings = [labels] + [swap_labels(labels, n, rng) for _ in range(permutations)]
        statistics = {
            "input": [classifier_auc(input_values, y, folds) for y in labelings],
            "explanation": [classifier_auc(explanations, y, folds) for y in labelings],
            "prediction": [ks_2samp(predictions[y == 0], predictions[y == 1]).statistic for y in labelings],
        }
        record = {"previous_year": year, "year": year + 1, "paired_entities": n}
        for name, values in statistics.items():
            record[f"{name}_statistic"] = values[0]
            record[f"{name}_p"] = (1 + np.sum(np.asarray(values[1:]) >= values[0])) / len(values) if permutations else np.nan
        records.append(record)
    columns = ["previous_year", "year", "paired_entities"] + [
        f"{name}_{metric}" for name in ("input", "explanation", "prediction") for metric in ("statistic", "p")
    ]
    result = pd.DataFrame(records, columns=columns)
    for name in ("input", "explanation", "prediction"):
        add_q_values(result, f"{name}_p")
    for name in ("input", "explanation"):
        result[f"{name}_relative_alert"] = relative_alert(result[f"{name}_statistic"])
    return result
