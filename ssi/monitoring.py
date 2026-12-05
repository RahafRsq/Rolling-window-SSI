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


def calibrate(panel, features, target, width, make_model, observed, count, seed, *, explain=explain_windows):
    rng = np.random.default_rng(seed)
    years = np.sort(panel["YEAR"].unique())
    null_tables = []
    for _ in range(count):
        # Reorder whole cross-sections. YEAR and each row's target stay paired.
        order = rng.permutation(years)
        explanations, _ = explain(panel, features, target, width, make_model, order)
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


def split_half(panel, features, target, width, make_model, observed, count, seed,
               *, measure="js_similarity"):
    rng = np.random.default_rng(seed)
    ids = panel["SNL_INSTN_KEY"].unique()
    if len(ids) < 4 or pd.isna(ids).any():
        raise ValueError("Split-half monitoring requires at least four entities and no missing IDs.")
    within, between = {}, {}
    for _ in range(count):
        half = panel["SNL_INSTN_KEY"].isin(rng.permutation(ids)[:len(ids) // 2])
        a, _ = explain_windows(panel.loc[half], features, target, width, make_model)
        b, _ = explain_windows(panel.loc[~half], features, target, width, make_model)
        a, b = dict(a), dict(b)
        for year in a.keys() & b.keys():
            within.setdefault(year, []).append(compare_importance(a[year], b[year])[measure])
        for row in observed.itertuples():
            start, end = row.previous_year, row.year
            if {start, end} <= a.keys() & b.keys():
                cross = (
                    compare_importance(a[start], b[end])[measure],
                    compare_importance(b[start], a[end])[measure],
                )
                between.setdefault((start, end), []).append(np.mean(cross))
    records = []
    for row in observed.itertuples():
        start, end = row.previous_year, row.year
        comparisons = np.asarray(between.get((start, end), []))
        comparisons = comparisons[np.isfinite(comparisons)]
        value = np.median(comparisons) if comparisons.size else np.nan
        reference = within.get(start, []) + within.get(end, [])
        records.append({
            "year": end, "split_half_similarity": value,
            "split_half_p": lower_tail(reference, [value])[0],
            "valid_splits": comparisons.size,
        })
    result = pd.DataFrame(records)
    add_q_values(result, "split_half_p")
    return result


def audit_features(explanations, scores):
    vectors = dict(explanations)
    rows = []
    for transition in scores.itertuples():
        previous = vectors[transition.previous_year]
        current = vectors[transition.year]
        before_rank = previous.rank(ascending=False, method="first").astype(int)
        after_rank = current.rank(ascending=False, method="first").astype(int)
        before_share = previous / previous.sum()
        after_share = current / current.sum()
        details = pd.DataFrame({
            "feature": previous.index, "previous_mean_abs_shap": previous,
            "current_mean_abs_shap": current, "previous_rank": before_rank,
            "current_rank": after_rank, "rank_change": before_rank - after_rank,
            "previous_top_five": before_rank.le(5), "current_top_five": after_rank.le(5),
            "previous_share": before_share, "current_share": after_share,
            "share_change": after_share - before_share,
        })
        details = details.sort_values("share_change", key=lambda values: values.abs(), ascending=False)
        rows.append(details.assign(previous_year=transition.previous_year, year=transition.year))
    return pd.concat(rows, ignore_index=True)
