import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import kendalltau, spearmanr, weightedtau

MEASURES = (
    "js_similarity", "weighted_rank", "cosine", "weighted_composite",
    "ssi", "spearman", "rbo", "ndcg",
)


def unit_rank(value):
    return (1 + value) / 2 if np.isfinite(value) else np.nan


def compare_importance(previous: pd.Series, current: pd.Series) -> dict:
    # Use base-2 divergence. SciPy returns its square root.
    a, b = previous.align(current, join="inner")
    a, b = a.to_numpy(), b.to_numpy()
    js = 1 - jensenshannon(a, b, base=2) ** 2 if a.sum() and b.sum() else np.nan
    rank = unit_rank(weightedtau(a, b).statistic)
    tau = kendalltau(a, b).statistic
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    cosine = float(np.clip(np.dot(a, b) / denominator, 0, 1)) if denominator else np.nan
    spearman = spearmanr(a, b).statistic if np.ptp(a) and np.ptp(b) else np.nan
    order_a = np.argsort(-a, kind="stable")
    order_b = np.argsort(-b, kind="stable")
    discounts = 1 / np.log2(np.arange(2, len(a) + 2))
    ideal_gain = np.dot(a[order_a], discounts)
    ndcg = np.dot(a[order_b], discounts) / ideal_gain if ideal_gain else np.nan

    # Extrapolate the finite rankings using agreement at the final depth.
    persistence = 0.9
    seen_a, seen_b = set(), set()
    rbo = 0.0
    for depth, (left, right) in enumerate(zip(order_a, order_b), 1):
        seen_a.add(left)
        seen_b.add(right)
        overlap = len(seen_a & seen_b) / depth
        rbo += (1 - persistence) * persistence ** (depth - 1) * overlap
    rbo += persistence ** len(a)
    return {
        "js_similarity": js, "weighted_rank": rank, "cosine": cosine,
        "weighted_composite": (rank + cosine) / 2,
        "ssi": (unit_rank(tau) + cosine) / 2,
        "spearman": unit_rank(spearman), "rbo": rbo, "ndcg": ndcg,
    }


def adjust_bh(p_values: pd.Series) -> np.ndarray:
    order = np.argsort(p_values.to_numpy())
    ranked = p_values.to_numpy()[order]
    scaled = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.empty_like(scaled)
    adjusted[order] = np.minimum.accumulate(scaled[::-1])[::-1].clip(0, 1)
    return adjusted
