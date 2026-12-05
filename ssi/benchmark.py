"""Staged drift benchmark and policy cost evaluation."""

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .detectors import shift_detectors
from .modeling import xgboost_model
from .experiment_runner import evaluate, write_table
from .experiment_figures import benchmark_figures

CORE = ("none", "rank", "magnitude", "mixed", "calendar")
EXTRA = [(name, .5) for name in CORE[1:4]] + [
    (name, 1.) for name in ("gradual", "relevant-spread", "irrelevant-mean", "sign-all", "sign-leading")
]
BREAK = 2021


def simulate_panel(scenario, severity, entities, seed):
    rng = np.random.default_rng(seed)
    years = np.arange(2008, 2025)
    features = [f"x{i:02d}" for i in range(41)]
    values = rng.normal(size=(len(years), entities, len(features)))
    for i in range(1, len(years)):
        values[i] = .7 * values[i - 1] + np.sqrt(1 - .7**2) * values[i]
    copies = np.array([0, 1, 2, 3, 4, 0])
    values[:, :, 5:11] = .95 * values[:, :, copies] + np.sqrt(1 - .95**2) * values[:, :, 5:11]
    values += .1 * np.arange(len(years))[:, None, None]
    drift = (years >= BREAK).astype(float) * severity
    if scenario == "gradual":
        drift *= (years - BREAK + 1).clip(0, 4) / 4
    if scenario == "relevant-spread":
        means = values[:, :, 0].mean(axis=1, keepdims=True)
        values[:, :, 0] = means + (values[:, :, 0] - means) * (1 + drift[:, None])
    if scenario == "irrelevant-mean":
        values[:, :, 20:30] += 2 * drift[:, None, None]
    if scenario == "calendar":
        values[:, :, -1] = (years - years[0])[:, None] / 10

    def effects(indices):
        inputs = values[:, :, indices].copy()
        inputs[:, :, 0] += .5 * np.tanh(inputs[:, :, 0])
        return inputs

    weights = np.array([2., 1.5, 1., .75, .5])
    original = effects(slice(0, 5))
    baseline = original @ weights
    alternative = baseline
    if scenario == "rank":
        alternative = original @ weights[::-1]
    elif scenario == "magnitude":
        alternative = original[:, :, 0] * weights.sum()
    elif scenario in ("mixed", "gradual"):
        alternative = effects(slice(11, 16)) @ weights
    elif scenario == "sign-all":
        alternative = -baseline
    elif scenario == "sign-leading":
        alternative = baseline - 2 * (original[:, :, :2] @ weights[:2])
    elif scenario == "calendar":
        alternative = baseline + 3
    target = baseline + drift[:, None] * (alternative - baseline) + rng.normal(0, .5, baseline.shape)
    panel = pd.DataFrame(values.reshape(-1, len(features)), columns=features)
    panel["YEAR"] = np.repeat(years, entities)
    panel["SNL_INSTN_KEY"] = np.tile(np.arange(entities), len(years))
    panel["response"] = target.ravel()
    return panel, features


def threshold_actions(p):
    return np.select(
        [p.le(.05), p.le(.10), p.notna()],
        ["revalidate", "queue", "log"], default="unavailable",
    )


def policy_actions(scores, detectors):
    policies = {col.removesuffix("_action"): scores[col] for col in scores if col.endswith("_action")}
    for name in ("cosine", "ssi", "ndcg"):
        policies[f"calibrated_{name}"] = threshold_actions(scores[f"{name}_p"])
    policies["split_half"] = np.where(scores["weighted_split_half_p"].le(.05), "revalidate", "log")
    policies["either_null"] = np.where(
        scores["weighted_split_half_p"].le(.05), "revalidate", scores["weighted_composite_action"],
    )
    policies["always"] = "revalidate"
    for name in ("explanation", "input"):
        flags = detectors.set_index("year")[f"{name}_relative_alert"].reindex(scores["year"])
        policies[f"{name}_relative"] = np.where(flags.fillna(False), "revalidate", "log")
    return pd.DataFrame({"year": scores["year"], **policies}).melt(
        id_vars="year", var_name="policy", value_name="action",
    )


def history_cost_components(actions, first_drift, queue_cost=.25):
    decisions = actions.sort_values("year").reset_index(drop=True)
    cost = decisions["action"].map({"revalidate": 1., "queue": queue_cost}).fillna(0).sum()
    onset = np.flatnonzero(decisions["year"].ge(first_drift)) if first_drift is not None else []
    if not len(onset):
        return cost, 0
    first = onset[0]
    effects = [i + (action == "queue") for i, action in enumerate(decisions["action"])
               if i >= first and action in ("queue", "revalidate")]
    return cost, min([len(decisions), *effects]) - first


def summarize(histories):
    reports, costs = [], []
    group_keys = ["stage", "scenario", "severity", "policy"]
    for keys, group in histories.groupby(group_keys):
        stage, scenario, severity, policy = keys
        record = dict(zip(group_keys, keys))
        active = group["action"].isin(["queue", "revalidate"])
        history_active = active.groupby(group["replicate"]).any()
        drift_free = scenario in ("none", "irrelevant-mean")
        first = None if drift_free else BREAK + 1
        detection_year = BREAK if policy == "accuracy" else BREAK + 1
        on_time = active & group["year"].between(detection_year, BREAK + 2)
        interval = binomtest(int(active.sum()), len(active)).proportion_ci() if drift_free else None
        reports.append(dict(
            record, false_alarms_per_cycle=active.mean() if drift_free else np.nan,
            false_alarm_ci_low=interval.low if interval else np.nan,
            false_alarm_ci_high=interval.high if interval else np.nan,
            escalation_rate=group["action"].eq("revalidate").mean(),
            histories_with_action=history_active.mean(),
            detected=on_time.groupby(group["replicate"]).any().mean() if not drift_free else np.nan,
            detected_first_two=(active & group["year"].between(BREAK+1, BREAK+2))
            .groupby(group["replicate"]).any().mean() if not drift_free else np.nan,
        ))
        action_cost, stale_cycles = np.mean([
            history_cost_components(rows, first) for _, rows in group.groupby("replicate")
        ], axis=0)
        for rho in np.geomspace(.1, 10, 21):
            costs.append(dict(record, stale_cost=rho,
                              expected_cost=action_cost + rho * stale_cycles))
    return pd.DataFrame(reports), pd.DataFrame(costs)


def confirmation(histories):
    frame = histories.loc[histories["stage"].eq("confirmation")]
    names = ["js_similarity", "weighted_composite"]
    active = frame.assign(active=frame["action"].isin(["queue", "revalidate"]))
    masks = {
        "false_alarms": active["scenario"].eq("none"),
        "pooled_detection": active["scenario"].isin(["rank", "magnitude"]) & active["year"].between(2022, 2023),
        **{name: active["scenario"].eq(name) & active["year"].between(2022, 2023) for name in CORE[1:]},
    }
    rows = []
    for endpoint, mask in masks.items():
        keys = ["scenario", "replicate", "policy"] + (["year"] if endpoint == "false_alarms" else [])
        pair = active.loc[mask].groupby(keys)["active"].any().unstack("policy")[names].dropna()
        js, weighted = (pair[name].astype(bool) for name in names)
        left, right = int((js & ~weighted).sum()), int((weighted & ~js).sum())
        p_value = binomtest(left, left + right).pvalue if left + right else 1.
        upper = binomtest(int(js.sum()), len(js)).proportion_ci().high
        rows.append(dict(endpoint=endpoint, js_rate=js.mean(), weighted_rate=weighted.mean(),
                         js_only=left, weighted_only=right, p_exact=p_value, js_ci_upper=upper))
    result = pd.DataFrame(rows)
    detection = result.iloc[1]
    result["recommend_js"] = result.iloc[0]["js_ci_upper"] <= .05 and not (
        detection["js_rate"] < detection["weighted_rate"] and detection["p_exact"] < .05
    )
    return result


def run_benchmark(output: Path, stages, seed, *, smoke=False):
    factory = partial(xgboost_model, n_estimators=8 if smoke else 150)
    entities = 24 if smoke else 300
    repeats, splits = (1, 1) if smoke else (20, 20)
    jobs = {
        "selection": [(name, 1., 18) for name in CORE],
        "held-out": [(name, 1., 100) for name in CORE] + [(name, level, 50) for name, level in EXTRA],
        "confirmation": [(name, 1., 100) for name in CORE],
    }
    planned = []
    for stage in stages:
        for cell, (name, level, count) in enumerate(jobs[stage]):
            for replicate in range(1 if smoke else count):
                planned.append(dict(stage=stage, scenario=name, severity=level, replicate=replicate,
                                    seed=int(np.random.SeedSequence([seed, list(jobs).index(stage), cell, replicate])
                                             .generate_state(1)[0])))
    write_table(pd.DataFrame(planned), output / "benchmark_plan.csv")
    (output / "confirmation_rule.txt").write_text(
        "Recommend JS if its exact upper 95% false-alarm bound is at most 0.05 and its "
        "paired rank/magnitude detection is not significantly lower (two-sided exact McNemar, alpha=0.05).\n",
        encoding="utf-8",
    )
    history = []
    checkpoints = output / "replicates"
    checkpoints.mkdir(exist_ok=True)
    for job in planned:
        stage, scenario, severity, replicate, job_seed = job.values()
        print(f"{stage}: {scenario} ({severity:g}), replicate {replicate + 1}", flush=True)
        panel, features = simulate_panel(scenario, severity, entities, job_seed)
        scores, _, _ = evaluate(panel, features, "response", 5, factory, repeats, splits, job_seed)
        shifts = shift_detectors(panel, features, "response", 5, factory, 0, job_seed)
        result = policy_actions(scores, shifts).assign(**job)
        write_table(result, checkpoints / f"{stage}-{scenario}-{severity:g}-{replicate:03d}.csv")
        history.append(result)
    histories = pd.concat(history, ignore_index=True)
    summary, costs = summarize(histories)
    write_table(histories, output / "benchmark_actions.csv")
    write_table(summary, output / "benchmark_summary.csv")
    write_table(costs, output / "expected_policy_cost.csv")
    timing = histories.assign(active=histories["action"].isin(["queue", "revalidate"]))
    timing = timing.groupby(["stage","scenario","severity","policy","year"], as_index=False)["active"].mean()
    write_table(timing, output / "alert_timing.csv")
    if "confirmation" in stages:
        write_table(confirmation(histories), output / "paired_confirmation.csv")
    benchmark_figures(summary, timing, costs, output)
