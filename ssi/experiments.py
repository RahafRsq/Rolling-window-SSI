"""Run bank-panel experiments or the independent staged simulation."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from .benchmark import run_benchmark, threshold_actions
from .data import FEATURES, TARGETS, load_panel
from .detectors import shift_detectors
from .modeling import explain_windows, lightgbm_model, mlp_model, random_forest_model, xgboost_model
from .stability import MEASURES
from .experiment_runner import evaluate, output_directory, write_run, write_table
from .experiment_figures import bank_action_figure


def run_bank_experiments(path, directory, seed, smoke, targets):
    features = [f for f in FEATURES if f != "FIRM_AGE"]
    panel = load_panel(path, FEATURES, True)
    if smoke:
        years = sorted(panel["YEAR"].unique())[-8:]
        ids = panel["SNL_INSTN_KEY"].drop_duplicates().sample(
            n=min(48, panel["SNL_INSTN_KEY"].nunique()), random_state=seed,
        )
        panel = panel.loc[panel["YEAR"].isin(years) & panel["SNL_INSTN_KEY"].isin(ids)]
    factory = partial(xgboost_model, n_estimators=20) if smoke else xgboost_model
    widths = (5,) if smoke else range(3, 8)
    count = 1 if smoke else 200
    target_panel = panel.copy()
    target_panel[list(TARGETS)] -= panel.groupby("YEAR")[list(TARGETS)].transform("mean")
    bank_size = panel.groupby("SNL_INSTN_KEY")["TOTAL_ASSETS"].mean().dropna()
    large = bank_size.index[bank_size.ge(bank_size.median())]
    small = bank_size.index[bank_size.lt(bank_size.median())]
    windows, robustness, cohorts, agreement, changes, burdens, banks = [], [], [], [], [], [], []
    yearly = panel.groupby("YEAR")["INT_BURDEN"].mean().rename("mean_interest_burden")
    overall = panel["INT_BURDEN"].var(ddof=0)
    between = panel["YEAR"].map(yearly).loc[panel["INT_BURDEN"].notna()].var(ddof=0)
    yearly.to_csv(directory / "interest_burden_by_year.csv")
    write_table(pd.DataFrame([{
        "entities": len(bank_size), "median_mean_assets": bank_size.median(),
        "interest_burden_between_year_variance_share": between / overall if overall else np.nan,
    }]), directory / "panel_diagnostics.csv")
    write_table(panel.groupby("YEAR")["FIRM_AGE"].agg(["nunique", "std"]).reset_index(),
                directory / "firm_age_calendar_screen.csv")

    for target in targets:
        def run(name, data, selected, model, width, permutations, splits=0, mode="path"):
            print(f"{target}: {name}, window {width}", flush=True)
            result = evaluate(data, selected, target, width, model, permutations, splits, seed, mode=mode)
            write_run(*result, directory / target / name, target, width)
            return result

        for width in widths:
            scores, metrics, audit = run(f"primary-w{width}", panel, features, factory, width, count, count)
            windows.append(dict(
                target=target, window=width, transitions=len(scores), mean_r2=metrics["r2"].mean(),
                **{f"{measure}_{key}": value for measure in ("weighted_composite", "js_similarity")
                   for key, value in (
                       ("minimum", scores[measure].min()),
                       ("later_year", lowest_year(scores.set_index("year")[measure])),
                   )},
            ))
            if width != 5:
                continue
            shifts = shift_detectors(panel, features, target, width, factory, count, seed)
            write_table(shifts, directory / target / "shift_detectors.csv")
            for measure in MEASURES:
                robustness.append(transition_summary(scores, target, measure, measure))
            actions = scores[["year", *[col for col in scores if col.endswith("_action")]]].copy()
            actions["split_half_significant"] = scores["split_half_p"].le(.05)
            actions["split_half_adjusted"] = scores["split_half_p_bh"].le(.05)
            for column in [c for c in shifts if c.endswith(("_p_bh", "_relative_alert"))]:
                values = shifts.set_index("year")[column].reindex(actions["year"])
                flags = values.le(.05) if column.endswith("_p_bh") else values.fillna(False)
                actions[column] = flags.to_numpy()
            for column in actions.columns.drop("year"):
                values = actions[column]
                for action in ("queue", "revalidate") if column.endswith("_action") else (True,):
                    burdens.append(dict(target=target, monitor=column, action=action,
                                        transitions=int(values.eq(action).sum())))
            banks.append(actions.assign(target=target))
            for (start, end), rows in audit.groupby(["previous_year", "year"]):
                before, after = rows["previous_top_five"], rows["current_top_five"]
                changes.append(dict(target=target, previous_year=start, year=end,
                                    top_five_jaccard=(before & after).sum() / (before | after).sum()))

        variants = [
            ("lightgbm", panel, features, lightgbm_model, 100, "path"),
            ("random-forest", panel, features, random_forest_model, 50, "path"),
            ("mlp", panel, features, mlp_model, 20, "permutation"),
            ("interventional", panel, features, factory, 50, "interventional"),
            ("demeaned-target", target_panel, features, factory, 100, "path"),
            ("firm-age", panel, FEATURES, factory, 0, "path"),
        ]
        for name, data, selected, model, permutations, mode in variants:
            scores, _, audit = run(name, data, selected, model, 5, min(count, permutations), mode=mode)
            if permutations:
                robustness.append(transition_summary(scores, target, name, "weighted_composite"))
            if name == "interventional":
                path_vectors, _ = explain_windows(panel, features, target, 5, factory)
                alternative = audit.drop_duplicates(["year", "feature"])
                for year, values in alternative.groupby("year"):
                    current = values.set_index("feature")["current_mean_abs_shap"]
                    rank = spearmanr(dict(path_vectors)[year].loc[current.index], current).statistic
                    agreement.append(dict(target=target, year=year, spearman=rank))
                first_year = min(dict(path_vectors))
                first = audit.loc[audit["previous_year"].eq(first_year)].set_index("feature")["previous_mean_abs_shap"]
                rank = spearmanr(dict(path_vectors)[first_year].loc[first.index], first).statistic
                agreement.append(dict(target=target, year=first_year, spearman=rank))

        group_scores = []
        for name, members in (("smaller-banks", small), ("larger-banks", large)):
            scores, _, _ = run(name, panel.loc[panel["SNL_INSTN_KEY"].isin(members)],
                               features, factory, 5, 0)
            group_scores.append(scores.set_index("year")["weighted_composite"].rename(name))
        pairing = pd.concat(group_scores, axis=1).dropna()
        difference = pairing["larger-banks"] - pairing["smaller-banks"]
        p = (wilcoxon(difference).pvalue if difference.ne(0).any() else 1.) if len(difference) else np.nan
        cohorts.append(dict(target=target, pairs=len(pairing), signed_rank_p=p,
                            smaller_mean=pairing["smaller-banks"].mean(),
                            larger_mean=pairing["larger-banks"].mean(),
                            larger_lowest_year=lowest_year(group_scores[1])))
        write_table(pairing.reset_index(), directory / target / "size_cohort_transitions.csv")

    for name, records in (
        ("window_sensitivity", windows), ("robustness_summary", robustness),
        ("size_cohort_comparison", cohorts), ("attribution_method_agreement", agreement),
        ("top_five_overlap", changes), ("monitor_alert_burden", burdens),
    ):
        write_table(pd.DataFrame(records), directory / f"{name}.csv")
    actions = pd.concat(banks, ignore_index=True)
    write_table(actions, directory / "monitor_actions.csv")
    bank_action_figure(actions, directory)


def lowest_year(scores):
    valid = scores.dropna()
    return valid.idxmin() if len(valid) else np.nan


def transition_summary(scores, target, variant, measure):
    p = scores[f"{measure}_p"]
    actions = threshold_actions(p)
    match = scores["previous_year"].eq(2022) & scores["year"].eq(2023)
    matching = scores.loc[match]
    return dict(
        target=target, variant=variant, event_found=bool(match.any()),
        p_value=matching[f"{measure}_p"].iloc[0] if len(matching) else np.nan,
        adjusted_p=matching[f"{measure}_p_bh"].iloc[0] if len(matching) else np.nan,
        action=actions[match.to_numpy()][0] if match.any() else "unavailable",
        other_actions=int((np.isin(actions, ["queue", "revalidate"]) & ~match.to_numpy()).sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="experiment", required=True)
    bank = tasks.add_parser("bank", help="Run empirical variants on local bank data.")
    bank.add_argument("--input", type=Path, required=True)
    bank.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    benchmark = tasks.add_parser("benchmark", help="Run independent drift simulations.")
    benchmark.add_argument("--stages", nargs="+", choices=["selection", "held-out", "confirmation"],
                           default=["selection", "held-out", "confirmation"])
    for task in (bank, benchmark):
        task.add_argument("--output", type=Path, default=Path("runs"))
        task.add_argument("--seed", type=int, default=42)
        task.add_argument("--smoke", action="store_true", help="Run reduced settings to verify the workflow.")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if args.seed < 0:
        parser.error("Seed must be nonnegative.")
    if args.experiment == "bank":
        if args.input.resolve().is_relative_to(repo):
            parser.error("Keep the private input outside the repository.")
        try:
            import lightgbm
        except ImportError:
            parser.error("Install LightGBM for the bank-panel experiments: python -m pip install lightgbm")
    destination = output_directory(args.output / f"{args.experiment}-{'smoke' if args.smoke else 'full'}")
    if args.experiment == "bank":
        run_bank_experiments(args.input, destination, args.seed, args.smoke, args.targets)
    else:
        run_benchmark(destination, list(dict.fromkeys(args.stages)), args.seed, smoke=args.smoke)
    print(f"Experiment outputs saved to {destination}")


if __name__ == "__main__":
    main()
