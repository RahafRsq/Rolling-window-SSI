"""Render experiment summaries from run outputs."""

from .plots import plt


def benchmark_figures(summary, timing, costs, output):
    stage = "held-out" if "held-out" in set(summary["stage"]) else summary["stage"].iloc[0]
    results = summary.loc[summary["stage"].eq(stage) & summary["severity"].eq(1)]
    policies = ["js_similarity", "weighted_composite", "split_half", "accuracy",
                "fixed", "ndcg", "explanation_relative", "input_relative"]
    names = {
        "js_similarity": "Calibrated Jensen–Shannon", "weighted_composite": "Calibrated composite",
        "split_half": "Split half", "accuracy": "Accuracy", "fixed": "Fixed thresholds",
        "ndcg": "NDCG < 0.9", "explanation_relative": "Explanation shift",
        "input_relative": "Input shift", "always": "Always revalidate",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    false = results.loc[results["scenario"].eq("none")].set_index("policy").reindex(policies)
    axes[0].errorbar(false["false_alarms_per_cycle"], [names[p] for p in policies],
                     xerr=[(false["false_alarms_per_cycle"] - false["false_alarm_ci_low"]).clip(lower=0),
                           (false["false_alarm_ci_high"] - false["false_alarms_per_cycle"]).clip(lower=0)],
                     fmt="o")
    axes[0].set(xlabel="False alarms per cycle", title="Drift-free histories")
    detections = results.pivot(index="scenario", columns="policy", values="detected_first_two")
    detections.reindex(index=["rank", "magnitude", "mixed", "calendar"], columns=policies).rename(
        columns=names,
    ).plot.bar(ax=axes[1], rot=0, legend=False)
    axes[1].set(ylabel="Detected within two cycles", ylim=(0, 1.05), xlabel="")
    axes[1].legend(fontsize=7)
    fig.savefig(output / "false-alarms-and-detection.png", dpi=160)
    plt.close(fig)

    for table, scenarios, chosen, value, filename, xlabel, ylabel in (
        (timing, ["magnitude","rank","gradual"], policies[:4], "active",
         "alert-timing.png", "Later test year", "Share acting"),
        (costs, ["rank","magnitude","none"], [*policies[:2], *policies[3:7], "always"], "expected_cost",
         "policy-cost.png", "Cost per stale cycle", "Expected cost"),
    ):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharey=True)
        for ax, scenario in zip(axes, scenarios):
            for policy in chosen:
                subset = table.loc[table["stage"].eq(stage) & table["scenario"].eq(scenario) &
                                   table["severity"].eq(1) & table["policy"].eq(policy)]
                if subset.empty:
                    continue
                if value == "active":
                    ax.plot(subset["year"], subset[value], marker=".", label=names[policy])
                else:
                    ax.loglog(subset["stale_cost"], subset[value].where(subset[value].gt(0)),
                              label=names[policy])
            ax.set(title=scenario.replace("-", " ").title(), xlabel=xlabel)
        axes[0].set_ylabel(ylabel)
        axes[0].legend(fontsize=7)
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)


def bank_action_figure(actions, output):
    panels = list(actions.groupby("target"))
    fig, axes = plt.subplots(1, len(panels), figsize=(12, 6), squeeze=False, layout="constrained")
    columns = {
        "js_similarity_action": "Calibrated Jensen–Shannon",
        "weighted_composite_action": "Calibrated composite",
        "split_half_adjusted": "Split half (adjusted)",
        "fixed_action": "Fixed boundaries", "ndcg_action": "NDCG < 0.9",
        "explanation_p_bh": "Explanation shift (adjusted)", "input_p_bh": "Input shift (adjusted)",
        "prediction_p_bh": "Prediction shift (adjusted)", "accuracy_action": "Accuracy",
    }
    for i, (target, values) in enumerate(panels):
        ax = axes[0, i]
        flags = [values[c].isin(["revalidate", "queue", True]).to_numpy() for c in columns]
        ax.imshow(flags, cmap="Greys", vmin=0, vmax=1, aspect="auto")
        ax.set(title=target, xlabel="Later test year")
        ax.set_xticks(range(len(values)), values["year"], rotation=90)
        ax.set_yticks(range(len(columns)), list(columns.values()) if i == 0 else [""] * len(columns))
    fig.savefig(output / "bank-monitor-actions.png", dpi=160)
    plt.close(fig)
