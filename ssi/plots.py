import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def save_plots(scores, metrics, directory):
    directory.mkdir(parents=True, exist_ok=True)
    charts = (
        (scores, "js_similarity", "Jensen-Shannon similarity", "similarity.png"),
        (metrics, "rmse", "Out-of-sample prediction error", "rmse.png"),
    )
    for frame, metric, title, filename in charts:
        if frame.empty:
            continue
        fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
        for (target, width), rows in frame.groupby(["target", "window"]):
            ax.plot(rows["year"], rows[metric], marker="o", label=f"{target} / {width} years")
        ax.set(title=title, xlabel="Test year", ylabel=metric.upper())
        if metric == "js_similarity":
            ax.set_ylim(0, 1.04)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.savefig(directory / filename, dpi=160)
        plt.close(fig)

    if "js_similarity_p" not in scores:
        return
    for width, rows in scores.groupby("window"):
        targets = list(rows.groupby("target"))
        fig, axes = plt.subplots(2, len(targets), figsize=(11, 6), squeeze=False,
                                 sharex="col", layout="constrained")
        for column, (target, values) in enumerate(targets):
            similarity, calibration = axes[:, column]
            for metric, label in (
                ("js_similarity", "Jensen-Shannon"),
                ("weighted_rank", "Weighted rank"),
                ("cosine", "Cosine"),
                ("weighted_composite", "Weighted composite"),
            ):
                similarity.plot(values["year"], values[metric], marker=".", label=label)
                calibration.plot(values["year"], values[f"{metric}_p"], marker=".")
            similarity.set(title=target, ylabel="Agreement", ylim=(0, 1.04))
            similarity.legend(fontsize=8)
            calibration.axhline(0.05, color="0.5", linestyle="--", label="Revalidate")
            calibration.axhline(0.10, color="0.5", linestyle=":", label="Queue")
            calibration.set(xlabel="Test year of later model", ylabel="Permutation p-value",
                            yscale="log", ylim=(None, 1.1))
            calibration.legend(fontsize=8)
        fig.suptitle(f"Calibration with a {width}-year window")
        fig.savefig(directory / f"calibration-w{width}.png", dpi=160)
        plt.close(fig)
