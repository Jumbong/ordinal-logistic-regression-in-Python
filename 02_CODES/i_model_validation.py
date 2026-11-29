"""Confusion matrices and replication rates for the selected ordinal model."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

from h_model_selection import SearchData, _fit_ordered


def validate_rating_replication(
    search: SearchData, drivers: Sequence[str]
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Fit on Train and evaluate the most probable rating on all three splits."""
    positions = [search.drivers.index(driver) for driver in drivers]
    predictors = [features[:, positions] for features in search.predictors]
    fit = _fit_ordered(search.observed[0], predictors[0])
    n_grades = len(search.grades)
    grades = list(reversed(search.grades))
    matrices = {}
    rates = {}

    for name, features, observed in zip(
        ("Train", "Test", "OOT"), predictors, search.observed, strict=True
    ):
        predicted = fit.model.predict(fit.params, exog=features).argmax(axis=1)
        counts = np.bincount(n_grades * observed + predicted, minlength=n_grades**2)
        ordered_counts = counts.reshape(n_grades, n_grades)[::-1, ::-1]
        matrix = pd.DataFrame(ordered_counts, index=grades, columns=grades)
        matrix["Total"] = matrix.sum(axis=1)
        matrix.loc["Total"] = matrix.sum()
        matrices[name] = matrix.rename_axis(index="Observed rating", columns="Predicted rating")

        errors = np.abs(observed - predicted)
        rates[name] = [(errors <= notch).mean() for notch in range(4)]

    index = pd.Index(
        ["Exact match", "Within 1 notch", "Within 2 notches", "Within 3 notches"],
        name="Replication rate",
    )
    return matrices, pd.DataFrame(rates, index=index)


def plot_rating_confusion_matrices(
    matrices: dict[str, pd.DataFrame], *, save_path=None
) -> Figure:
    """Plot observed and predicted counts with shading by absolute grade error."""
    palette = ["#25536A", "#B9D4E0", "#DCE9EF", "#EFF4F7", "#FFFFFF", "#E8ECF0"]
    figure, axes = plt.subplots(1, len(matrices), figsize=(5.3 * len(matrices), 5.75), squeeze=False)
    figure.subplots_adjust(left=0.055, right=0.987, top=0.755, bottom=0.135, wspace=0.22)
    figure.suptitle(
        "Credit Rating Confusion Matrices", x=0.055, y=0.975, ha="left", fontsize=19, fontweight="bold"
    )

    for axis, (name, matrix) in zip(axes.flat, matrices.items(), strict=True):
        n_grades = len(matrix) - 1
        positions = np.arange(n_grades + 1)
        distances = np.minimum(np.abs(positions[:, None] - positions), 4)
        distances[-1, :] = 5
        distances[:, -1] = 5
        axis.imshow(distances, cmap=ListedColormap(palette), vmin=-0.5, vmax=5.5)
        labels = [
            f"{grade}\n{n_grades - i}" for i, grade in enumerate(matrix.index[:-1])
        ] + ["Total"]
        axis.set_xticks(positions, labels=labels)
        axis.set_yticks(positions, labels=labels)
        axis.xaxis.tick_top()
        axis.xaxis.set_label_position("top")
        axis.set_xlabel("Predicted rating", labelpad=6)
        axis.set_title(f"{name}  ·  n = {matrix.iat[-1, -1]:,}", loc="left", y=1.18, fontweight="bold")
        axis.tick_params(axis="both", which="both", length=0, pad=5, labelsize=9)
        axis.get_xticklabels()[-1].set_fontweight("bold")
        axis.get_yticklabels()[-1].set_fontweight("bold")
        axis.set_xticks(positions - 0.5, minor=True)
        axis.set_yticks(positions - 0.5, minor=True)
        axis.grid(which="minor", color="#CBD5DC", linewidth=0.5)
        axis.spines[:].set_visible(False)

        for (row, column), count in np.ndenumerate(matrix.to_numpy()):
            band = distances[row, column]
            color = "#FFFFFF" if band == 0 else "#1F3440" if count else "#788993"
            axis.text(
                column, row, f"{count:,}", ha="center", va="center", color=color,
                fontsize=9.5, fontweight="bold" if band in (0, 5) else "normal",
            )

    axes[0, 0].set_ylabel("Observed rating", labelpad=9)
    legend = [
        Patch(facecolor=color, edgecolor="#B4C3CC", label=label)
        for color, label in zip(
            palette[:5], ("Exact", "1 notch", "2 notches", "3 notches", "More than 3"), strict=True
        )
    ]
    figure.legend(
        handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.025), ncols=5,
        frameon=False, title="Absolute rating difference",
    )
    if save_path is not None:
        figure.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    return figure


def signed_replication_tables(
    matrices: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Group predicted minus observed grade for each split."""
    tables = {}
    for name, matrix in matrices.items():
        counts = matrix.drop(index="Total", columns="Total").to_numpy()
        positions = np.arange(len(counts))
        # Both axes run from the highest to the lowest grade.
        signed_errors = positions[:, None] - positions
        bins = np.clip(signed_errors, -3, 3) + 3
        observations = np.zeros(7, dtype=np.int64)
        np.add.at(observations, bins.ravel(), counts.ravel())
        tables[name] = pd.DataFrame(
            {"Observations": observations, "Share": observations / observations.sum()},
            index=pd.Index(["≤ −3", "−2", "−1", "0", "+1", "+2", "≥ +3"], name="Notches"),
        )
    return tables


def plot_signed_replication_tables(
    tables: dict[str, pd.DataFrame], rates: pd.DataFrame, *, save_path=None
) -> Figure:
    """Show signed grade errors beside cumulative absolute-error rates."""
    ink = "#1F3440"
    line = "#D0DAE0"
    shades = ["#F5F8FA", "#DCE9EF", "#B9D4E0", "#25536A"]
    edges = [0, 0.205, 0.315, 0.455, 0.565, 0.71, 0.855, 1]
    centers = [(left + right) / 2 for left, right in zip(edges, edges[1:])]
    headers = ["State", "Notches", "Observations", "% obs", "Within 1 notch", "Within 2 notches", "Within 3 notches"]

    figure, axes = plt.subplots(len(tables), 1, figsize=(11, 3.45 * len(tables)), squeeze=False)
    figure.subplots_adjust(left=0.035, right=0.965, top=0.935, bottom=0.06, hspace=0.16)
    figure.suptitle("Credit Rating Replication", x=0.035, y=0.977, ha="left", fontsize=19, fontweight="bold", color=ink)

    for axis, (name, table) in zip(axes.flat, tables.items(), strict=True):
        axis.set(xlim=(0, 1), ylim=(0, 9))
        axis.set_axis_off()
        axis.text(0, 8.45, f"{name}  ·  n = {table['Observations'].sum():,}", fontsize=13, fontweight="bold", color=ink)
        axis.add_patch(Rectangle((0, 7), 1, 1, facecolor=ink))
        for x, header in zip(centers, headers, strict=True):
            x = 0.013 if header == "State" else x
            axis.text(x, 7.5, header, ha="left" if header == "State" else "center", va="center",
                      fontsize=9.5, fontweight="bold", color="white")

        for y, label in [(5.5, "Underestimation"), (3.5, "Replication"), (1.5, "Overestimation")]:
            axis.text(0.013, y, label, va="center", fontsize=11, fontweight="bold", color=ink)

        for row, (notches, count, share) in enumerate(table.itertuples()):
            y = 6 - row
            shade = shades[3 - abs(row - 3)]
            axis.add_patch(Rectangle((edges[1], y), edges[4] - edges[1], 1, facecolor=shade))
            for x, value in zip(centers[1:4], (notches, f"{count:,}", f"{share:.2%}"), strict=True):
                axis.text(x, y + 0.5, value, ha="center", va="center", fontsize=11,
                          color="white" if row == 3 else ink,
                          fontweight="bold" if row == 3 else "normal")
            axis.hlines(y, 0 if row in (2, 3, 6) else edges[1], edges[4], colors=line, linewidth=0.65)

        for column, (label, bottom, height, color) in enumerate(
            [("Within 1 notch", 2, 3, shades[2]), ("Within 2 notches", 1, 5, shades[1]),
             ("Within 3 notches", 3, 1, shades[0])], start=4
        ):
            axis.add_patch(Rectangle((edges[column], bottom), edges[column + 1] - edges[column],
                                     height, facecolor=color, edgecolor=line, linewidth=0.65))
            axis.text(centers[column], 3.5, f"{rates.at[label, name]:.2%}", ha="center", va="center",
                      fontsize=11, fontweight="bold", color=ink)
        axis.add_patch(Rectangle((0, 0), 1, 7, fill=False, edgecolor=line, linewidth=0.65, clip_on=False))

    figure.text(0.035, 0.027, "Signed error = predicted grade − observed grade. Cumulative rates use the original errors before grouping.",
                fontsize=9.5, color="#526672")
    if save_path is not None:
        figure.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    return figure
