"""Risk direction and monotonicity profiles by credit grade."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D


def plot_risk_driver_profiles(
    train: pd.DataFrame,
    drivers: Sequence[str],
    *,
    order: Sequence[str],
    target: str = "SPR",
    save_path=None,
) -> tuple[Figure, pd.DataFrame]:
    """Plot boxplots and grade means in lowest-to-highest credit grade order."""
    candidates = list(dict.fromkeys(drivers))
    grades = list(order)
    if not candidates or len(set(grades)) != len(grades) or len(grades) < 2:
        raise ValueError("Provide at least one driver and two distinct ordered grades.")
    if not train[target].dropna().isin(grades).all():
        raise ValueError("The grade order must include every observed grade.")

    samples = [train.loc[train[target].eq(grade), candidates] for grade in grades]
    means = pd.DataFrame(
        [sample.mean().to_numpy(dtype=float, na_value=np.nan) for sample in samples],
        index=grades,
        columns=candidates,
    )
    endpoint_change = means.iloc[-1] - means.iloc[0]
    direction = np.select(
        [endpoint_change.isna(), endpoint_change.gt(0), endpoint_change.lt(0)],
        ["Unavailable", "Positive", "Negative"],
        default="Flat",
    )
    changes = means.diff().iloc[1:]
    nondecreasing = changes.ge(0).all()
    nonincreasing = changes.le(0).all()
    trend = np.select(
        [means.isna().any(), nondecreasing & nonincreasing, nondecreasing, nonincreasing],
        ["Incomplete", "Flat", "Nondecreasing", "Nonincreasing"],
        default="Non-monotonic",
    )
    summary = means.T.rename_axis("Risk driver")
    summary["Endpoint direction"] = direction
    summary["Mean trend"] = trend

    n_rows = (len(candidates) + 1) // 2
    fig, axes = plt.subplots(
        n_rows, 2, figsize=(11.5, 2.65 * n_rows + 0.85), layout="constrained", squeeze=False
    )
    positions = np.arange(1, len(grades) + 1)
    tick_labels = [f"{grade}\n{position}" for grade, position in zip(grades, positions)]
    mean_style = {"color": "#A44021", "marker": "o", "markersize": 3.5, "linewidth": 1.6}
    median_color = "#204E68"

    for ax, driver in zip(axes.flat, candidates):
        ax.boxplot(
            [sample[driver].dropna().to_numpy() for sample in samples],
            positions=positions,
            widths=0.52,
            patch_artist=True,
            manage_ticks=False,
            boxprops={"facecolor": "#CBDCE6", "edgecolor": "#607F91"},
            medianprops={"color": median_color, "linewidth": 1.5},
            whiskerprops={"color": "#607F91"},
            capprops={"color": "#607F91"},
            flierprops={"marker": ".", "markersize": 2, "markeredgecolor": "#607F91", "alpha": 0.20},
        )
        ax.plot(positions, means[driver], zorder=3, **mean_style)
        ax.set_xticks(positions, labels=tick_labels)
        ax.set_xlim(0.5, len(grades) + 0.5)
        ax.set_title(driver, loc="left", fontsize=11, fontweight="bold")
        ax.tick_params(labelsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E2E8EC", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)

    for ax in list(axes.flat)[len(candidates):]:
        ax.remove()

    fig.suptitle(
        "Risk Driver Profiles by Credit Grade", x=0.055, ha="left", fontsize=16, fontweight="bold"
    )
    fig.supxlabel(f"{target} credit grade", fontsize=10)
    fig.supylabel("Capped risk driver value", fontsize=10)
    fig.legend(handles=[
        Line2D([], [], label="Mean", **mean_style),
        Line2D([], [], label="Median", color=median_color, linewidth=1.5),
    ], loc="outside upper right", ncols=2, frameon=False)

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, summary
