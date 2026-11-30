import matplotlib.pyplot as plt
import pandas as pd


SPR_ORDER = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC/C")


def summarize_panel(
    df: pd.DataFrame,
    firm_col: str = "gvkey",
    date_col: str = "datadate_eoy",
) -> pd.DataFrame:
    """Summarize a panel with one row per firm-year."""
    years = pd.to_datetime(df[date_col]).dt.year.dropna().astype(int)
    period = "—"
    if not years.empty:
        year_count = years.nunique()
        unit = "year" if year_count == 1 else "years"
        period = f"{years.min()}–{years.max()} ({year_count} {unit})"

    observations, variables = df.shape
    rows = [
        ("Period", period),
        ("Distinct firms", f"{df[firm_col].nunique():,}"),
        ("Firm-year observations", f"{observations:,}"),
        ("Variables", f"{variables:,}"),
    ]
    return pd.DataFrame(rows, columns=["Characteristic", "Value"])


def plot_target_distribution(
    df,
    target,
    title="Target variable distribution over the historical period",
    xlabel="Target variable",
    ylabel="Count",
    figsize=(14, 7),
    color="#595959",
    save_path=None,
    *,
    order=None,
):
    """Plot target counts, using the credit-rating order for SPR by default."""
    counts = df[target].value_counts()
    if order is None and target == "SPR" and counts.index.isin(SPR_ORDER).all():
        order = SPR_ORDER
    counts = counts.sort_index() if order is None else counts.reindex(order, fill_value=0)
    positions = range(len(counts))

    # Set up the figure
    fig, ax = plt.subplots(figsize=figsize)

    # Draw the bars
    ax.bar(
        positions,
        counts.values,
        color=color,
        edgecolor="#808080",
        linewidth=0.8,
        width=0.90
    )

    # Set the title and axis labels
    ax.set_title(title, fontsize=18, fontweight="bold", pad=20)
    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_ylabel(ylabel, fontsize=15)

    # Configure the axes
    ax.set_xticks(positions, labels=counts.index.astype(str))
    ax.tick_params(axis="x", labelrotation=90, labelsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_ylim(bottom=0)

    # Draw the grid behind the bars
    ax.set_axisbelow(True)
    ax.grid(
        True,
        axis="both",
        color="#D0D0D0",
        linestyle="-",
        linewidth=0.8
    )

    # Hide the plot borders
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout()

    # Export the figure when a path is provided
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()

    return fig, ax


def summarize_rating_changes(
    df: pd.DataFrame,
    order,
    target: str = "SPR",
    firm_col: str = "gvkey",
    date_col: str = "datadate_eoy",
    horizons=(1, 3, 5),
) -> pd.DataFrame:
    """Report the percentage of matched firm-year pairs by absolute rating change."""
    ratings = df[target]
    ranks = pd.Categorical(ratings, categories=order).codes
    if (ratings.notna() & (ranks == -1)).any():
        raise ValueError("The rating order must include every observed rating.")

    panel = pd.DataFrame({
        "firm": df[firm_col],
        "year": pd.to_datetime(df[date_col]).dt.year,
        "rank": ranks,
    })
    panel = panel.loc[panel["rank"] >= 0].dropna()

    labels = pd.Index([
        "Exactly 0 notches",
        "Exactly 1 notch",
        "Exactly 2 notches",
        "More than 2 notches",
    ], name="Absolute change")
    table = pd.DataFrame(index=labels)

    for horizon in horizons:
        future = panel.assign(year=panel["year"] - horizon)
        pairs = panel.merge(
            future,
            on=["firm", "year"],
            suffixes=("_start", "_end"),
            validate="one_to_one",
        )
        gaps = (pairs["rank_end"] - pairs["rank_start"]).abs().clip(upper=3)
        counts = gaps.value_counts().reindex(range(len(labels)), fill_value=0)
        column = f"{horizon} year" if horizon == 1 else f"{horizon} years"
        table[column] = counts.div(len(pairs)).mul(100).to_numpy()

    table.loc["Total"] = table.sum(min_count=1)
    return table
