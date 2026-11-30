import pandas as pd

def summarize_missing(values: pd.Series) -> pd.DataFrame:
    """Count missing values and report their percentage of all rows."""
    total = values.size
    missing = values.isna().sum()
    missing_pct = round(100 * missing / total, 2) if total else float("nan")

    return pd.DataFrame([{
        "Variable": values.name,
        "Total": total,
        "Non-missing": total - missing,
        "Missing": missing,
        "Missing (%)": missing_pct,
    }])


def missing_percentages(df: pd.DataFrame) -> pd.DataFrame:
    """Return the percentage of missing values in each column."""
    percentages = df.isna().mean().mul(100)
    return (
        percentages.sort_values(ascending=False, kind="stable")
        .rename_axis("Variable")
        .reset_index(name="Missing (%)")
    )
