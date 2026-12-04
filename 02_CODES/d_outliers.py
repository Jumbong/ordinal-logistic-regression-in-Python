import pandas as pd


def fit_outlier_caps(train: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Estimate IQR fences and replacement percentiles from training data."""
    quantiles = train.loc[:, columns].quantile([0.025, 0.25, 0.75, 0.975])
    if quantiles.isna().any(axis=None):
        raise ValueError("Every risk driver must have valid training quantiles.")

    q1 = quantiles.loc[0.25]
    q3 = quantiles.loc[0.75]
    iqr = q3 - q1
    return pd.DataFrame({
        "lower_fence": q1 - 1.5 * iqr,
        "upper_fence": q3 + 1.5 * iqr,
        "lower_cap": quantiles.loc[0.025],
        "upper_cap": quantiles.loc[0.975],
    }).rename_axis("Risk driver")


def apply_outlier_caps(df: pd.DataFrame, caps: pd.DataFrame) -> pd.DataFrame:
    """Replace values outside the fitted IQR fences with the fitted caps."""
    values = df.loc[:, caps.index].astype(float)
    below_fence = values.lt(caps["lower_fence"], axis="columns")
    above_fence = values.gt(caps["upper_fence"], axis="columns")
    capped = values.mask(below_fence, caps["lower_cap"], axis="columns")
    capped = capped.mask(above_fence, caps["upper_cap"], axis="columns")

    result = df.copy()
    result[caps.index] = capped
    return result
