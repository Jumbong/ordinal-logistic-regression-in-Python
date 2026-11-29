import numpy as np
import pandas as pd


DEVELOPMENT_PERIOD = (1985, 2010)
OOT_PERIOD = (2011, 2013)


def _period_masks(df, date_col):
    years = pd.to_datetime(df[date_col]).dt.year.rename("Year")
    development = years.between(*DEVELOPMENT_PERIOD)
    oot = years.between(*OOT_PERIOD)
    if not (development | oot).all():
        raise ValueError("All observations must have a date between 1985 and 2013.")
    return years, development, oot


def _strata(development, years, target_col, sector_col):
    return development.groupby(
        [target_col, sector_col, years], sort=False, observed=True, dropna=False
    )


def stratification_counts(
    df: pd.DataFrame,
    *,
    target_col: str = "SPR",
    sector_col: str = "gsector",
    date_col: str = "datadate_eoy",
) -> pd.Series:
    """Count development observations in each rating, sector, and year stratum."""
    years, development, _ = _period_masks(df, date_col)
    return (
        _strata(df.loc[development], years.loc[development], target_col, sector_col)
        .size()
        .sort_values(kind="stable")
        .rename("Observations")
    )


def _allocate_test_counts(sizes, test_size, rng):
    requested = round(sizes.sum() * test_size)
    minimum = (sizes > 1).astype(int)
    maximum = sizes - 1
    if requested == 0 or not minimum.sum() <= requested <= maximum.sum():
        raise ValueError(
            f"The requested {requested} test rows cannot keep singleton strata in "
            "training and represent every other stratum in both sets."
        )

    quota = sizes * test_size
    counts = np.floor(quota).astype(int).clip(minimum, maximum)
    remaining = requested - counts.sum()
    while remaining:
        step = 1 if remaining > 0 else -1
        eligible = counts < maximum if step == 1 else counts > minimum
        candidates = rng.permutation(np.flatnonzero(eligible))
        priority = step * (quota[candidates] - counts[candidates])
        selected = candidates[np.argsort(-priority, kind="stable")[:abs(remaining)]]
        counts[selected] += step
        remaining -= step * selected.size
    return counts


def split_data(
    df: pd.DataFrame,
    *,
    target_col: str = "SPR",
    sector_col: str = "gsector",
    date_col: str = "datadate_eoy",
    test_size: float = 0.30,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return train, test, and OOT data with original columns and row values.

    Stratify 1985–2010 by rating, sector, and calendar year. Keep singleton
    strata in training and reserve all supplied 2011–2013 rows for OOT.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    years, development_mask, oot_mask = _period_masks(df, date_col)
    development = df.loc[development_mask]
    groups = _strata(development, years.loc[development_mask], target_col, sector_col)
    stratum_ids = groups.ngroup().to_numpy(dtype=np.intp)

    rng = np.random.default_rng(random_state)
    test_counts = _allocate_test_counts(np.bincount(stratum_ids), test_size, rng)

    # Randomize rows within each stratum, then take its allocated test count.
    shuffled = rng.permutation(len(development))
    shuffled_strata = stratum_ids[shuffled]
    position_in_stratum = pd.Series(shuffled_strata).groupby(shuffled_strata).cumcount()
    is_test = np.zeros(len(development), dtype=bool)
    is_test[shuffled] = position_in_stratum.to_numpy() < test_counts[shuffled_strata]

    return (
        development.iloc[~is_test].copy(),
        development.iloc[is_test].copy(),
        df.loc[oot_mask].copy(),
    )
