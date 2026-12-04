from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logit
from scipy.stats import kruskal


def kruskal_wallis_screen(
    train: pd.DataFrame,
    drivers: Sequence[str],
    *,
    target: str = "SPR",
    alpha: float = 0.05,
) -> tuple[list[str], list[str], pd.DataFrame]:
    """Return significant drivers, non-significant drivers, and test details."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    labeled_train = train.dropna(subset=[target])
    groups = [group for _, group in labeled_train.groupby(target, observed=True)]
    if len(groups) < 2:
        raise ValueError("The target must contain at least two observed grades.")

    rows = []
    for driver in drivers:
        samples = [group[driver].dropna().to_numpy(dtype=float) for group in groups]
        observations = sum(sample.size for sample in samples)
        statistic = p_value = float("nan")

        if any(sample.size == 0 for sample in samples):
            decision = "Missing grade data"
        elif labeled_train[driver].nunique() < 2:
            decision = "Constant driver"
        else:
            statistic, p_value = kruskal(*samples)
            decision = "Significant" if p_value < alpha else "Not significant"

        rows.append((driver, observations, statistic, p_value, decision))

    results = pd.DataFrame(
        rows, columns=["Risk driver", "Observations", "H statistic", "P-value", "Decision"]
    )
    significant = results.loc[results["Decision"].eq("Significant"), "Risk driver"].tolist()
    non_significant = results.loc[results["Decision"].eq("Not significant"), "Risk driver"].tolist()
    return significant, non_significant, results


def spearman_redundancy_screen(
    train: pd.DataFrame,
    drivers: Sequence[str],
    kruskal_results: pd.DataFrame,
    *,
    threshold: float = 0.60,
) -> tuple[list[str], list[str], pd.DataFrame, pd.DataFrame]:
    """Return retained drivers, discarded drivers, correlations, and removal reasons.

    Consider drivers in descending Kruskal–Wallis H order. Break H ties by
    input order. Each removal is attributed to the first retained driver
    whose absolute Spearman correlation exceeds the threshold.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")

    candidates = list(dict.fromkeys(drivers))
    scores = kruskal_results.set_index("Risk driver", verify_integrity=True)
    h_statistics = scores.loc[candidates, "H statistic"]
    if h_statistics.isna().any():
        raise ValueError("Every candidate must have a valid Kruskal–Wallis H statistic.")

    correlations = train.loc[:, candidates].corr(method="spearman")
    retained = []
    discarded = []
    removals = []

    for driver in h_statistics.sort_values(ascending=False, kind="stable").index:
        with_retained = correlations.loc[driver, retained]
        conflicts = with_retained[with_retained.abs().gt(threshold)]
        if conflicts.empty:
            retained.append(driver)
            continue

        kept_driver = conflicts.index[0]
        discarded.append(driver)
        removals.append((
            driver,
            kept_driver,
            conflicts.iloc[0],
            h_statistics.loc[driver],
            h_statistics.loc[kept_driver],
        ))

    report = pd.DataFrame(removals, columns=[
        "Discarded driver",
        "Retained driver",
        "Spearman rho",
        "Discarded H statistic",
        "Retained H statistic",
    ])
    return retained, discarded, correlations, report


def vif_screen(
    train: pd.DataFrame,
    drivers: Sequence[str],
    *,
    threshold: float = 5.0,
) -> tuple[list[str], pd.DataFrame]:
    """Compute VIF jointly for the supplied drivers and return those below the threshold."""
    candidates = list(dict.fromkeys(drivers))
    values = train.loc[:, candidates].dropna().to_numpy(dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("VIF requires at least two complete rows with finite values.")

    varying = np.any(values != values[0], axis=0)
    centered = values[:, varying] - values[:, varying].mean(axis=0)
    # Centering accounts for the intercept. Scaling improves numerical conditioning.
    standardized = centered / np.linalg.norm(centered, axis=0)
    vif = np.full(len(candidates), np.nan)

    for index, column in enumerate(np.flatnonzero(varying)):
        response = standardized[:, index]
        predictors = np.delete(standardized, index, axis=1)
        coefficients = np.linalg.lstsq(predictors, response, rcond=None)[0]
        residuals = response - predictors @ coefficients
        residual_sum_of_squares = residuals @ residuals
        if residual_sum_of_squares <= np.finfo(float).eps:
            vif[column] = np.inf
        else:
            vif[column] = max(1.0, 1.0 / residual_sum_of_squares)

    results = pd.DataFrame({"Risk driver": candidates, "VIF": vif})
    results["Below threshold"] = results["VIF"].lt(threshold)
    results = results.sort_values("VIF", kind="stable", ignore_index=True)
    selected = results.loc[results["Below threshold"], "Risk driver"].tolist()
    return selected, results


def _ordinal_log_terms(parameters, features, grades, n_cutoffs):
    cutoffs = np.cumsum(parameters[:n_cutoffs])
    positive, negative = np.split(parameters[n_cutoffs:], 2)
    score = features @ (positive - negative)

    lower_cutoffs = np.r_[-np.inf, cutoffs][grades]
    upper_cutoffs = np.r_[cutoffs, np.inf][grades]
    lower = lower_cutoffs - score
    upper = upper_cutoffs - score
    gap_factor = -np.expm1(lower_cutoffs - upper_cutoffs)
    # Stable log of the difference between the two cumulative probabilities.
    log_probability = log_expit(upper) + log_expit(-lower) + np.log(gap_factor)
    return log_probability, lower, upper, gap_factor


def _ordinal_lasso_objective(parameters, features, grades, n_cutoffs, penalty):
    log_probability, lower, upper, gap_factor = _ordinal_log_terms(
        parameters, features, grades, n_cutoffs
    )
    loss = -log_probability.mean() + penalty * parameters[n_cutoffs:].sum()

    lower_slope = expit(lower)
    upper_slope = expit(-upper)
    gap_slope = 1 / gap_factor - 1
    lower_counts = np.bincount(grades, lower_slope + gap_slope, minlength=n_cutoffs + 1)
    upper_counts = np.bincount(grades, upper_slope + gap_slope, minlength=n_cutoffs + 1)
    cutoff_gradient = (lower_counts[1:] - upper_counts[:-1]) / len(grades)
    gap_gradient = np.cumsum(cutoff_gradient[::-1])[::-1]
    coefficient_gradient = (features.T @ (upper_slope - lower_slope)) / len(grades)
    gradient = np.r_[gap_gradient, penalty + coefficient_gradient, penalty - coefficient_gradient]
    return loss, gradient


def _initial_ordinal_parameters(grades, n_cutoffs, n_drivers):
    counts = np.bincount(grades, minlength=n_cutoffs + 1)
    if (counts == 0).any():
        raise ValueError("Every grade must appear in each fitting sample.")
    cutoffs = logit(counts.cumsum()[:-1] / counts.sum())
    return np.r_[cutoffs[0], np.diff(cutoffs), np.zeros(2 * n_drivers)]


def _fit_ordinal_lasso(features, grades, n_cutoffs, penalty, start):
    # Estimate positive and negative parts separately to fit the L1 penalty.
    bounds = [(None, None)] + [(1e-8, None)] * (n_cutoffs - 1)
    bounds += [(0, None)] * (2 * features.shape[1])
    fit = minimize(
        _ordinal_lasso_objective,
        start,
        args=(features, grades, n_cutoffs, penalty),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-11, "gtol": 1e-7},
    )
    if not fit.success:
        raise RuntimeError(f"Ordinal lasso convergence failed at penalty {penalty:g}: {fit.message}")
    return fit.x


def _feature_center_and_scale(features):
    center = features.mean(axis=0)
    scale = features.std(axis=0)
    return center, np.where(scale > 0, scale, 1)


def ordinal_lasso_screen(
    train: pd.DataFrame,
    drivers: Sequence[str],
    *,
    order: Sequence[str],
    target: str = "SPR",
    firm_col: str = "gvkey",
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[list[str], list[str], pd.DataFrame, pd.DataFrame]:
    """Select risk drivers with L1-penalized proportional-odds regression.

    Tune the penalty on complete training rows via firm-grouped cross-validation
    and the one-standard-error rule. Return selected and discarded drivers,
    standardized coefficients, and cross-validation results.
    """
    candidates = list(dict.fromkeys(drivers))
    n_cutoffs = len(order) - 1
    if not candidates or n_cutoffs < 1:
        raise ValueError("Provide at least one driver and two ordered grades.")

    training = train.loc[:, [target, firm_col, *candidates]].dropna()
    grades = pd.Categorical(training[target], categories=order, ordered=True).codes.astype(int)
    if (grades < 0).any():
        raise ValueError("The grade order must include every observed grade.")
    features = training[candidates].to_numpy(dtype=float)
    if not np.isfinite(features).all():
        raise ValueError("Ordinal lasso requires finite predictor values.")

    firm_ids, firms = pd.factorize(training[firm_col])
    if not 2 <= n_splits <= len(firms):
        raise ValueError("The number of folds must be between two and the number of firms.")
    rng = np.random.default_rng(random_state)
    fold_ids = (rng.permutation(len(firms)) % n_splits)[firm_ids]

    # The highest penalty can zero every slope on standardized features.
    penalties = np.geomspace(1.0, 1e-4, num=32)
    validation_loss = np.empty((n_splits, len(penalties)))
    for fold in range(n_splits):
        validation = fold_ids == fold
        fitting_grades = grades[~validation]
        center, scale = _feature_center_and_scale(features[~validation])
        fitting_features = (features[~validation] - center) / scale
        validation_features = (features[validation] - center) / scale
        start = _initial_ordinal_parameters(fitting_grades, n_cutoffs, len(candidates))
        for index, penalty in enumerate(penalties):
            start = _fit_ordinal_lasso(fitting_features, fitting_grades, n_cutoffs, penalty, start)
            log_probability, *_ = _ordinal_log_terms(
                start, validation_features, grades[validation], n_cutoffs
            )
            validation_loss[fold, index] = -log_probability.mean()

    mean_loss = validation_loss.mean(axis=0)
    standard_error = validation_loss.std(axis=0, ddof=1) / np.sqrt(n_splits)
    min_loss = mean_loss.argmin()
    chosen = np.flatnonzero(mean_loss <= mean_loss[min_loss] + standard_error[min_loss])[0]

    center, scale = _feature_center_and_scale(features)
    start = _initial_ordinal_parameters(grades, n_cutoffs, len(candidates))
    fit = _fit_ordinal_lasso((features - center) / scale, grades, n_cutoffs, penalties[chosen], start)
    positive, negative = np.split(fit[n_cutoffs:], 2)
    coefficients = positive - negative
    nonzero = np.abs(coefficients) > 1e-6
    coefficients[~nonzero] = 0.0

    coefficient_table = pd.DataFrame({
        "Risk driver": candidates,
        "Standardized coefficient": coefficients,
        "Selected": nonzero,
    })
    validation_table = pd.DataFrame({
        "Penalty": penalties,
        "Mean validation log loss": mean_loss,
        "Standard error": standard_error,
        "Selected penalty": np.arange(len(penalties)) == chosen,
    })
    selected = coefficient_table.loc[nonzero, "Risk driver"].tolist()
    discarded = coefficient_table.loc[~nonzero, "Risk driver"].tolist()
    return selected, discarded, coefficient_table, validation_table
