"""Diagnostics for the proportional-odds assumption in cumulative logit models.

Brant (1990), Biometrics 46(4), 1171–1178. https://doi.org/10.2307/2532457
The R-compatible block layout follows https://github.com/cran/brant/blob/master/R/brant.R.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, minimize
from scipy.special import expit, log_expit, logit
from scipy.stats import chi2

from e_preselection_analysis import _fit_ordinal_lasso, _initial_ordinal_parameters


_MIN_LOGIT_GAP = 1e-6


def _prepare_design(df, drivers, target, order):
    names = list(dict.fromkeys(drivers))
    grades = list(order)
    if not names or target in names or len(grades) < 3 or len(set(grades)) != len(grades):
        raise ValueError("Provide predictors distinct from the target and at least three ordered grades.")

    sample = df.loc[:, [target, *names]].dropna()
    response = pd.Categorical(sample[target], categories=grades, ordered=True).codes.astype(int)
    if (response < 0).any():
        raise ValueError("The grade order must include every observed target grade.")
    if (np.bincount(response, minlength=len(grades)) == 0).any():
        raise ValueError("Every grade must appear in the complete-case sample.")

    features = sample[names].to_numpy(dtype=float)
    if not np.isfinite(features).all() or (np.ptp(features, axis=0) == 0).any():
        raise ValueError("Predictors must be finite and nonconstant.")
    features = (features - features.mean(axis=0)) / features.std(axis=0)
    design = np.column_stack((np.ones(len(response)), features))
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("The predictor design is rank deficient.")
    return names, response, design, len(grades) - 1


def _binary_logit(design, response, cut):
    labels = 2.0 * response - 1.0

    def objective(parameters):
        margin = labels * (design @ parameters)
        loss = np.logaddexp(0, -margin).mean()
        gradient = -(design.T @ (labels * expit(-margin))) / len(response)
        return loss, gradient

    start = np.zeros(design.shape[1])
    start[0] = logit(response.mean())
    fit = minimize(
        objective, start, method="L-BFGS-B", jac=True,
        options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 500},
    )
    if not fit.success:
        fit = minimize(
            objective, fit.x, method="BFGS", jac=True,
            options={"gtol": 1e-8, "maxiter": 300},
        )
    linear = design @ fit.x
    if np.all(labels * linear > 0):
        raise RuntimeError(f"Binary logit at cut {cut + 1} is completely separated.")
    if not fit.success:
        raise RuntimeError(f"Binary logit at cut {cut + 1} failed to converge: {fit.message}")
    probability = expit(linear)
    information = design.T @ (design * (probability * expit(-linear))[:, None])
    try:
        covariance = np.linalg.solve(information, np.eye(design.shape[1]))
    except np.linalg.LinAlgError as error:
        raise RuntimeError(f"Binary logit at cut {cut + 1} has singular information.") from error
    return fit.x[1:], probability, covariance


def _wald_statistic(difference, covariance):
    try:
        statistic = float(difference @ np.linalg.solve(covariance, difference))
    except np.linalg.LinAlgError as error:
        raise RuntimeError("The Brant contrast covariance is singular.") from error
    if not np.isfinite(statistic) or statistic < -1e-8:
        raise RuntimeError("The Brant covariance did not yield a valid Wald statistic.")
    return max(0.0, statistic)


def brant_test(
    df: pd.DataFrame,
    drivers: Sequence[str],
    *,
    order: Sequence[str],
    target: str = "SPR",
    r_compatible: bool = True,
) -> pd.DataFrame:
    """Return Brant's omnibus and per-predictor Wald tests on complete rows.

    The default reproduces CRAN brant's off-diagonal block assignment.
    Set r_compatible=False to transpose the reverse covariance blocks.
    """
    names, response, design, n_cuts = _prepare_design(df, drivers, target, order)
    return _brant_from_design(names, response, design, n_cuts, r_compatible=r_compatible)


def _brant_from_design(names, response, design, n_cuts, *, r_compatible=True):
    n_drivers = len(names)
    fits = [_binary_logit(design, response > cut, cut) for cut in range(n_cuts)]
    slopes, probabilities, inverses = zip(*fits)

    # The cumulative binary responses are nested and share observations.
    covariance = np.empty((n_cuts, n_drivers, n_cuts, n_drivers))
    for first in range(n_cuts):
        covariance[first, :, first, :] = inverses[first][1:, 1:]
        for second in range(first + 1, n_cuts):
            weight = probabilities[second] * (1 - probabilities[first])
            cross_information = design.T @ (design * weight[:, None])
            block = (inverses[first] @ cross_information @ inverses[second])[1:, 1:]
            covariance[first, :, second, :] = block
            covariance[second, :, first, :] = block if r_compatible else block.T

    # Compare the first cut's slopes against each remaining cut.
    contrasts = np.kron(np.column_stack((np.ones(n_cuts - 1), -np.eye(n_cuts - 1))), np.eye(n_drivers))
    difference = contrasts @ np.asarray(slopes).ravel()
    joint_covariance = contrasts @ covariance.reshape(n_cuts * n_drivers, -1) @ contrasts.T
    statistics = [_wald_statistic(difference, joint_covariance)]
    for column in range(n_drivers):
        term = slice(column, None, n_drivers)
        statistics.append(_wald_statistic(difference[term], joint_covariance[term, term]))

    degrees_of_freedom = [(n_cuts - 1) * n_drivers] + [n_cuts - 1] * n_drivers
    return pd.DataFrame({
        "Chi-square": statistics,
        "df": degrees_of_freedom,
        "P-value": chi2.sf(statistics, degrees_of_freedom),
        "Observations": len(response),
    }, index=pd.Index(["Omnibus", *names], name="Term"))


def _ordinal_objective(parameters, design, response, n_cuts):
    logits = design @ parameters.reshape(n_cuts, -1).T
    rows = np.arange(len(response))
    has_lower = response > 0
    has_upper = response < n_cuts
    lower = np.full(len(response), -np.inf)
    upper = np.full(len(response), np.inf)
    lower[has_lower] = logits[rows[has_lower], response[has_lower] - 1]
    upper[has_upper] = logits[rows[has_upper], response[has_upper]]

    # Extend the loss linearly below the feasible gap for optimizer trial steps.
    gap = upper - lower
    safe_gap = np.maximum(gap, _MIN_LOGIT_GAP)
    gap_factor = -np.expm1(-safe_gap)
    gap_slope = np.exp(-safe_gap) / gap_factor
    below = gap < _MIN_LOGIT_GAP
    gap_loss = -np.log(gap_factor)
    gap_loss[below] -= gap_slope[below] * (gap[below] - _MIN_LOGIT_GAP)
    loss = (-log_expit(upper) - log_expit(-lower) + gap_loss).mean()

    gradient = np.zeros_like(logits)
    gradient[rows[has_lower], response[has_lower] - 1] = (expit(lower) + gap_slope)[has_lower]
    gradient[rows[has_upper], response[has_upper]] = -(expit(-upper) + gap_slope)[has_upper]
    return loss, (gradient.T @ design).ravel() / len(response)


def _fit_nonparallel(design, response, n_cuts, restricted):
    parameters = restricted
    active = set()
    constraints = []

    # Add the most violated ordering constraints until all observed rows are feasible.
    for _ in range(40):
        linear = (LinearConstraint(constraints, _MIN_LOGIT_GAP, np.inf),) if constraints else ()
        options = {"ftol": 1e-11, "maxiter": 400}
        fit = minimize(
            _ordinal_objective, parameters, args=(design, response, n_cuts),
            method="SLSQP", jac=True, constraints=linear, options=options,
        )
        if not fit.success and constraints:
            fit = minimize(
                _ordinal_objective, restricted, args=(design, response, n_cuts),
                method="SLSQP", jac=True, constraints=linear, options=options,
            )
        if not fit.success:
            raise RuntimeError(f"Nonparallel cumulative logit failed to converge: {fit.message}")

        parameters = fit.x
        gaps = np.diff(design @ parameters.reshape(n_cuts, -1).T, axis=1)
        minimum_gap = gaps.min()
        if minimum_gap >= _MIN_LOGIT_GAP - 1e-8:
            return fit.fun, minimum_gap

        previous_count = len(constraints)
        for cut, cut_gaps in enumerate(gaps.T):
            violating = np.flatnonzero(cut_gaps < _MIN_LOGIT_GAP - 1e-8)
            worst_rows = violating[np.argsort(cut_gaps[violating])[:4]]
            for row in worst_rows:
                if (cut, row) in active:
                    continue
                constraint = np.zeros((n_cuts, design.shape[1]))
                constraint[cut:cut + 2] = [-design[row], design[row]]
                constraints.append(constraint.ravel())
                active.add((cut, row))
        if len(constraints) == previous_count:
            break

    raise RuntimeError("Nonparallel cumulative logit could not keep all fitted probabilities ordered.")


def proportional_odds_lrt(
    df: pd.DataFrame,
    drivers: Sequence[str],
    *,
    order: Sequence[str],
    target: str = "SPR",
) -> pd.DataFrame:
    """Compare nested, unpenalized cumulative logits on identical complete rows.

    The alternative lets all slopes vary by cut and enforces ordered
    cumulative probabilities at every observed predictor row.
    """
    names, response, design, n_cuts = _prepare_design(df, drivers, target, order)
    features = design[:, 1:]
    start = _initial_ordinal_parameters(response, n_cuts, len(names))
    fit = _fit_ordinal_lasso(features, response, n_cuts, 0.0, start)
    cutoffs = np.cumsum(fit[:n_cuts])
    positive, negative = np.split(fit[n_cuts:], 2)
    restricted = np.column_stack((cutoffs, np.tile(negative - positive, (n_cuts, 1)))).ravel()

    restricted_loss = _ordinal_objective(restricted, design, response, n_cuts)[0]
    general_loss, minimum_gap = _fit_nonparallel(design, response, n_cuts, restricted)
    statistic = 2 * len(response) * (restricted_loss - general_loss)
    if statistic < -1e-5:
        raise RuntimeError("The nonparallel fit has a lower likelihood than the nested model.")
    statistic = max(0.0, statistic)
    degrees_of_freedom = (n_cuts - 1) * len(names)
    return pd.DataFrame({
        "Log-likelihood proportional": [-len(response) * restricted_loss],
        "Log-likelihood nonparallel": [-len(response) * general_loss],
        "Chi-square": [statistic],
        "df": [degrees_of_freedom],
        "P-value": [chi2.sf(statistic, degrees_of_freedom)],
        "Observations": [len(response)],
        "Minimum logit gap": [minimum_gap],
        "Ordering constraint active": [minimum_gap <= _MIN_LOGIT_GAP + 1e-7],
    }, index=pd.Index(["Omnibus"], name="Term"))
