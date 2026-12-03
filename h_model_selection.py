"""Exhaustive proportional-odds model selection for the credit-rating panel."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations
import warnings

import numpy as np
import pandas as pd
import scipy.stats as stats
from statsmodels.discrete.discrete_model import MNLogit
from statsmodels.miscmodels.ordinal_model import OrderedModel

from a_data_target_analysis import SPR_ORDER
from c_data_splitting import split_data
from d_outliers import apply_outlier_caps, fit_outlier_caps
from e_preselection_analysis import (
    kruskal_wallis_screen,
    ordinal_lasso_screen,
    spearman_redundancy_screen,
    vif_screen,
)
from g_brant_LRT import _brant_from_design, _fit_nonparallel, _MIN_LOGIT_GAP
from simulate_firms import simulate_firms


ALPHA = 0.05


@dataclass
class SearchData:
    drivers: list[str]
    grades: list[str]
    predictors: tuple[np.ndarray, ...]
    observed: tuple[np.ndarray, ...]
    center: np.ndarray
    scale: np.ndarray
    expected_signs: np.ndarray
    lag_from: np.ndarray
    lag_to: np.ndarray
    lag_firms: np.ndarray
    null_ll: float
    annual_pairs: tuple[tuple[np.ndarray, np.ndarray], ...]


def annual_residual_pairs(firm_ids, years):
    """Return training-row pairs at each exact annual lag, starting at one year."""
    span = int(years.max() - years.min())
    # Keep the encoded year interval for each firm disjoint even after adding a lag.
    keys = firm_ids * (2 * span + 2) + (years - years.min())
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    if (np.diff(sorted_keys) == 0).any():
        raise ValueError("Residual diagnostics require one training row per firm and year.")

    pairs = []
    for lag in range(1, max(1, span) + 1):
        future_keys = sorted_keys + lag
        future_index = np.searchsorted(sorted_keys, future_keys)
        future_index = np.clip(future_index, 0, len(sorted_keys) - 1)
        matched = sorted_keys[future_index] == future_keys
        pairs.append((order[matched], order[future_index[matched]]))
    return tuple(pairs)


def prepare_search(train, test, oot, drivers, *, order, target="SPR", firm="gvkey", date="datadate_eoy"):
    """Prepare common samples and training-fitted scaling for every candidate model."""
    names = list(dict.fromkeys(drivers))
    grades = list(order)
    if not names or len(grades) < 3 or len(set(grades)) != len(grades):
        raise ValueError("Provide candidate drivers and at least three distinct grades.")

    training = train.loc[:, [target, *names, firm, date]].dropna()
    evaluation = [frame.loc[:, [target, *names]].dropna() for frame in (test, oot)]
    samples = [training, *evaluation]
    observed = tuple(pd.Categorical(sample[target], categories=grades).codes.astype(int) for sample in samples)
    if any(len(values) == 0 or (values < 0).any() for values in observed):
        raise ValueError("Each sample must contain observations with known grades.")

    train_counts = np.bincount(observed[0], minlength=len(grades))
    if (train_counts == 0).any():
        raise ValueError("Training data must contain every grade.")
    features = tuple(sample[names].to_numpy(dtype=float) for sample in samples)
    center = features[0].mean(axis=0)
    scale = features[0].std(axis=0)
    if any(not np.isfinite(values).all() for values in features) or (scale == 0).any():
        raise ValueError("Drivers must be finite and vary in the training data.")

    means_low = features[0][observed[0] == 0].mean(axis=0)
    means_high = features[0][observed[0] == len(grades) - 1].mean(axis=0)
    signs = np.sign(means_high - means_low)
    year = pd.to_datetime(training[date]).dt.year.to_numpy()
    firm_id = pd.factorize(training[firm])[0]
    pairs = annual_residual_pairs(firm_id, year)
    lag_from, lag_to = pairs[0]
    lag_firms = pd.factorize(firm_id[lag_to])[0]
    null_ll = float(train_counts @ np.log(train_counts / train_counts.sum()))
    return SearchData(
        names, grades, tuple((values - center) / scale for values in features), observed,
        center, scale, signs, lag_from, lag_to, lag_firms, null_ll, pairs,
    )


def somers_d(observed, scores, n_grades):
    """Return Somers' D of model scores conditional on observed grades."""
    sorted_rows = np.argsort(scores, kind="stable")
    sorted_scores = scores[sorted_rows]
    score_group = np.r_[0, np.cumsum(sorted_scores[1:] != sorted_scores[:-1])]
    counts = np.bincount(
        score_group * n_grades + observed[sorted_rows],
        minlength=(score_group[-1] + 1) * n_grades,
    ).reshape(-1, n_grades)
    prior = counts.cumsum(axis=0) - counts
    through_grade = prior.cumsum(axis=1)
    lower = through_grade - prior
    higher = prior.sum(axis=1, keepdims=True) - through_grade
    grade_counts = counts.sum(axis=0)
    comparable = (len(observed) ** 2 - grade_counts @ grade_counts) // 2
    return float((counts * (lower - higher)).sum() / comparable) if comparable else None


def _centered_residual_pairs(residuals, lag_from, lag_to):
    x = residuals[lag_from].astype(float)
    y = residuals[lag_to].astype(float)
    return x - x.mean(), y - y.mean()


def residual_acf(residuals, annual_pairs):
    """Return pooled within-firm residual correlations in ascending lag order."""
    profile = []
    for before, after in annual_pairs:
        if len(before) < 2:
            profile.append(None)
            continue
        x, y = _centered_residual_pairs(residuals, before, after)
        denominator = np.sqrt((x @ x) * (y @ y))
        profile.append(float((x @ y) / denominator) if denominator > 0 else None)
    return profile


def residual_lag_one(residuals, lag_from, lag_to, lag_firms):
    """Return pooled annual lag-one correlation and a firm-clustered p-value."""
    n_pairs = len(lag_from)
    n_firms = int(lag_firms.max()) + 1 if n_pairs else 0
    if n_pairs <= 2 or n_firms < 2:
        return None, None

    x, y = _centered_residual_pairs(residuals, lag_from, lag_to)
    sxx, syy = x @ x, y @ y
    if min(sxx, syy) <= 0:
        return None, None

    covariance = x @ y
    correlation = float(covariance / np.sqrt(sxx * syy))
    slope = covariance / sxx
    firm_scores = np.bincount(lag_firms, weights=x * (y - slope * x))
    correction = (n_firms / (n_firms - 1)) * ((n_pairs - 1) / (n_pairs - 2))
    se = np.sqrt(correction * (firm_scores @ firm_scores)) / sxx
    p_value = float(2 * stats.t.sf(abs(slope / se), n_firms - 1)) if se > 0 else None
    return correlation, p_value


def _fit_ordered(observed, predictors):
    model = OrderedModel(observed, predictors, distr="logit")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit(method="bfgs", disp=False, maxiter=250, gtol=1e-7)
        if not result.mle_retvals["converged"] or not np.isfinite(result.bse).all():
            result = model.fit(
                start_params=result.params, method="bfgs", disp=False, maxiter=500, gtol=1e-6
            )
    if not result.mle_retvals["converged"] or not np.isfinite(result.bse).all():
        raise RuntimeError("OrderedModel fit or slope standard errors did not converge.")
    return result


def _fit_multinomial(observed, design, n_cuts):
    # MNLogit uses category zero as the baseline. Remap grade 7 to that category.
    response = n_cuts - observed
    model = MNLogit(response, design)
    counts = np.bincount(response, minlength=n_cuts + 1)
    start = np.zeros((design.shape[1], n_cuts))
    start[0] = np.log(counts[1:] / counts[0])
    start = start.ravel(order="F")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = model.fit(start_params=start, method="newton", disp=False, maxiter=75)
        except np.linalg.LinAlgError:
            fit = None
        if fit is None or not fit.mle_retvals["converged"] or not np.isfinite(fit.llf):
            fit = model.fit(start_params=start, method="bfgs", disp=False, maxiter=350, gtol=1e-7)
    if not fit.mle_retvals["converged"] or not np.isfinite(fit.llf):
        raise RuntimeError("MNLogit did not converge to a finite likelihood.")
    return fit


def add_proportional_odds_diagnostics(search: SearchData, row: dict) -> dict:
    """Add Brant and a descriptive MNLogit contrast to one fitted training result."""
    output = {**row, "brant_error": None, "mnlogit_error": None}
    if row.get("fit_error"):
        return output

    names = row["drivers"]
    columns = [search.drivers.index(name) for name in names]
    observed = search.observed[0]
    n_cuts = len(search.grades) - 1
    design = np.column_stack((np.ones(len(observed)), search.predictors[0][:, columns]))

    try:
        brant = _brant_from_design(names, observed, design, n_cuts).loc["Omnibus"]
        p_value = float(brant["P-value"])
        output.update({
            "brant_stat": float(brant["Chi-square"]),
            "brant_df": int(brant["df"]),
            "brant_p": p_value,
            "brant_ok": p_value >= ALPHA,
        })
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
        output["brant_error"] = str(error)

    try:
        multinomial = _fit_multinomial(observed, design, n_cuts)
        output.update({
            "mnlogit_ll": float(multinomial.llf),
            "mnlogit_twice_ll_gain": float(2 * (multinomial.llf - row["train_ll"])),
            "mnlogit_extra_parameters": int(multinomial.params.size - (n_cuts + len(names))),
        })
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
        output["mnlogit_error"] = str(error)
    return output


def _evaluate_model(search, positions):
    names = [search.drivers[position] for position in positions]
    columns = np.asarray(positions)
    predictors = [features[:, columns] for features in search.predictors]
    y_train = search.observed[0]
    n_drivers = len(names)
    n_cuts = len(search.grades) - 1
    output = {"drivers": names, "k": n_drivers, "fit_error": None, "po_error": None}
    try:
        result = _fit_ordered(y_train, predictors[0])
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
        output["fit_error"] = str(error)
        return output

    beta = result.params[:n_drivers]
    slope_p = 2 * stats.norm.sf(np.abs(beta / result.bse[:n_drivers]))
    raw_beta = beta / search.scale[columns]
    thresholds = result.model.transform_threshold_params(result.params)[1:-1]
    raw_thresholds = thresholds + search.center[columns] @ raw_beta
    sign_failures = [name for name, fail in zip(names, np.sign(beta) != search.expected_signs[columns]) if fail]
    global_lr = max(0.0, 2 * (result.llf - search.null_ll))
    global_p = float(stats.chi2.sf(global_lr, n_drivers))
    scores = []
    distributions = []
    predictions = []
    for features, observed in zip(predictors, search.observed, strict=True):
        predicted = result.model.predict(result.params, exog=features).argmax(axis=1)
        predictions.append(predicted)
        scores.append(somers_d(observed, features @ beta, len(search.grades)))
        bins = np.minimum(np.abs(predicted - observed), 3)
        shares = np.bincount(bins, minlength=4) / len(observed)
        distributions.append([*shares.tolist(), float(shares.sum())])

    residuals = y_train - predictions[0]
    lag_r, lag_p = residual_lag_one(residuals, search.lag_from, search.lag_to, search.lag_firms)
    penalized = None
    if all(score is not None for score in scores):
        d_train, d_test, d_oot = scores
        penalized = (d_test + d_oot) / 2 - max(0, d_train - d_test) - max(0, d_train - d_oot)

    output.update({
        "global_lr": float(global_lr), "global_p": global_p,
        "slope_p_max": float(slope_p.max()), "sign_failures": sign_failures,
        "global_ok": global_p < ALPHA, "wald_ok": bool((slope_p < ALPHA).all()),
        "sign_ok": not sign_failures, "lag_r": lag_r, "lag_p": lag_p,
        "lag_ok": lag_p >= ALPHA if lag_p is not None else None,
        "residual_acf": residual_acf(residuals, search.annual_pairs),
        "somers": scores, "grade_errors": distributions, "penalized": penalized,
        "intercepts": raw_thresholds.tolist(), "slopes": raw_beta.tolist(),
        "slope_p": slope_p.tolist(), "train_ll": float(result.llf),
    })

    design = np.column_stack((np.ones(len(y_train)), predictors[0]))
    restricted = np.column_stack((thresholds, np.tile(-beta, (n_cuts, 1)))).ravel()
    try:
        general_loss, gap = _fit_nonparallel(design, y_train, n_cuts, restricted)
        po_lr = 2 * (-len(y_train) * general_loss - result.llf)
        if po_lr < -1e-4:
            raise RuntimeError("The alternative likelihood is below the proportional likelihood.")
        po_lr = max(0.0, float(po_lr))
        po_df = n_drivers * (n_cuts - 1)
        po_p = float(stats.chi2.sf(po_lr, po_df))
        output.update({
            "po_lr": po_lr, "po_df": po_df, "po_p": po_p, "po_ok": po_p >= ALPHA,
            "po_constraint_active": bool(gap <= _MIN_LOGIT_GAP + 1e-7),
        })
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
        output["po_error"] = str(error)

    output["eligible"] = all(output.get(key) is True for key in ("global_ok", "wald_ok", "sign_ok", "po_ok", "lag_ok"))
    return add_proportional_odds_diagnostics(search, output)


def _worker_init(search):
    global _worker_search
    _worker_search = search


def _worker_model(positions):
    return _evaluate_model(_worker_search, positions)


def iter_model_results(search: SearchData, workers: int = 1):
    """Yield one result for every nonempty predictor subset."""
    positions = range(len(search.drivers))
    jobs = (group for size in range(1, len(search.drivers) + 1) for group in combinations(positions, size))
    if workers == 1:
        for group in jobs:
            yield _evaluate_model(search, group)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(search,)) as pool:
            yield from pool.map(_worker_model, jobs, chunksize=2)


def load_project_search():
    """Replay the synthetic notebook pipeline through LASSO."""
    data = simulate_firms(seed=42).dropna(subset=["SPR"])
    train, test, oot = split_data(data, test_size=0.30, random_state=42)
    ratios = train.columns[train.columns.str.match(r"^R\d")].tolist()
    drivers = ratios + ["lAT", "lSALE", "MB", "SIGMA", "BETA", "EXRET", "RSIZE"]
    caps = fit_outlier_caps(train, drivers)
    train, test, oot = (apply_outlier_caps(frame, caps) for frame in (train, test, oot))
    significant, _, kruskal = kruskal_wallis_screen(train, drivers)
    retained, _, _, _ = spearman_redundancy_screen(train, significant, kruskal)
    vif_drivers, _ = vif_screen(train, retained)
    selected, _, _, _ = ordinal_lasso_screen(train, vif_drivers, order=SPR_ORDER)
    return prepare_search(train, test, oot, selected, order=SPR_ORDER[::-1])


def run_model_selection(search: SearchData, *, workers: int = 1) -> dict:
    """Evaluate all predictor subsets and rank the eligible models."""
    rows = list(iter_model_results(search, workers))
    ranked = sorted(
        (row for row in rows if row.get("eligible") and row["penalized"] is not None),
        key=lambda row: (-row["penalized"], row["k"], row["drivers"]),
    )
    for rank, row in enumerate(ranked, start=1):
        row["eligible_rank"] = rank
    return {
        "drivers": search.drivers,
        "grades": search.grades,
        "observations": [len(values) for values in search.observed],
        "lag_pairs": len(search.lag_from),
        "lag_firms": int(search.lag_firms.max()) + 1 if len(search.lag_firms) else 0,
        "acf_pair_counts": [len(before) for before, _ in search.annual_pairs],
        "null_ll": search.null_ll,
        "expected_signs": {driver: int(sign) for driver, sign in zip(search.drivers, search.expected_signs)},
        "rows": rows,
    }


def pick_validation_model(results: dict) -> tuple[dict, str]:
    """Select a ranked model or a clearly identified fallback for illustration."""
    rows = [row for row in results["rows"] if row.get("penalized") is not None]
    if not rows:
        raise RuntimeError("No fitted model has a penalized Somers' D score.")
    ranked = sorted(rows, key=lambda row: (-row["penalized"], row["k"], row["drivers"]))
    for row in ranked:
        if row.get("eligible"):
            return row, "All five training criteria"
    for row in ranked:
        if all(row.get(key) for key in ("global_ok", "wald_ok", "sign_ok")):
            return row, "Global significance, slope significance and coefficient signs"
    return ranked[0], "Highest penalized Somers' D among successful fits (illustration only)"
