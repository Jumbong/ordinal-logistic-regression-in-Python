"""Generate a reproducible synthetic panel using the firms data schema.

The generator uses a model of fictional firms and requires no source records.
See https://statmath.wu.ac.at/~hornik/DTM/firms.pdf for the column definitions.
"""

import numpy as np
import pandas as pd
from scipy.special import expit


# Persistence of firm finances, firm-level rating effect, annual rating noise and the
# hysteresis band of the agency (it moves a firm only when the score leaves its grade by this margin).
SHOCK_PERSISTENCE = 0.92
FIRM_EFFECT_SD = 0.90
RATING_NOISE = 0.12
RATING_BAND = 0.35
N_FIRMS = 2_961
N_OBSERVATIONS = 26_620
N_UNRATED = 1_165
N_OOT_RATED = 2_983
YEARS = np.arange(1985, 2014)
OOT_START = 2011
SECTORS = np.array([10, 15, 20, 25, 30, 35, 45, 50])
INDUSTRIES = np.array([
    [1311, 1389, 2911], [2421, 2810, 3312], [3510, 3711, 3721],
    [2330, 5311, 5812], [2011, 2111, 5411], [2834, 3841, 8062],
    [3571, 3674, 7372], [4813, 4841, 4899],
])
GRADES = np.array(["CCC/C", "B", "BB", "BBB", "A", "AA", "AAA"], dtype=object)
GRADE_CUTS = [-2.7, -1.5, -0.5, 0.5, 1.5, 2.7]
DETAILED_GRADES = np.array([
    "CC", "CCC-", "CCC", "CCC+", "B-", "B", "B+", "BB-", "BB", "BB+",
    "BBB-", "BBB", "BBB+", "A-", "A", "A+", "AA-", "AA", "AA+", "AAA",
], dtype=object)
DETAILED_CUTS = [
    -4.4, -3.8, -3.2, -2.7, -2.3, -1.9, -1.5, -1.17, -0.83, -0.5,
    -0.17, 0.17, 0.5, 0.83, 1.17, 1.5, 1.9, 2.3, 2.7,
]


def _firm_years(rng):
    """Assign unbalanced, contiguous observation windows with exact panel size."""
    development_years = OOT_START - YEARS[0]
    extra_slots = development_years - 2
    weights = np.repeat(rng.gamma(2, 1, N_FIRMS), extra_slots)
    occupied = rng.choice(
        weights.size, size=N_OBSERVATIONS - 2 * N_FIRMS, replace=False,
        p=weights / weights.sum(),
    )
    lengths = 2 + np.bincount(occupied // extra_slots, minlength=N_FIRMS)
    starts = rng.integers(development_years - lengths + 1)
    # Continue 1,250 firms into OOT and allow exits in each of the three years.
    oot_lengths = np.repeat([1, 2, 3], [180, 270, 800])
    continuing_firms = rng.choice(np.flatnonzero(lengths > 3), size=len(oot_lengths), replace=False)
    starts[continuing_firms] = development_years + oot_lengths - lengths[continuing_firms]
    firms = np.repeat(np.arange(N_FIRMS), lengths)
    within_firm = np.arange(N_OBSERVATIONS) - np.repeat(lengths.cumsum() - lengths, lengths)
    return firms, starts[firms] + within_firm


def _financial_factors(rng, firms, periods):
    """Combine persistent differences between firms with annual AR(1) shocks."""
    n_factors = 9
    baselines = rng.normal(size=(N_FIRMS, n_factors))
    shocks = rng.normal(size=(N_FIRMS, len(YEARS), n_factors))
    for period in range(1, len(YEARS)):
        shocks[:, period] = (
            SHOCK_PERSISTENCE * shocks[:, period - 1] + np.sqrt(1 - SHOCK_PERSISTENCE**2) * shocks[:, period]
        )
    return 0.80 * baselines[firms] + 0.60 * shocks[firms, periods]


def _sticky_codes(score, firms, cuts, band):
    """Grade an agency would assign: a firm keeps its grade until its score leaves the grade by more than band."""
    cuts = np.asarray(cuts)
    codes = np.searchsorted(cuts, score)
    lower = np.r_[-np.inf, cuts]
    upper = np.r_[cuts, np.inf]
    for i in range(1, len(score)):
        previous = codes[i - 1]
        if firms[i] == firms[i - 1] and lower[previous] - band <= score[i] < upper[previous] + band:
            codes[i] = previous
    return codes


def _ratio(numerator, denominator):
    """Set ratios with near-zero denominators to zero."""
    return np.divide(
        numerator, denominator, out=np.zeros_like(numerator), where=np.abs(denominator) > 0.002
    )


def _relative_size(market_cap, years):
    """Market value relative to an assumed market 25 times larger than the panel each year."""
    totals = pd.Series(market_cap).groupby(years).transform("sum").to_numpy()
    return market_cap / (25 * totals)


def simulate_firms(seed: int = 42) -> pd.DataFrame:
    """Return 26,620 synthetic firm-years with the original 62-column schema."""
    rng = np.random.default_rng(seed)
    firms, periods = _firm_years(rng)
    years = YEARS[periods]
    sector = rng.integers(len(SECTORS), size=N_FIRMS)
    industry = rng.integers(INDUSTRIES.shape[1], size=N_FIRMS)
    sector_effect = rng.normal(0, 0.20, len(SECTORS))[sector[firms]]
    size, earnings, leverage, liquidity, turnover, funding, investment, debt_mix, market = (
        _financial_factors(rng, firms, periods).T
    )
    cycle = -0.45 * (years == 2009) - 0.30 * (years == 2008) + 0.18 * np.sin(periods / 3)

    # Express accounting quantities per unit of assets before taking ratios.
    fixed_assets = 0.12 + 0.52 * expit(0.8 * investment - 0.4 * turnover)
    intangibles = (0.70 - fixed_assets) * expit(-1.1 + 0.6 * size)
    current_assets = (1 - fixed_assets - intangibles) * (0.50 + 0.35 * expit(liquidity))
    cash = current_assets * expit(-0.9 + liquidity)
    liabilities = 0.18 + 0.76 * expit(0.2 + 0.9 * leverage)
    equity = 1 - liabilities
    debt = liabilities * (0.32 + 0.53 * expit(0.1 + 0.7 * leverage - 0.3 * liquidity))
    short_debt = debt * expit(-0.9 + 1.1 * debt_mix)
    long_debt = debt - short_debt
    current_liabilities = short_debt + (liabilities - debt) * expit(0.4 + 0.55 * debt_mix)
    payables = current_liabilities * (0.20 + 0.48 * expit(0.4 + turnover))
    sales = np.exp(0.08 + 0.4 * turnover - 0.15 * investment)
    interest = debt * (0.018 + 0.135 * expit(-0.6 + 1.1 * funding))
    ebitda = 0.115 + 0.080 * earnings + 0.024 * cycle + 0.012 * size
    ebit = ebitda - fixed_assets * (0.045 + 0.075 * expit(investment))
    net_income = ebit - interest - 0.23 * np.maximum(ebit - interest, 0)
    cash_flow = net_income + (ebitda - ebit) + rng.normal(0, 0.027, N_OBSERVATIONS)
    capex = fixed_assets * (0.04 + 0.28 * expit(0.9 * investment + 0.2 * cycle))
    retained_earnings = 0.16 + 0.14 * earnings + 0.06 * size - 0.08 * leverage
    market_equity = equity * np.exp(0.45 + 0.35 * earnings + 0.43 * market)
    market_assets = market_equity + liabilities
    log_assets = 6.3 + 1.30 * size + 0.040 * periods

    # Credit quality depends on several different risk drivers and a persistent firm effect.
    score = (
        0.65 * earnings - 0.58 * leverage + 0.38 * liquidity + 0.48 * size
        - 0.33 * funding - 0.37 * debt_mix - 0.28 * investment + 0.23 * turnover
        + 0.35 * market + cycle + sector_effect
        + rng.normal(0, FIRM_EFFECT_SD, N_FIRMS)[firms] + rng.logistic(0, RATING_NOISE, N_OBSERVATIONS)
    )
    grade_codes = _sticky_codes(score, firms, GRADE_CUTS, RATING_BAND)
    ratings = GRADES[grade_codes]
    lower = np.r_[-np.inf, GRADE_CUTS][grade_codes]
    upper = np.r_[GRADE_CUTS, np.inf][grade_codes]
    detailed_ratings = DETAILED_GRADES[np.searchsorted(DETAILED_CUTS, np.clip(score, lower + 1e-9, upper - 1e-9))]
    # Default intensity rises with the grade code; the PD score column is a fixed log-odds scale per grade.
    default = rng.random(N_OBSERVATIONS) < expit(-1.75 - 0.90 * grade_codes.astype(float))
    pd_score = -1.25 - 1.85 * grade_codes.astype(float)
    oot = years >= OOT_START
    n_oot_unrated = oot.sum() - N_OOT_RATED
    unrated = np.concatenate([
        rng.choice(np.flatnonzero(~oot), size=N_UNRATED - n_oot_unrated, replace=False),
        rng.choice(np.flatnonzero(oot), size=n_oot_unrated, replace=False),
    ])
    ratings[unrated] = detailed_ratings[unrated] = None
    pd_score[unrated] = np.nan

    fiscal_end = np.array(["-03-31", "-06-30", "-09-30", "-12-31"])
    fiscal_month = rng.choice(fiscal_end, size=N_FIRMS, p=[0.06, 0.09, 0.11, 0.74])
    frame = pd.DataFrame({
        "gvkey": 900_001 + firms,
        "conml": [f"Synthetic Firm {firm + 1:04d}" for firm in firms],
        "gsector": SECTORS[sector[firms]],
        "sic": INDUSTRIES[sector[firms], industry[firms]],
        "datadate": np.char.add(years.astype(str), fiscal_month[firms]),
        "datadate_eoy": np.char.add(years.astype(str), "-12-31"),
        "R1": interest, "R2": _ratio(ebitda, interest), "R3": 1 + _ratio(ebit, interest),
        "R4": _ratio(cash_flow - capex + interest, interest), "R5": current_assets / current_liabilities,
        "R6": cash / current_liabilities, "R7": cash, "R7M": cash / market_assets,
        "R8.Altman1": current_assets - current_liabilities, "R9": fixed_assets, "R10": intangibles,
        "R11": liabilities, "R11M": liabilities / market_assets, "R12": debt, "R13": np.where(ebitda > 0.002, np.minimum(_ratio(debt, ebitda), 60.0), 0.0),
        "R14": equity, "R15": equity / fixed_assets, "R16": equity / liabilities,
        "R16M.Altman4": market_equity / liabilities, "R17": debt / (debt + equity),
        "R17M": debt / (debt + market_equity), "R18": long_debt / (long_debt + equity),
        "R18a": short_debt / debt, "R18b": long_debt, "R19": short_debt / equity,
        "R20.Altman2": retained_earnings, "R21": ebitda, "R21a.Altman3": ebit, "R22": net_income,
        "R22M": net_income / market_assets, "R23": ebit / (debt + equity), "R24": ebitda / sales,
        "R25": net_income / sales, "R26": cash_flow / debt, "R27": cash_flow / capex,
        "R28.Altman5": sales, "R29": sales / payables, "R30": current_liabilities / sales,
        "R31": np.exp(4.5 + 0.30 * turnover + 0.12 * size + 0.12 * rng.normal(size=N_OBSERVATIONS)),
        "R32": 0.05 + 0.10 * turnover + 0.14 * rng.standard_t(5, N_OBSERVATIONS) + 0.08 * cycle,
        "R33": 0.04 + 0.07 * earnings + 0.10 * rng.standard_t(5, N_OBSERVATIONS) + 0.08 * cycle,
        "R34": 0.11 * expit(-1.7 + 0.8 * investment + 0.5 * earnings), "R35": capex, "R36": capex / sales,
        "DIVPAYER": np.where(rng.random(N_OBSERVATIONS) < expit(-0.25 + 0.6 * size + 0.6 * earnings), "yes", "no"),
        "lAT": log_assets, "lSALE": log_assets + np.log(sales), "MB": market_assets,
        "SIGMA": 0.22 * np.exp(0.30 * market + 0.22 * leverage - 0.16 * size),
        "BETA": 1 + 0.27 * market + 0.19 * leverage + rng.normal(0, 0.16, N_OBSERVATIONS),
        "EXRET": 0.02 + 0.10 * market + 0.12 * rng.standard_t(5, N_OBSERVATIONS) + 0.12 * cycle,
        "RSIZE": _relative_size(np.exp(log_assets) * market_equity, years),
        "SPR": ratings, "SPR21": detailed_ratings, "PDscore.SPR": pd_score,
        "default": np.where(default, "yes", "no"),
    })

    for column, rate in {"R31": 0.025, "R34": 0.08, "SIGMA": 0.03, "BETA": 0.05, "EXRET": 0.05}.items():
        frame.loc[rng.random(N_OBSERVATIONS) < rate, column] = np.nan
    return frame
