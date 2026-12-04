"""Tables used in the article: retained drivers, sense of risk, best models and final model."""

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
from statsmodels.miscmodels.ordinal_model import OrderedModel

# Column definitions from the WU Vienna firms dataset documentation (firms.pdf).
DEFINITIONS = {
    "R1": "Interest expenses / total assets", "R2": "EBITDA / interest expenses",
    "R3": "1 + EBIT / interest expenses",
    "R4": "(Operating cash flow − capex + interest expenses) / interest expenses",
    "R5": "Current assets / current liabilities", "R6": "Cash / current liabilities",
    "R7": "Cash equivalents / total assets", "R7M": "Cash equivalents / market value of assets",
    "R8.Altman1": "Working capital / total assets", "R9": "Fixed assets / total assets",
    "R10": "Intangible assets / total assets", "R11": "Liabilities / total assets",
    "R11M": "Liabilities / market value of assets", "R12": "Total debt / total assets",
    "R13": "Total debt / EBITDA", "R14": "Equity / total assets", "R15": "Equity / fixed assets",
    "R16": "Equity / liabilities", "R16M.Altman4": "Market value of equity / total liabilities",
    "R17": "Debt / (debt + equity)", "R17M": "Debt / (debt + market equity)",
    "R18": "Long-term debt / (long-term debt + equity)", "R18a": "Short-term debt / total debt",
    "R18b": "Long-term debt / total assets", "R19": "Short-term debt / common equity",
    "R20.Altman2": "Retained earnings / total assets", "R21": "EBITDA / total assets",
    "R21a.Altman3": "EBIT / total assets", "R22": "Net income / total assets",
    "R22M": "Net income / market value of assets", "R23": "EBIT / (total debt + equity)",
    "R24": "EBITDA / total sales", "R25": "Net income / total sales",
    "R26": "Operating cash flow / total debt", "R27": "Operating cash flow / capital expenditures",
    "R28.Altman5": "Total sales / total assets", "R29": "Total sales / accounts payable",
    "R30": "Current liabilities / total sales", "R31": "Total sales / number of employees",
    "R32": "Inventory growth", "R33": "Sales growth", "R34": "R&D expenses / total assets",
    "R35": "Capital expenditures / total assets", "R36": "Capital expenditures / total sales",
    "lAT": "Log of total assets", "lSALE": "Log of total sales",
    "MB": "Market value / book value of assets", "SIGMA": "Stock return volatility (3 months)",
    "BETA": "Stock beta", "EXRET": "Annualized excess return", "RSIZE": "Relative market size",
}
CATEGORIES = {
    **{c: "Coverage" for c in ["R1", "R2", "R3", "R4"]},
    **{c: "Liquidity" for c in ["R5", "R6", "R7", "R7M", "R8.Altman1"]},
    **{c: "Asset composition" for c in ["R9", "R10"]},
    **{c: "Leverage" for c in ["R11", "R11M", "R12", "R13", "R14", "R15", "R16", "R16M.Altman4",
                               "R17", "R17M", "R18", "R18a", "R18b", "R19"]},
    **{c: "Profitability" for c in ["R20.Altman2", "R21", "R21a.Altman3", "R22", "R22M", "R23", "R24", "R25"]},
    **{c: "Cash flow" for c in ["R26", "R27"]},
    **{c: "Activity" for c in ["R28.Altman5", "R29", "R30", "R31"]},
    **{c: "Growth" for c in ["R32", "R33"]},
    **{c: "Investment" for c in ["R34", "R35", "R36"]},
    **{c: "Size" for c in ["lAT", "lSALE", "RSIZE"]},
    **{c: "Market" for c in ["MB", "SIGMA", "BETA", "EXRET"]},
}
# Expected effect of a higher value on credit quality (CCC/C -> AAA).
EXPECTED_SENSE = {
    "R1": "Negative", "R2": "Positive", "R3": "Positive", "R4": "Positive", "R5": "Positive",
    "R6": "Positive", "R7": "Positive", "R7M": "Positive", "R8.Altman1": "Positive",
    "R9": "To discuss", "R10": "To discuss", "R11": "Negative", "R11M": "Negative", "R12": "Negative",
    "R13": "Negative", "R14": "Positive", "R15": "Positive", "R16": "Positive", "R16M.Altman4": "Positive",
    "R17": "Negative", "R17M": "Negative", "R18": "Negative", "R18a": "Negative", "R18b": "Negative",
    "R19": "Negative", "R20.Altman2": "Positive", "R21": "Positive", "R21a.Altman3": "Positive",
    "R22": "Positive", "R22M": "Positive", "R23": "Positive", "R24": "Positive", "R25": "Positive",
    "R26": "Positive", "R27": "Positive", "R28.Altman5": "To discuss", "R29": "To discuss",
    "R30": "Negative", "R31": "To discuss", "R32": "To discuss", "R33": "Positive", "R34": "To discuss",
    "R35": "To discuss", "R36": "To discuss", "lAT": "Positive", "lSALE": "Positive", "MB": "Positive",
    "SIGMA": "Negative", "BETA": "Negative", "EXRET": "Positive", "RSIZE": "Positive",
}

GRID, HEAD_BG, HEAD_FG, TEXT = "#e6e4df", "#f3f2ee", "#555555", "#1a1a1a"


# ---------------------------------------------------------------- rendering
def render_table(table: pd.DataFrame, path, *, mono_cols=(), bold_cells=(), bold_rows=(), font_size=11):
    """Save a DataFrame as a light, article-style table image."""
    cols = list(table.columns)
    cells = table.astype(str).to_numpy()
    widths = [max(len(str(c)), *(len(v) for v in cells[:, j])) for j, c in enumerate(cols)]
    widths = [w * 0.105 + 0.35 for w in widths]
    row_h = 0.42
    fig_w, fig_h = sum(widths) + 0.1, row_h * (len(cells) + 1) + 0.1
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, fig_w); ax.set_ylim(fig_h, 0); ax.axis("off")
    x0 = np.r_[0.05, 0.05 + np.cumsum(widths)]
    for i in range(len(cells) + 1):
        y = 0.05 + i * row_h
        if i == 0:
            ax.add_patch(plt.Rectangle((x0[0], y), x0[-1] - x0[0], row_h, color=HEAD_BG, lw=0))
        for j in range(len(cols)):
            text = cols[j] if i == 0 else cells[i - 1, j]
            bold = i > 0 and ((i - 1) in bold_rows or (i - 1, j) in bold_cells)
            ax.text(x0[j] + 0.14, y + row_h / 2, text, va="center", ha="left", fontsize=font_size,
                    color=HEAD_FG if i == 0 else TEXT, fontweight="bold" if bold else "normal",
                    family="monospace" if (i > 0 and cols[j] in mono_cols) else None)
    for i in range(len(cells) + 2):
        ax.plot([x0[0], x0[-1]], [0.05 + i * row_h] * 2, color=GRID, lw=1)
    for x in x0:
        ax.plot([x, x], [0.05, 0.05 + (len(cells) + 1) * row_h], color=GRID, lw=1)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white"); plt.close(fig)
    return path


# ---------------------------------------------------------------- tables
def panel_overview_table(data: pd.DataFrame, firm="gvkey", date="datadate_eoy") -> pd.DataFrame:
    """Period, firms, observations, variables and years observed per firm."""
    years = pd.to_datetime(data[date]).dt.year
    per_firm = data.groupby(firm).size()
    return pd.DataFrame({"Characteristic": [
        "Period", "Distinct firms", "Firm-year observations", "Variables", "Years observed per firm"],
        "Value": [
            f"{years.min()}–{years.max()} ({years.max() - years.min() + 1} years)",
            f"{data[firm].nunique():,}", f"{len(data):,}", f"{data.shape[1]}",
            f"{per_firm.min()} to {per_firm.max()} (median: {per_firm.median():g})",
        ]})


def grade_distribution_table(data: pd.DataFrame, grades_high_to_low, target="SPR") -> pd.DataFrame:
    """Observations and share of each grade, coded from 1 (riskiest) to 7 (safest)."""
    counts = data[target].value_counts().reindex(grades_high_to_low).fillna(0).astype(int)
    total = counts.sum()
    table = pd.DataFrame({
        "S&P grade": counts.index,
        "Code": [str(len(counts) - i) for i in range(len(counts))],
        "Observations": [f"{v:,}" for v in counts],
        "Share (%)": [f"{100 * v / total:.1f}" for v in counts],
    })
    total_row = pd.DataFrame([{"S&P grade": "Total", "Code": "", "Observations": f"{total:,}", "Share (%)": "100.0"}])
    return pd.concat([table, total_row], ignore_index=True)


def rating_change_table(data: pd.DataFrame, grades_high_to_low, horizons=(1, 3, 5),
                        target="SPR", firm="gvkey", date="datadate_eoy") -> pd.DataFrame:
    """Share of firm pairs (t, t + h) by absolute grade difference, among firms rated at both dates."""
    code = {g: len(grades_high_to_low) - i for i, g in enumerate(grades_high_to_low)}
    panel = pd.DataFrame({"firm": data[firm], "year": pd.to_datetime(data[date]).dt.year,
                          "code": data[target].map(code)}).dropna()
    labels = ["0 (same grade)", "1 grade", "2 grades", "More than 2 grades"]
    table = {"Absolute grade difference": labels + ["Total"]}
    for h in horizons:
        future = panel.assign(year=panel["year"] - h)
        pairs = panel.merge(future, on=["firm", "year"], suffixes=("", "_h"))
        diff = (pairs["code"] - pairs["code_h"]).abs().clip(upper=3).astype(int)
        shares = diff.value_counts(normalize=True).reindex(range(4), fill_value=0) * 100
        table[f"{h} year{'s' if h > 1 else ''} (%)"] = [f"{v:.2f}" for v in shares] + ["100.00"]
    return pd.DataFrame(table)


def plot_missing_ratings(data: pd.DataFrame, path, target="SPR"):
    """Bar chart of the raw panel against the rated observations."""
    total, rated = len(data), int(data[target].notna().sum())
    missing = total - rated
    fig, ax = plt.subplots(figsize=(10, 3.1), dpi=200)
    ax.barh([1], [total], color="#c3c2b8", height=0.6)
    ax.barh([0], [rated], color="#257de0", height=0.6)
    ax.barh([0], [missing], left=rated, color="white", height=0.6, edgecolor="#9a9a9a", linestyle="--", lw=1)
    for y, v in [(1, total), (0, rated)]:
        ax.text(total * 1.015, y, f"{v:,}", va="center", fontsize=12, color=TEXT)
    ax.text(total, -0.55, f"{missing:,} missing ratings", ha="right", va="top", fontsize=12, color="#555555")
    ax.set_yticks([1, 0], ["Raw panel", "Rated observations"], fontsize=12)
    ax.tick_params(length=0); ax.set_xticks([]); ax.set_xlim(0, total * 1.12); ax.set_ylim(-0.9, 1.45)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.text(0.02, 0.93, "Few observations of the panel lack a rating", fontsize=15, color=TEXT)
    fig.text(0.02, 0.84, f"{missing:,} firm-years have no rating, {missing / total:.2%} of the raw panel",
             fontsize=11.5, color="#555555")
    fig.subplots_adjust(left=0.25, right=0.97, top=0.76, bottom=0.12)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white"); plt.close(fig)
    return path


def retained_drivers_table(drivers, vif_results=None) -> pd.DataFrame:
    """Code, definition and category of the drivers kept after the VIF screen."""
    table = pd.DataFrame({"Code": drivers, "Definition": [DEFINITIONS.get(d, d) for d in drivers],
                          "Category": [CATEGORIES.get(d, "Other") for d in drivers]})
    if vif_results is not None:
        vif = vif_results.set_index("Risk driver")["VIF"]
        table["VIF"] = [f"{vif[d]:.2f}" for d in drivers]
    order = list(dict.fromkeys(CATEGORIES.values()))
    return table.sort_values("Category", key=lambda s: s.map(order.index), kind="stable").reset_index(drop=True)


def _fmt(x):
    text = f"{x:.2g}" if abs(x) < 1 else f"{x:.1f}" if abs(x) < 10 else f"{x:.0f}"
    return text.replace("-", "\u2212") if "e" not in text else text


def _monotonicity(means: pd.Series, tol: float = 0.03) -> str:
    """Describe the pattern of grade means ordered from CCC/C to AAA."""
    values, grades = means.to_numpy(), list(means.index)
    span = values.max() - values.min()
    if span == 0:
        return "Flat"
    steps = np.diff(values) / span
    signs = np.where(steps > tol, 1, np.where(steps < -tol, -1, 0))
    if (signs >= 0).all() and (signs > 0).any():
        return "Increasing on all grades" if (signs > 0).all() else "Increasing, with flat steps"
    if (signs <= 0).all() and (signs < 0).any():
        return "Decreasing on all grades" if (signs < 0).all() else "Decreasing, with flat steps"
    if (signs == 0).all():
        return f"Flat, between {_fmt(values.min())} and {_fmt(values.max())}"
    top, low = int(values.argmax()), int(values.argmin())
    if 0 < top < len(values) - 1 and (signs[:top] >= 0).all() and (signs[top:] <= 0).all():
        return f"Peak at {grades[top]}, then decreasing"
    if 0 < low < len(values) - 1 and (signs[:low] <= 0).all() and (signs[low:] >= 0).all():
        return f"U-shaped, minimum at {grades[low]}"
    if (signs[:-1] >= 0).all():
        return f"Increasing up to {grades[-2]}, dip at {grades[-1]}"
    if (signs[:-1] <= 0).all():
        return f"Decreasing up to {grades[-2]}, slight rise at {grades[-1]}"
    return f"Non-monotonic (maximum at {grades[top]}, minimum at {grades[low]})"


def risk_sense_table(train: pd.DataFrame, drivers, grades_low_to_high, target="SPR") -> pd.DataFrame:
    """Expected sense, observed sense of the grade means and their monotonicity."""
    rows = []
    for d in drivers:
        means = train.groupby(target)[d].mean().reindex(grades_low_to_high).dropna()
        rho = stats.spearmanr(np.arange(len(means)), means.to_numpy())[0]
        observed = "None" if abs(rho) < 0.3 else ("Positive" if rho > 0 else "Negative")
        rows.append({
            "Risk driver": f"{d}  {DEFINITIONS.get(d, d)}",
            "Expected sense": EXPECTED_SENSE.get(d, "To discuss"),
            f"Observed sense ({grades_low_to_high[0]} → {grades_low_to_high[-1]})":
                f"{observed} ({_fmt(means.iloc[0])} → {_fmt(means.iloc[-1])})",
            "Monotonicity of the mean": _monotonicity(means),
        })
    return pd.DataFrame(rows)


def best_models_table(results: dict, n: int = 5) -> tuple[pd.DataFrame, str]:
    """Top models by penalized Somers' D under the same rule as the validation model."""
    rows = [r for r in results["rows"] if r.get("penalized") is not None]
    eligible = [r for r in rows if r.get("eligible")]
    if eligible:
        pool, rule = eligible, "All five training criteria"
    else:
        pool = [r for r in rows if all(r.get(k) for k in ("global_ok", "wald_ok", "sign_ok"))]
        rule = "Global significance, slope significance and coefficient signs"
    pool = sorted(pool, key=lambda r: (-r["penalized"], r["k"], r["drivers"]))[:n]
    table = pd.DataFrame([{
        "Rank": i, "Risk drivers": ", ".join(r["drivers"]),
        "D train": f"{r['somers'][0]:.4f}", "D test": f"{r['somers'][1]:.4f}",
        "D OOT": f"{r['somers'][2]:.4f}", "Penalized D": f"{r['penalized']:.4f}",
    } for i, r in enumerate(pool, start=1)])
    return table, rule


def final_model_table(train: pd.DataFrame, drivers, grades_low_to_high, target="SPR") -> pd.DataFrame:
    """Refit the selected model on the capped training set; thresholds and slopes with Wald p-values."""
    sample = train[[target, *drivers]].dropna()
    y = pd.Categorical(sample[target], categories=grades_low_to_high, ordered=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = OrderedModel(pd.Series(y, index=sample.index), sample[drivers], distr="logit").fit(
            method="bfgs", disp=False, maxiter=2000, gtol=1e-8)
    k = len(drivers)
    params, cov = fit.params.to_numpy(), fit.cov_params().to_numpy()
    raw = params[k:]
    thresholds = np.cumsum(np.r_[raw[0], np.exp(raw[1:])])
    jac = np.zeros((len(raw), len(raw)))
    for j in range(len(raw)):
        jac[j, 0] = 1
        jac[j, 1:j + 1] = np.exp(raw[1:j + 1])
    th_se = np.sqrt(np.diag(jac @ cov[k:, k:] @ jac.T))
    rows = []

    def p_text(z):
        p = 2 * stats.norm.sf(abs(z))
        return "< 0.0001" if p < 1e-4 else f"{p:.4f}"
    for j, (t, s) in enumerate(zip(thresholds, th_se), start=1):
        rows.append({"Risk category": "Thresholds" if j == 1 else "", "Parameter": f"θ{j}",
                     "Coefficient": f"{t:.4f}", "Standard error": f"{s:.4f}", "Pr > χ²": p_text(t / s)})
    se = fit.bse.to_numpy()[:k]
    order = sorted(range(k), key=lambda i: list(dict.fromkeys(CATEGORIES.values())).index(CATEGORIES.get(drivers[i], "Market")))
    last = None
    for i in order:
        cat = CATEGORIES.get(drivers[i], "Other")
        rows.append({"Risk category": cat if cat != last else "",
                     "Parameter": f"{drivers[i]} · {DEFINITIONS.get(drivers[i], drivers[i])}",
                     "Coefficient": f"{params[i]:.4f}", "Standard error": f"{se[i]:.4f}",
                     "Pr > χ²": p_text(params[i] / se[i])})
        last = cat
    return pd.DataFrame(rows)


def split_table(train, test, oot, date="datadate_eoy") -> pd.DataFrame:
    """Size and period of the Train, Test and OOT samples."""
    def period(*frames):
        years = pd.concat([pd.to_datetime(f[date]).dt.year for f in frames])
        return f"{years.min()}\u2013{years.max()}"
    sizes = [len(train), len(test), len(oot)]
    total = sum(sizes)
    table = pd.DataFrame({
        "Dataset": ["Train", "Test", "OOT"],
        "Period": [period(train), period(test), period(oot)],
        "Observations": [f"{n:,}" for n in sizes],
        "Share (%)": [f"{100 * n / total:.1f}" for n in sizes],
    })
    total_row = pd.DataFrame([{"Dataset": "Total", "Period": period(train, test, oot),
                               "Observations": f"{total:,}", "Share (%)": "100.0"}])
    return pd.concat([table, total_row], ignore_index=True)


def replication_table(confusion_matrices: dict) -> pd.DataFrame:
    """Replication, overestimation and underestimation rates for each sample."""
    columns = {}
    for name, matrix in confusion_matrices.items():
        counts = matrix.drop(index="Total", columns="Total").to_numpy()
        positions = np.arange(len(counts))
        # Rows and columns run from AAA to CCC/C: a positive gap means a better predicted grade.
        gap = positions[:, None] - positions[None, :]
        total = counts.sum()
        share = lambda mask: 100 * counts[mask].sum() / total
        columns[name] = [share(np.abs(gap) == 0), share(np.abs(gap) <= 1), share(np.abs(gap) <= 2),
                         share(np.abs(gap) <= 3), share(gap > 0), share(gap < 0)]
    table = pd.DataFrame(columns, index=[
        "Exact replication", "Within 1 grade", "Within 2 grades", "Within 3 grades",
        "Overestimation (predicted > observed)", "Underestimation (predicted < observed)"])
    table = table.map(lambda v: f"{v:.2f}")
    return table.rename_axis("Rate (%)").reset_index()


def save_replication_table(confusion_matrices: dict, output_dir) -> pd.DataFrame:
    """Build the replication table and save it as PNG."""
    table = replication_table(confusion_matrices)
    render_table(table, Path(output_dir) / "table_replication_rates.png")
    return table


def save_article_tables(data, train, vif_drivers, vif_results, lasso_drivers, results, validation_drivers,
                        grades_low_to_high, output_dir) -> dict:
    """Build the four article tables, save them as PNG and return them."""
    out = Path(output_dir)
    overview = panel_overview_table(data)
    render_table(overview, out / "table_panel_overview.png")
    plot_missing_ratings(data, out / "missing_ratings.png")
    grades = grade_distribution_table(data.dropna(subset=["SPR"]), list(grades_low_to_high)[::-1])
    render_table(grades, out / "table_grade_distribution.png", bold_rows=(len(grades) - 1,))
    changes = rating_change_table(data.dropna(subset=["SPR"]), list(grades_low_to_high)[::-1])
    render_table(changes, out / "table_rating_changes.png", bold_rows=(len(changes) - 1,))
    from c_data_splitting import split_data
    split = split_table(*split_data(data.dropna(subset=["SPR"]), test_size=0.30, random_state=42))
    render_table(split, out / "table_data_split.png", bold_rows=(len(split) - 1,))
    retained = retained_drivers_table(vif_drivers, vif_results)
    sense = risk_sense_table(train, lasso_drivers, grades_low_to_high)
    best, rule = best_models_table(results)
    final = final_model_table(train, validation_drivers, grades_low_to_high)
    render_table(retained, out / "table_retained_drivers.png", mono_cols=("Code",))
    render_table(sense, out / "table_risk_sense.png")
    render_table(best, out / "table_best_models.png", bold_cells=[(0, len(best.columns) - 1)], bold_rows=())
    render_table(final, out / "table_final_model.png")
    return {"overview": overview, "grades": grades, "changes": changes, "split": split, "retained": retained, "sense": sense, "best": best, "best_rule": rule, "final": final}
