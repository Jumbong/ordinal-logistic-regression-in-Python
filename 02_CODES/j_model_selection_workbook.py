"""Export the exhaustive model search to an Excel workbook (one sheet per model size)."""

from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

CRITERIA = [
    ("Global significance", "global_ok"),
    ("Slope significance", "wald_ok"),
    ("Coefficient signs", "sign_ok"),
    ("Proportional odds", "po_ok"),
    ("Residual independence", "lag_ok"),
]
SAMPLES = ["Train", "Test", "OOT"]
ERROR_BINS = ["Exact grade", "1 grade", "2 grades", "More than 2", "Total"]
ISSUE_KEYS = ["fit_error", "po_error", "brant_error", "mnlogit_error"]

TITLE = Font(bold=True, size=14)
SUBTITLE = Font(italic=True, color="595959")
HEADER = Font(bold=True, color="FFFFFF")
GROUP = Font(bold=True, color="1F3B57")
HEADER_FILL = PatternFill("solid", fgColor="1F3B57")
GROUP_FILL = PatternFill("solid", fgColor="DCE6F0")
OK_FONT, KO_FONT = Font(color="006100"), Font(color="9C0006")
THIN = Border(bottom=Side(style="thin", color="BFBFBF"))


def _flag(value):
    return "n/a" if value is None else ("OK" if value else "KO")


def _issues(row):
    return "; ".join(str(row[key]) for key in ISSUE_KEYS if row.get(key)) or None


def _model_columns(results: dict, n_cuts: int, n_lags: int) -> list[tuple[str, str, callable]]:
    """(group, column name, getter) for every column of a model sheet."""
    drivers = results["drivers"]
    cols = [
        ("Model selection", "Risk drivers", lambda r: ", ".join(r["drivers"])),
        ("Model selection", "All five criteria", lambda r: _flag(r.get("eligible"))),
        ("Model selection", "Eligible rank", lambda r: r.get("eligible_rank")),
        ("Model selection", "Penalized Somers’ D", lambda r: r.get("penalized")),
    ]
    cols += [("Training criteria at 5%", name, lambda r, k=key: _flag(r.get(k))) for name, key in CRITERIA]
    cols += [("Discrimination", f"{s} Somers’ D", lambda r, i=i: (r.get("somers") or [None] * 3)[i])
             for i, s in enumerate(SAMPLES)]
    cols += [
        ("Training diagnostics", "Training log-likelihood", lambda r: r.get("train_ll")),
        ("Training diagnostics", "Global LR", lambda r: r.get("global_lr")),
        ("Training diagnostics", "Global df", lambda r: r["k"]),
        ("Training diagnostics", "Global p-value", lambda r: r.get("global_p")),
        ("Training diagnostics", "Largest slope p-value", lambda r: r.get("slope_p_max")),
        ("Training diagnostics", "Drivers with sign mismatch", lambda r: ", ".join(r.get("sign_failures") or []) or None),
        ("Training diagnostics", "Proportional odds LR", lambda r: r.get("po_lr")),
        ("Training diagnostics", "Proportional odds df", lambda r: r.get("po_df")),
        ("Training diagnostics", "Proportional odds p-value", lambda r: r.get("po_p")),
        ("Training diagnostics", "Ordering constraint active",
         lambda r: None if r.get("po_constraint_active") is None else ("Yes" if r["po_constraint_active"] else "No")),
        ("Brant · R-compatible", "Brant chi-square", lambda r: r.get("brant_stat")),
        ("Brant · R-compatible", "Brant df", lambda r: r.get("brant_df")),
        ("Brant · R-compatible", "Brant p-value", lambda r: r.get("brant_p")),
        ("Brant · R-compatible", "Brant decision", lambda r: _flag(r.get("brant_ok"))),
        ("Multinomial fit comparison", "Multinomial log-likelihood", lambda r: r.get("mnlogit_ll")),
        ("Multinomial fit comparison", "Multinomial twice log-likelihood gain", lambda r: r.get("mnlogit_twice_ll_gain")),
        ("Multinomial fit comparison", "Multinomial extra parameters", lambda r: r.get("mnlogit_extra_parameters")),
        ("Residual autocorrelation", "Residual lag-1 ACF", lambda r: r.get("lag_r")),
        ("Residual autocorrelation", "Firm-clustered lag-1 p-value", lambda r: r.get("lag_p")),
        ("Residual autocorrelation", "Lag-1 pairs", lambda r: results["lag_pairs"]),
        ("Residual autocorrelation", "Lag-1 firms", lambda r: results["lag_firms"]),
    ]
    for i, s in enumerate(SAMPLES):
        cols += [(f"Grade differences · {s}", f"{s} · {b}",
                  lambda r, i=i, j=j: (r.get("grade_errors") or [[None] * 5] * 3)[i][j])
                 for j, b in enumerate(ERROR_BINS)]
    cols += [("Ordered cutpoints", f"Intercept {j + 1}",
              lambda r, j=j: (r.get("intercepts") or [None] * n_cuts)[j]) for j in range(n_cuts)]

    def by_driver(key, name):
        return lambda r: dict(zip(r["drivers"], r.get(key) or [])).get(name)
    cols += [("Slopes on capped input scale", f"Slope · {d}", by_driver("slopes", d)) for d in drivers]
    cols += [("Slope Wald p-values", f"Wald p · {d}", by_driver("slope_p", d)) for d in drivers]
    cols += [("Fit status", "Fit or diagnostic issue", _issues)]
    cols += [("Pseudo-residual ACF · annual lags", f"ACF · Lag {lag}",
              lambda r, lag=lag: (r.get("residual_acf") or [None] * n_lags)[lag - 1]) for lag in range(2, n_lags + 1)]
    return cols


def _style_flag(cell):
    if cell.value == "OK":
        cell.font = OK_FONT
    elif cell.value == "KO":
        cell.font = KO_FONT


def _summary_sheet(ws, results, validation_row, validation_rule, rows):
    n_models, n_drivers = len(rows), len(results["drivers"])
    train_n, test_n, oot_n = results["observations"]
    n_eligible = sum(bool(r.get("eligible")) for r in rows)
    ws["A2"], ws["A2"].font = "Ordinal credit rating model selection on synthetic data", TITLE
    ws["A3"] = (f"{n_models:,} combinations · {n_drivers} candidate drivers · "
                f"Train {train_n:,} · Test {test_n:,} · OOT {oot_n:,}")
    ws["A3"].font = SUBTITLE
    result = (f"{n_eligible:,} models passed all five training criteria." if n_eligible
              else "No model passed all five training criteria.")
    for r, (label, value) in enumerate([
        ("Selection result", result),
        ("Validation model", ", ".join(validation_row["drivers"])),
        ("Penalized Somers’ D", validation_row.get("penalized")),
    ], start=5):
        ws.cell(r, 1, label).font = Font(bold=True)
        ws.cell(r, 2, value)
    ws.cell(7, 3, validation_rule)
    ws.cell(7, 2).number_format = "0.0000"

    header = ["Number of drivers", "Models fitted", "Eligible", "Global significance KO",
              "Slope significance KO", "Signs KO", "Cumulative LRT KO", "Residual independence KO",
              "Brant KO", "Fit or diagnostic issues"]
    for c, name in enumerate(header, start=1):
        cell = ws.cell(9, c, name)
        cell.font, cell.fill = HEADER, HEADER_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    table = pd.DataFrame(rows)
    for r, (k, g) in enumerate(table.groupby("k"), start=10):
        values = [k, len(g), int(g["eligible"].fillna(False).astype(bool).sum())]
        values += [int((g[key] == False).sum()) if key in g else 0  # noqa: E712
                   for key in ("global_ok", "wald_ok", "sign_ok", "po_ok", "lag_ok", "brant_ok")]
        values += [int(g.reindex(columns=ISSUE_KEYS).notna().any(axis=1).sum())]
        for c, v in enumerate(values, start=1):
            ws.cell(r, c, v).border = THIN
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 18
    for c in range(3, len(header) + 1):
        ws.column_dimensions[get_column_letter(c)].width = 16
    ws.row_dimensions[9].height = 32


def _model_sheet(ws, k, rows, columns):
    rows = sorted(rows, key=lambda r: (r.get("penalized") is None, -(r.get("penalized") or 0), r["drivers"]))
    n_eligible = sum(bool(r.get("eligible")) for r in rows)
    ws["A2"], ws["A2"].font = f"Models with {k} risk driver{'s' if k > 1 else ''}", TITLE
    ws["A3"], ws["A3"].font = f"{len(rows):,} combinations · {n_eligible:,} eligible", SUBTITLE
    start = 1
    for c, (group, name, _) in enumerate(columns, start=1):
        if c == len(columns) or columns[c][0] != group:
            ws.cell(4, start, group).font = GROUP
            for cc in range(start, c + 1):
                ws.cell(4, cc).fill = GROUP_FILL
            if c > start:
                ws.merge_cells(start_row=4, start_column=start, end_row=4, end_column=c)
            start = c + 1
        cell = ws.cell(5, c, name)
        cell.font, cell.fill = HEADER, HEADER_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[get_column_letter(c)].width = 34 if c == 1 else 14
    ws.row_dimensions[5].height = 45
    for r, row in enumerate(rows, start=6):
        for c, (_, name, get) in enumerate(columns, start=1):
            cell = ws.cell(r, c, get(row))
            if isinstance(cell.value, float):
                cell.number_format = "0.00E+00" if "p-value" in name or name.startswith("Wald p") else "0.0000"
            _style_flag(cell)
    ws.freeze_panes = "B6"
    ws.auto_filter.ref = f"A5:{get_column_letter(len(columns))}{max(5, len(rows) + 5)}"


def export_model_selection(results: dict, validation_row: dict, validation_rule: str, path) -> Path:
    """Write the Summary sheet and one sheet per number of risk drivers; return the path."""
    rows = results["rows"]
    n_cuts = len(results["grades"]) - 1
    n_lags = len(results["acf_pair_counts"])
    columns = _model_columns(results, n_cuts, n_lags)
    wb = Workbook()
    _summary_sheet(wb.active, results, validation_row, validation_rule, rows)
    wb.active.title = "Summary"
    for k in sorted({r["k"] for r in rows}):
        _model_sheet(wb.create_sheet(f"K={k}"), k, [r for r in rows if r["k"] == k], columns)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path
