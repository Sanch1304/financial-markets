"""Multi-sheet Excel workbook generator with charts, formulas, and conditional formatting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.chart import LineChart, Reference
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

from src.risk_analytics import PortfolioBacktestResult
from src.volatility_modeling import VolatilityModelingResult


HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
SUBHEADER_FILL = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
SUMMARY_FILL = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
TITLE_FONT = Font(name="Calibri", size=14, bold=True, color="1F4E78")
SECTION_FONT = Font(name="Calibri", size=11, bold=True, color="1F4E78")
BOLD_FONT = Font(name="Calibri", size=10, bold=True)
BODY_FONT = Font(name="Calibri", size=10)
THIN_BORDER = Border(
    left=Side(style="thin", color="D9D9D9"),
    right=Side(style="thin", color="D9D9D9"),
    top=Side(style="thin", color="D9D9D9"),
    bottom=Side(style="thin", color="D9D9D9"),
)


def _style_table(
    ws: openpyxl.worksheet.worksheet.Worksheet,
    start_row: int,
    df: pd.DataFrame,
    percent_cols: set[str] | None = None,
    decimal_cols: set[str] | None = None,
    int_cols: set[str] | None = None,
    start_col: int = 1,
) -> int:
    """Write a DataFrame to a worksheet with styled headers, borders, and number formatting."""
    percent_cols = percent_cols or set()
    decimal_cols = decimal_cols or set()
    int_cols = int_cols or set()

    for col_offset, col_name in enumerate(df.columns):
        cell = ws.cell(row=start_row, column=start_col + col_offset, value=str(col_name))
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER

    for row_offset, record in enumerate(df.itertuples(index=False), start=1):
        r_idx = start_row + row_offset
        for col_offset, (col_name, val) in enumerate(zip(df.columns, record)):
            clean_val: Any = None if pd.isna(val) else val
            if hasattr(clean_val, "item"):
                clean_val = clean_val.item()
            cell = ws.cell(row=r_idx, column=start_col + col_offset, value=clean_val)
            cell.font = BODY_FONT
            cell.border = THIN_BORDER
            if col_name in percent_cols:
                cell.number_format = "0.00%"
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif col_name in decimal_cols:
                cell.number_format = "0.000"
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif col_name in int_cols:
                cell.number_format = "#,##0"
                cell.alignment = Alignment(horizontal="right", vertical="center")
            else:
                cell.alignment = Alignment(
                    horizontal="left" if isinstance(clean_val, str) else "right",
                    vertical="center",
                )

    return start_row + len(df)


def _auto_fit_columns(ws: openpyxl.worksheet.worksheet.Worksheet, min_width: int = 11, max_width: int = 34) -> None:
    """Set column widths based on cell string lengths."""
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = 0
        for cell in col:
            if cell.value is None:
                continue
            text = str(cell.value)
            if text.startswith("="):
                continue
            max_len = max(max_len, len(text))
        ws.column_dimensions[col_letter].width = max(min_width, min(max_width, max_len + 4))


def generate_excel_report(
    output_path: Path,
    asset_metrics_df: pd.DataFrame,
    corr_matrix: pd.DataFrame,
    backtest: PortfolioBacktestResult,
    vol_result: VolatilityModelingResult,
    sql_audits: dict[str, pd.DataFrame],
    metadata: dict[str, Any],
) -> Path:
    """Create a multi-sheet analytical Excel workbook with embedded charts and formulas."""
    wb = openpyxl.Workbook()

    # 1. Executive Summary
    ws_exec = wb.active
    ws_exec.title = "Executive_Summary"
    ws_exec["A1"] = "Financial Market Risk & Portfolio Analytics Report"
    ws_exec["A1"].font = TITLE_FONT

    meta_items = [
        ("Sample Period", f"{metadata['start_date']} to {metadata['end_date']}"),
        ("Database Backend", str(metadata["db_backend"]).upper()),
        ("Benchmark", str(metadata["benchmark_ticker"])),
        ("Risk-Free Rate", float(metadata["risk_free_rate"])),
        ("Target Vol Overlay", float(metadata["target_annual_vol"])),
    ]
    for idx, (label, val) in enumerate(meta_items, start=3):
        c_lbl = ws_exec.cell(row=idx, column=1, value=label)
        c_lbl.font = BOLD_FONT
        c_lbl.fill = SUBHEADER_FILL
        c_lbl.border = THIN_BORDER
        c_val = ws_exec.cell(row=idx, column=2, value=val)
        c_val.font = BODY_FONT
        c_val.border = THIN_BORDER
        if "Rate" in label or "Vol" in label:
            c_val.number_format = "0.00%"

    ws_exec["A9"] = "Portfolio Strategy Performance & Risk Comparison"
    ws_exec["A9"].font = SECTION_FONT

    port_cols = [
        "entity_name",
        "cumulative_return",
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "calmar_ratio",
        "max_drawdown",
        "var_95",
        "cvar_95",
        "beta_vs_benchmark",
    ]
    port_view = backtest.metrics_table[port_cols].rename(
        columns={
            "entity_name": "Strategy",
            "cumulative_return": "Cumulative Return",
            "annualized_return": "Ann. Return",
            "annualized_volatility": "Ann. Volatility",
            "sharpe_ratio": "Sharpe Ratio",
            "sortino_ratio": "Sortino Ratio",
            "calmar_ratio": "Calmar Ratio",
            "max_drawdown": "Max Drawdown",
            "var_95": "Daily VaR (95%)",
            "cvar_95": "Daily CVaR (95%)",
            "beta_vs_benchmark": "Beta vs SPY",
        }
    )
    pct_cols = {
        "Cumulative Return",
        "Ann. Return",
        "Ann. Volatility",
        "Max Drawdown",
        "Daily VaR (95%)",
        "Daily CVaR (95%)",
    }
    dec_cols = {"Sharpe Ratio", "Sortino Ratio", "Calmar Ratio", "Beta vs SPY"}
    last_port_row = _style_table(ws_exec, 10, port_view, percent_cols=pct_cols, decimal_cols=dec_cols)

    # Excel dynamic formula summary row
    avg_row = last_port_row + 1
    ws_exec.cell(row=avg_row, column=1, value="Strategy Average").font = BOLD_FONT
    ws_exec.cell(row=avg_row, column=1).fill = SUMMARY_FILL
    ws_exec.cell(row=avg_row, column=1).border = THIN_BORDER
    for c_idx in range(2, len(port_view.columns) + 1):
        col_ltr = get_column_letter(c_idx)
        col_title = port_view.columns[c_idx - 1]
        cell = ws_exec.cell(row=avg_row, column=c_idx, value=f"=AVERAGE({col_ltr}11:{col_ltr}{last_port_row})")
        cell.font = BOLD_FONT
        cell.fill = SUMMARY_FILL
        cell.border = THIN_BORDER
        cell.number_format = "0.00%" if col_title in pct_cols else "0.000"

    # Weights table
    weights_start = avg_row + 2
    ws_exec.cell(row=weights_start, column=1, value="Optimal Portfolio Allocation Weights").font = SECTION_FONT
    weights_df = pd.DataFrame(backtest.weights).reset_index().rename(columns={"index": "Ticker"})
    weight_pct_cols = set(backtest.weights.keys())
    last_w_row = _style_table(ws_exec, weights_start + 1, weights_df, percent_cols=weight_pct_cols)

    sum_row = last_w_row + 1
    ws_exec.cell(row=sum_row, column=1, value="Total Allocation").font = BOLD_FONT
    ws_exec.cell(row=sum_row, column=1).fill = SUMMARY_FILL
    ws_exec.cell(row=sum_row, column=1).border = THIN_BORDER
    for c_idx in range(2, len(weights_df.columns) + 1):
        col_ltr = get_column_letter(c_idx)
        cell = ws_exec.cell(
            row=sum_row,
            column=c_idx,
            value=f"=SUM({col_ltr}{weights_start + 2}:{col_ltr}{last_w_row})",
        )
        cell.font = BOLD_FONT
        cell.fill = SUMMARY_FILL
        cell.border = THIN_BORDER
        cell.number_format = "0.00%"

    # Volatility-Targeted Overlay comparison
    vt_start = sum_row + 2
    ws_exec.cell(row=vt_start, column=1, value="Out-of-Sample Volatility-Targeted Portfolio Evaluation").font = SECTION_FONT
    vt_cols = [
        "entity_name",
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown",
        "var_95",
        "cvar_95",
    ]
    vt_view = vol_result.vol_targeted_comparison_df[vt_cols].rename(
        columns={
            "entity_name": "Strategy (OOS)",
            "annualized_return": "Ann. Return",
            "annualized_volatility": "Ann. Volatility",
            "sharpe_ratio": "Sharpe Ratio",
            "sortino_ratio": "Sortino Ratio",
            "max_drawdown": "Max Drawdown",
            "var_95": "Daily VaR (95%)",
            "cvar_95": "Daily CVaR (95%)",
        }
    )
    _style_table(ws_exec, vt_start + 1, vt_view, percent_cols=pct_cols, decimal_cols=dec_cols)
    ws_exec.freeze_panes = "A11"
    _auto_fit_columns(ws_exec)

    # 2. Asset Risk Metrics & Statistical Diagnostics
    ws_assets = wb.create_sheet("Asset_Risk_Metrics")
    ws_assets["A1"] = "Individual Asset Risk & Return Metrics"
    ws_assets["A1"].font = TITLE_FONT
    asset_view = asset_metrics_df[port_cols].rename(
        columns={
            "entity_name": "Ticker",
            "cumulative_return": "Cumulative Return",
            "annualized_return": "Ann. Return",
            "annualized_volatility": "Ann. Volatility",
            "sharpe_ratio": "Sharpe Ratio",
            "sortino_ratio": "Sortino Ratio",
            "calmar_ratio": "Calmar Ratio",
            "max_drawdown": "Max Drawdown",
            "var_95": "Daily VaR (95%)",
            "cvar_95": "Daily CVaR (95%)",
            "beta_vs_benchmark": "Beta vs SPY",
        }
    )
    last_asset_row = _style_table(ws_assets, 3, asset_view, percent_cols=pct_cols, decimal_cols=dec_cols)

    diag_start = last_asset_row + 2
    ws_assets.cell(row=diag_start, column=1, value="Statistical Diagnostics & Volatility Clustering").font = SECTION_FONT
    _style_table(
        ws_assets,
        diag_start + 1,
        vol_result.diagnostics_df,
        decimal_cols={
            "mean_daily_bps",
            "daily_std_pct",
            "ann_vol_pct",
            "skewness",
            "excess_kurtosis",
            "jarque_bera_stat",
            "jarque_bera_pval",
            "sq_ret_acf_lag1",
            "sq_ret_acf_lag5",
        },
        int_cols={"observations"},
    )
    ws_assets.freeze_panes = "A4"
    _auto_fit_columns(ws_assets)

    # 3. Correlation Matrix
    ws_corr = wb.create_sheet("Correlation_Matrix")
    ws_corr["A1"] = "Cross-Asset Daily Return Correlation Matrix"
    ws_corr["A1"].font = TITLE_FONT
    corr_df = corr_matrix.reset_index().rename(columns={"index": "Ticker"})
    corr_last_row = _style_table(
        ws_corr, 3, corr_df, decimal_cols=set(corr_matrix.columns)
    )
    max_col_ltr = get_column_letter(len(corr_df.columns))
    ws_corr.conditional_formatting.add(
        f"B4:{max_col_ltr}{corr_last_row}",
        ColorScaleRule(
            start_type="num",
            start_value=-1,
            start_color="5A8AC6",
            mid_type="num",
            mid_value=0,
            mid_color="FFFFFF",
            end_type="num",
            end_value=1,
            end_color="F8696B",
        ),
    )
    _auto_fit_columns(ws_corr)

    # 4. Portfolio Backtest & Cumulative Returns Chart
    ws_bt = wb.create_sheet("Portfolio_Backtest")
    ws_bt["A1"] = "Cumulative Portfolio Returns (Daily)"
    ws_bt["A1"].font = TITLE_FONT
    cum_df = backtest.cumulative_returns.copy()
    cum_df.index = cum_df.index.strftime("%Y-%m-%d")
    cum_df = cum_df.reset_index().rename(columns={"trade_date": "Date", "index": "Date"})
    bt_pct_cols = set(backtest.cumulative_returns.columns)
    bt_last_row = _style_table(ws_bt, 3, cum_df, percent_cols=bt_pct_cols)

    chart_bt = LineChart()
    chart_bt.title = "Cumulative Return by Portfolio Strategy"
    chart_bt.style = 10
    chart_bt.y_axis.title = "Cumulative Return"
    chart_bt.x_axis.title = "Trading Date"
    chart_bt.width = 24
    chart_bt.height = 12
    data_ref = Reference(ws_bt, min_col=2, max_col=len(cum_df.columns), min_row=3, max_row=bt_last_row)
    cats_ref = Reference(ws_bt, min_col=1, min_row=4, max_row=bt_last_row)
    chart_bt.add_data(data_ref, titles_from_data=True)
    chart_bt.set_categories(cats_ref)
    ws_bt.add_chart(chart_bt, f"{get_column_letter(len(cum_df.columns) + 2)}3")
    ws_bt.freeze_panes = "B4"
    _auto_fit_columns(ws_bt)

    # 5. Volatility Forecasts & TimeSeriesSplit CV
    ws_vol = wb.create_sheet("Volatility_Forecasts")
    ws_vol["A1"] = "Time-Series Cross-Validation: 21-Day Forward Volatility Forecasting"
    ws_vol["A1"].font = TITLE_FONT

    cv_last_row = _style_table(
        ws_vol,
        3,
        vol_result.cv_summary_df,
        percent_cols={"rmse", "mae"},
        decimal_cols={"r2", "qlike"},
        int_cols={"oos_observations"},
    )

    fold_start = cv_last_row + 2
    ws_vol.cell(row=fold_start, column=1, value="Per-Fold Expanding Window Metrics (TimeSeriesSplit)").font = SECTION_FONT
    fold_last_row = _style_table(
        ws_vol,
        fold_start + 1,
        vol_result.fold_metrics_df,
        percent_cols={"rmse", "mae"},
        decimal_cols={"r2", "qlike"},
        int_cols={"fold_id", "n_samples"},
    )

    # Pivot OOS predictions for side-by-side series and chart
    oos = vol_result.oos_predictions_df
    actual_series = (
        oos.groupby("trade_date", as_index=True)["actual_realized_vol"]
        .first()
        .rename("Actual_Realized_Vol")
    )
    pivoted_preds = oos.pivot(index="trade_date", columns="model_name", values="predicted_vol")
    vol_ts_df = pd.concat([actual_series, pivoted_preds], axis=1).sort_index().reset_index()
    vol_ts_start = fold_last_row + 2
    ws_vol.cell(row=vol_ts_start, column=1, value="Out-of-Sample Volatility Forecast Series").font = SECTION_FONT
    vol_pct_cols = set(vol_ts_df.columns) - {"trade_date"}
    vol_ts_last = _style_table(ws_vol, vol_ts_start + 1, vol_ts_df, percent_cols=vol_pct_cols)

    chart_vol = LineChart()
    chart_vol.title = "Out-of-Sample Volatility: Actual vs ML & EWMA Forecasts"
    chart_vol.style = 10
    chart_vol.y_axis.title = "Annualized Volatility"
    chart_vol.x_axis.title = "Date"
    chart_vol.width = 24
    chart_vol.height = 12
    v_data = Reference(
        ws_vol,
        min_col=2,
        max_col=len(vol_ts_df.columns),
        min_row=vol_ts_start + 1,
        max_row=vol_ts_last,
    )
    v_cats = Reference(ws_vol, min_col=1, min_row=vol_ts_start + 2, max_row=vol_ts_last)
    chart_vol.add_data(v_data, titles_from_data=True)
    chart_vol.set_categories(v_cats)
    ws_vol.add_chart(chart_vol, f"{get_column_letter(len(vol_ts_df.columns) + 2)}{vol_ts_start + 1}")
    _auto_fit_columns(ws_vol)

    # 6. SQL Audit Queries
    ws_sql = wb.create_sheet("SQL_Audit")
    ws_sql["A1"] = "Database SQL Window-Function & Table Audit"
    ws_sql["A1"].font = TITLE_FONT
    ws_sql["A3"] = "SQL Drawdown & Return Audit (from DB Window Functions)"
    ws_sql["A3"].font = SECTION_FONT
    dd_audit = sql_audits["sql_drawdown_audit"]
    last_sql_row = _style_table(
        ws_sql,
        4,
        dd_audit,
        decimal_cols={"sql_max_drawdown_pct", "sql_ann_return_pct"},
        int_cols={"trading_days"},
    )
    cnt_start = last_sql_row + 2
    ws_sql.cell(row=cnt_start, column=1, value="Database Table Row Counts").font = SECTION_FONT
    _style_table(ws_sql, cnt_start + 1, sql_audits["sql_table_counts"], int_cols={"row_count"})
    _auto_fit_columns(ws_sql)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)
    return output_path
