"""Unit and end-to-end integration tests for the Financial Market Risk & Portfolio Analytics pipeline."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import openpyxl
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_LOCAL_PACKAGES = _PROJECT_ROOT / ".packages"
if _LOCAL_PACKAGES.exists() and str(_LOCAL_PACKAGES) not in sys.path:
    sys.path.insert(0, str(_LOCAL_PACKAGES))

from main import run_pipeline
from src.config import DEFAULT_ASSETS, DatabaseConfig, PipelineConfig
from src.data_pipeline import generate_market_data, load_prices_from_csv_dir
from src.risk_analytics import (
    build_returns_matrix,
    compute_drawdown_series,
    compute_rolling_volatility,
    compute_var_cvar,
    optimize_portfolio_weights,
)
from src.volatility_modeling import build_volatility_dataset, evaluate_volatility_models


def test_generate_market_data_invariants() -> None:
    df = generate_market_data(
        assets=DEFAULT_ASSETS[:3],
        start_date="2023-01-02",
        end_date="2023-06-30",
        seed=7,
    )
    assert not df.empty
    assert set(df["ticker"].unique()) == {"SPY", "QQQ", "XLF"}
    assert (df["high_price"] >= df[["open_price", "close_price"]].max(axis=1) - 1e-6).all()
    assert (df["low_price"] <= df[["open_price", "close_price"]].min(axis=1) + 1e-6).all()
    assert (df["volume"] > 0).all()


def test_csv_ingestion(tmp_path: Path) -> None:
    sample = pd.DataFrame(
        {
            "Date": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "Open": [100.0, 101.0, 102.0],
            "High": [102.0, 103.0, 104.0],
            "Low": [99.0, 100.0, 101.0],
            "Close": [101.0, 102.0, 101.5],
            "Volume": [1_000_000, 1_100_000, 950_000],
        }
    )
    sample.to_csv(tmp_path / "SPY.csv", index=False)
    loaded = load_prices_from_csv_dir(tmp_path)
    assert len(loaded) == 3
    assert loaded["ticker"].unique().tolist() == ["SPY"]
    assert pd.isna(loaded["daily_return"].iloc[0])
    assert np.isclose(loaded["daily_return"].iloc[1], (102.0 - 101.0) / 101.0)


def test_drawdown_var_cvar_and_rolling_vol() -> None:
    rets = pd.Series([0.10, -0.20, 0.05, -0.10, 0.02, -0.03, 0.01])
    dd = compute_drawdown_series(rets)
    assert np.isclose(dd.iloc[0], 0.0)
    assert np.isclose(dd.iloc[1], -0.20)

    var_95, cvar_95, _ = compute_var_cvar(rets, confidence=0.95)
    assert cvar_95 <= var_95 < 0.0

    rv = compute_rolling_volatility(rets, window=3, trading_days=252)
    assert rv.iloc[:2].isna().all()
    assert (rv.iloc[2:] > 0).all()


def test_portfolio_optimization_constraints() -> None:
    df = generate_market_data(
        assets=DEFAULT_ASSETS,
        start_date="2022-01-03",
        end_date="2024-12-31",
        seed=42,
    )
    mat = build_returns_matrix(df).drop(columns=["SPY"])
    w_eq = optimize_portfolio_weights(mat, objective="equal_weight")
    w_mv = optimize_portfolio_weights(mat, objective="min_variance")
    w_ms = optimize_portfolio_weights(mat, objective="max_sharpe")

    for w in (w_eq, w_mv, w_ms):
        assert np.isclose(w.sum(), 1.0, atol=1e-6)
        assert (w >= -1e-9).all()

    vol_eq = (mat @ w_eq).std()
    vol_mv = (mat @ w_mv).std()
    assert vol_mv <= vol_eq + 1e-6


def test_volatility_dataset_and_time_series_cv() -> None:
    df = generate_market_data(
        assets=DEFAULT_ASSETS[:4],
        start_date="2022-01-03",
        end_date="2025-06-30",
        seed=11,
    )
    ds = build_volatility_dataset(df, ticker="SPY", horizon_days=21)
    assert "target_forward_vol" in ds.columns
    assert ds["trade_date"].is_monotonic_increasing

    mat = build_returns_matrix(df)
    eq_port = mat.drop(columns=["SPY"]).mean(axis=1)
    vol_res = evaluate_volatility_models(
        prices_df=df,
        portfolio_daily_returns=eq_port,
        ticker="SPY",
        horizon_days=21,
        n_splits=4,
    )
    assert len(vol_res.cv_summary_df) == 5
    assert (vol_res.oos_predictions_df["predicted_vol"] > 0).all()
    assert len(vol_res.vol_targeted_comparison_df) == 2


def test_end_to_end_pipeline_sqlite_and_excel(tmp_path: Path) -> None:
    db_path = tmp_path / "test_market.db"
    out_dir = tmp_path / "outputs"
    cfg = PipelineConfig(
        start_date="2023-01-02",
        end_date="2025-12-31",
        random_seed=99,
        n_cv_splits=3,
        output_dir=out_dir,
        db=DatabaseConfig(backend="sqlite", sqlite_path=db_path),
    )
    summary = run_pipeline(cfg)
    excel_path = Path(summary["excel_report_path"])
    assert excel_path.exists()
    assert db_path.exists()
    assert (out_dir / "pipeline_summary.json").exists()

    wb = openpyxl.load_workbook(excel_path)
    expected_sheets = {
        "Executive_Summary",
        "Asset_Risk_Metrics",
        "Correlation_Matrix",
        "Portfolio_Backtest",
        "Volatility_Forecasts",
        "SQL_Audit",
    }
    assert expected_sheets.issubset(set(wb.sheetnames))
