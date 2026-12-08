"""CLI entrypoint orchestrating the end-to-end financial risk & ML analytics pipeline."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

# Allow running directly even when dependencies are installed into local `.packages/`
_LOCAL_PACKAGES = Path(__file__).resolve().parent / ".packages"
if _LOCAL_PACKAGES.exists() and str(_LOCAL_PACKAGES) not in sys.path:
    sys.path.insert(0, str(_LOCAL_PACKAGES))

from src.config import DEFAULT_ASSETS, DatabaseConfig, PipelineConfig
from src.data_pipeline import generate_market_data, load_prices_from_csv_dir
from src.db import MarketDatabase
from src.excel_report import generate_excel_report
from src.risk_analytics import build_returns_matrix, run_portfolio_analytics
from src.volatility_modeling import evaluate_volatility_models


def run_pipeline(config: PipelineConfig, csv_dir: Path | None = None) -> dict[str, object]:
    """Execute ingestion, SQL persistence, risk analytics, ML forecasting, and Excel export."""
    db = MarketDatabase(config.db, sqlite_resolved_path=str(config.resolved_sqlite_path()))
    db.initialize_schema()

    # 1. Data Ingestion
    if csv_dir is not None:
        raw_prices = load_prices_from_csv_dir(csv_dir)
    else:
        raw_prices = generate_market_data(
            assets=DEFAULT_ASSETS,
            start_date=config.start_date,
            end_date=config.end_date,
            seed=config.random_seed,
            trading_days_per_year=config.trading_days_per_year,
        )

    ticker_to_id = db.upsert_assets(DEFAULT_ASSETS)
    inserted_prices = db.upsert_daily_prices(raw_prices, ticker_to_id)

    # 2. Load from DB and compute historical returns, drawdowns, and portfolio risk
    prices_df = db.load_prices()
    returns_matrix = build_returns_matrix(prices_df)
    benchmark_ticker = next((a.ticker for a in DEFAULT_ASSETS if a.is_benchmark), "SPY")

    asset_metrics_df, corr_matrix, backtest = run_portfolio_analytics(
        returns_matrix=returns_matrix,
        benchmark_ticker=benchmark_ticker,
        risk_free_rate=config.risk_free_rate,
        trading_days=config.trading_days_per_year,
    )

    as_of_date = str(prices_df["trade_date"].max())
    db.save_portfolio_weights(backtest.weights, ticker_to_id, effective_date=as_of_date)

    combined_metrics = _prepare_db_metrics_frame(asset_metrics_df, backtest.metrics_table)
    db.save_risk_metrics(combined_metrics)

    # 3. Statistical diagnostics & ML volatility forecasting with TimeSeriesSplit
    vol_result = evaluate_volatility_models(
        prices_df=prices_df,
        portfolio_daily_returns=backtest.daily_returns["Equal_Weight"],
        ticker=benchmark_ticker,
        horizon_days=config.forecast_horizon_days,
        n_splits=config.n_cv_splits,
        target_annual_vol=config.target_annual_vol,
        risk_free_rate=config.risk_free_rate,
        trading_days=config.trading_days_per_year,
        random_seed=config.random_seed,
    )
    db.save_volatility_forecasts(vol_result.oos_predictions_df)

    # 4. Run SQL audit queries & export Excel workbook
    sql_audits = db.run_sql_audit_queries()
    out_dir = config.resolved_output_dir()
    excel_path = out_dir / "portfolio_risk_report.xlsx"

    metadata = {
        "start_date": str(prices_df["trade_date"].min()),
        "end_date": as_of_date,
        "db_backend": config.db.backend,
        "benchmark_ticker": benchmark_ticker,
        "risk_free_rate": config.risk_free_rate,
        "target_annual_vol": config.target_annual_vol,
        "rows_ingested": inserted_prices,
    }
    generate_excel_report(
        output_path=excel_path,
        asset_metrics_df=asset_metrics_df,
        corr_matrix=corr_matrix,
        backtest=backtest,
        vol_result=vol_result,
        sql_audits=sql_audits,
        metadata=metadata,
    )

    summary = {
        "metadata": metadata,
        "best_portfolio_by_sharpe": backtest.metrics_table.iloc[0].to_dict(),
        "best_volatility_model": vol_result.cv_summary_df.iloc[0].to_dict(),
        "vol_targeted_comparison": vol_result.vol_targeted_comparison_df.to_dict(orient="records"),
        "excel_report_path": str(excel_path),
    }
    summary_path = out_dir / "pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def _prepare_db_metrics_frame(asset_df, port_df):
    import pandas as pd

    cols = [
        "entity_name",
        "entity_type",
        "as_of_date",
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown",
        "var_95",
        "cvar_95",
        "beta_vs_benchmark",
    ]
    return pd.concat([asset_df[cols], port_df[cols]], ignore_index=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Financial Market Risk, Portfolio Analytics, and ML Volatility Forecasting Pipeline"
    )
    parser.add_argument("--db-backend", choices=["sqlite", "mysql"], default=None)
    parser.add_argument("--csv-dir", type=Path, default=None, help="Optional directory of OHLCV CSV files.")
    parser.add_argument("--start-date", default="2021-01-04")
    parser.add_argument("--end-date", default="2026-06-30")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--risk-free-rate", type=float, default=0.04)
    parser.add_argument("--target-vol", type=float, default=0.12)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_cfg = PipelineConfig()
    db_cfg = (
        replace(base_cfg.db, backend=args.db_backend)
        if args.db_backend is not None
        else base_cfg.db
    )
    cfg = replace(
        base_cfg,
        start_date=args.start_date,
        end_date=args.end_date,
        random_seed=args.seed,
        risk_free_rate=args.risk_free_rate,
        target_annual_vol=args.target_vol,
        output_dir=args.output_dir,
        db=db_cfg,
    )
    summary = run_pipeline(cfg, csv_dir=args.csv_dir)
    best_p = summary["best_portfolio_by_sharpe"]
    best_v = summary["best_volatility_model"]
    print("=== Financial Market Risk & Portfolio Analytics Pipeline Complete ===")
    print(f"Period          : {summary['metadata']['start_date']} -> {summary['metadata']['end_date']}")
    print(f"DB Backend      : {summary['metadata']['db_backend']} ({summary['metadata']['rows_ingested']} price rows)")
    print(
        f"Top Strategy    : {best_p['entity_name']} | "
        f"AnnRet={best_p['annualized_return']:.2%} | "
        f"Vol={best_p['annualized_volatility']:.2%} | "
        f"Sharpe={best_p['sharpe_ratio']:.3f} | "
        f"MaxDD={best_p['max_drawdown']:.2%}"
    )
    print(
        f"Top Vol Model   : {best_v['model_name']} | "
        f"RMSE={best_v['rmse']:.4f} | MAE={best_v['mae']:.4f} | R2={best_v['r2']:.3f}"
    )
    print(f"Excel Report    : {summary['excel_report_path']}")


if __name__ == "__main__":
    main()
