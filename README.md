# Financial Market Risk and Portfolio Analytics

End-to-end financial market risk, portfolio optimization, and machine-learning volatility forecasting pipeline built with **Python, MySQL (with zero-config SQLite support), Pandas, NumPy, Scikit-learn, SciPy, and Excel (`openpyxl`)**.

## Key Capabilities

1. **Data Ingestion & SQL Persistence (`src/data_pipeline.py`, `src/db.py`, `sql/`)**
   - Generates reproducible multi-asset historical OHLCV data across equities, treasuries, and commodities (`SPY`, `QQQ`, `XLF`, `XLV`, `TLT`, `GLD`, `IWM`) with GARCH(1,1)-style volatility clustering and regime shifts, or ingests real OHLCV CSV files (`--csv-dir`).
   - Normalized relational schema (`assets`, `daily_prices`, `portfolio_weights`, `risk_metrics`, `volatility_forecasts`) supporting **MySQL 8.0+** and zero-config **SQLite**.
   - Analytical SQL window-function queries (`LAG`, `STDDEV_SAMP() OVER`, `MAX() OVER`) for rolling volatility and running drawdown auditing.

2. **Portfolio & Market Risk Analytics (`src/risk_analytics.py`)**
   - Historical daily & log returns, cumulative returns, annualized return (CAGR), and 21-day rolling annualized volatility.
   - Drawdown time series, Maximum Drawdown (MDD), Calmar ratio, Sharpe ratio, Sortino ratio, Historical & Parametric VaR (95% / 99%), Conditional VaR (Expected Shortfall), and Beta/Alpha vs. `SPY`.
   - Constrained portfolio allocation strategies: **Equal Weight**, **Inverse Volatility**, **Minimum Variance**, **Maximum Sharpe**, and **Walk-Forward Rebalanced Minimum Variance** (strictly causal).

3. **Statistical Analysis & ML Volatility Forecasting (`src/volatility_modeling.py`)**
   - Return distribution diagnostics (skewness, excess kurtosis, Jarque-Bera normality test, squared-return autocorrelation for volatility clustering).
   - Leak-free feature engineering (`rv_5d`, `rv_10d`, `rv_21d`, `rv_63d`, causal RiskMetrics EWMA, Parkinson range volatility, momentum returns, volume z-scores) predicting 21-day forward realized volatility.
   - Expanding-window **`TimeSeriesSplit`** cross-validation with forecast-horizon gap comparing `Ridge`, `RandomForestRegressor`, and `HistGradientBoostingRegressor` against Historical RV and EWMA baselines (`RMSE`, `MAE`, `R²`, `QLIKE`).
   - Out-of-sample **Volatility-Targeted Portfolio Overlay** comparing unhedged vs. ML-predicted volatility-scaled returns.

4. **Automated Excel Reporting (`src/excel_report.py`)**
   - Exports a formatted 6-sheet workbook (`outputs/portfolio_risk_report.xlsx`) containing live Excel formulas (`AVERAGE`, `SUM`), conditional color-scale correlation formatting, and embedded cumulative-return & volatility-forecast charts.

## Project Structure

```text
financial-market-risk-portfolio-analytics/
├── main.py                        # CLI pipeline orchestrator
├── pyproject.toml
├── requirements.txt
├── .env.example
├── sql/
│   ├── schema.sql                 # MySQL 8.0+ DDL
│   └── analytics_queries.sql      # SQL window-function analytics
├── src/
│   ├── config.py                  # Asset universe & pipeline configuration
│   ├── data_pipeline.py           # Market simulator & CSV ingestion
│   ├── db.py                      # MySQL & SQLite persistence + SQL audits
│   ├── risk_analytics.py          # Return, VaR/CVaR, drawdown & portfolio optimization
│   ├── volatility_modeling.py     # Statistical tests & TimeSeriesSplit ML models
│   └── excel_report.py            # Multi-sheet openpyxl report & chart builder
└── tests/
    └── test_pipeline.py           # Unit & end-to-end integration tests
```

## Quick Start

### 1. Run with Zero-Config SQLite (Default)
```bash
python main.py
```

### 2. Run with MySQL
1. Copy `.env.example` to `.env` (or export `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE`).
2. Run:
```bash
python main.py --db-backend mysql
```

### 3. Run with Custom OHLCV CSV Files
```bash
python main.py --csv-dir path/to/csvs
```

### 4. Run Tests
```bash
pytest -v
```
