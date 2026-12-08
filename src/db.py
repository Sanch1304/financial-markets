"""Database abstraction supporting MySQL 8+ and zero-config SQLite."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Any, Iterable, Iterator

import pandas as pd

from src.config import AssetDefinition, DatabaseConfig


class MarketDatabase:
    """Persistence and SQL analytics layer for market prices, weights, metrics, and forecasts."""

    def __init__(self, config: DatabaseConfig, sqlite_resolved_path: str | None = None) -> None:
        self.config = config
        self.backend = config.backend.lower()
        if self.backend not in {"sqlite", "mysql"}:
            raise ValueError(f"Unsupported DB backend '{self.backend}'. Expected 'sqlite' or 'mysql'.")
        self.sqlite_path = sqlite_resolved_path or str(config.sqlite_path)

    @contextmanager
    def connection(self) -> Iterator[Any]:
        """Yield an active DB-API connection and commit on success."""
        if self.backend == "sqlite":
            conn = sqlite3.connect(self.sqlite_path)
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()
        else:
            import mysql.connector

            conn = mysql.connector.connect(
                host=self.config.mysql_host,
                port=self.config.mysql_port,
                user=self.config.mysql_user,
                password=self.config.mysql_password,
                database=self.config.mysql_database,
            )
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    def _placeholder(self) -> str:
        return "?" if self.backend == "sqlite" else "%s"

    def initialize_schema(self) -> None:
        """Create required relational tables if they do not exist."""
        if self.backend == "sqlite":
            ddl_statements = [
                """
                CREATE TABLE IF NOT EXISTS assets (
                    asset_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL UNIQUE,
                    asset_name TEXT NOT NULL,
                    asset_class TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    is_benchmark INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS daily_prices (
                    price_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    asset_id INTEGER NOT NULL,
                    trade_date TEXT NOT NULL,
                    open_price REAL NOT NULL,
                    high_price REAL NOT NULL,
                    low_price REAL NOT NULL,
                    close_price REAL NOT NULL,
                    adj_close REAL NOT NULL,
                    volume INTEGER NOT NULL,
                    daily_return REAL,
                    log_return REAL,
                    UNIQUE (asset_id, trade_date),
                    FOREIGN KEY (asset_id) REFERENCES assets(asset_id) ON DELETE CASCADE
                );
                """,
                """
                CREATE INDEX IF NOT EXISTS idx_trade_date ON daily_prices(trade_date);
                """,
                """
                CREATE TABLE IF NOT EXISTS portfolio_weights (
                    weight_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    strategy_name TEXT NOT NULL,
                    asset_id INTEGER NOT NULL,
                    weight REAL NOT NULL,
                    effective_date TEXT NOT NULL,
                    UNIQUE (strategy_name, asset_id, effective_date),
                    FOREIGN KEY (asset_id) REFERENCES assets(asset_id) ON DELETE CASCADE
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS risk_metrics (
                    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entity_name TEXT NOT NULL,
                    entity_type TEXT NOT NULL CHECK (entity_type IN ('ASSET', 'PORTFOLIO')),
                    as_of_date TEXT NOT NULL,
                    annualized_return REAL NOT NULL,
                    annualized_volatility REAL NOT NULL,
                    sharpe_ratio REAL NOT NULL,
                    sortino_ratio REAL NOT NULL,
                    max_drawdown REAL NOT NULL,
                    var_95 REAL NOT NULL,
                    cvar_95 REAL NOT NULL,
                    beta_vs_benchmark REAL,
                    UNIQUE (entity_name, entity_type, as_of_date)
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS volatility_forecasts (
                    forecast_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    fold_id INTEGER NOT NULL,
                    actual_realized_vol REAL NOT NULL,
                    predicted_vol REAL NOT NULL,
                    abs_error REAL NOT NULL,
                    sq_error REAL NOT NULL,
                    UNIQUE (ticker, trade_date, model_name)
                );
                """,
            ]
            with self.connection() as conn:
                for stmt in ddl_statements:
                    conn.execute(stmt)
        else:
            import mysql.connector

            # Ensure target database exists before opening pooled tables
            bootstrap = mysql.connector.connect(
                host=self.config.mysql_host,
                port=self.config.mysql_port,
                user=self.config.mysql_user,
                password=self.config.mysql_password,
            )
            try:
                cur = bootstrap.cursor()
                cur.execute(f"CREATE DATABASE IF NOT EXISTS `{self.config.mysql_database}`;")
                bootstrap.commit()
            finally:
                bootstrap.close()

            ddl_mysql = [
                """
                CREATE TABLE IF NOT EXISTS assets (
                    asset_id INT AUTO_INCREMENT PRIMARY KEY,
                    ticker VARCHAR(16) NOT NULL UNIQUE,
                    asset_name VARCHAR(128) NOT NULL,
                    asset_class VARCHAR(64) NOT NULL,
                    sector VARCHAR(64) NOT NULL,
                    is_benchmark TINYINT(1) NOT NULL DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS daily_prices (
                    price_id BIGINT AUTO_INCREMENT PRIMARY KEY,
                    asset_id INT NOT NULL,
                    trade_date DATE NOT NULL,
                    open_price DECIMAL(14, 4) NOT NULL,
                    high_price DECIMAL(14, 4) NOT NULL,
                    low_price DECIMAL(14, 4) NOT NULL,
                    close_price DECIMAL(14, 4) NOT NULL,
                    adj_close DECIMAL(14, 4) NOT NULL,
                    volume BIGINT NOT NULL,
                    daily_return DOUBLE NULL,
                    log_return DOUBLE NULL,
                    UNIQUE KEY uq_asset_date (asset_id, trade_date),
                    INDEX idx_trade_date (trade_date),
                    CONSTRAINT fk_daily_prices_asset
                        FOREIGN KEY (asset_id) REFERENCES assets(asset_id) ON DELETE CASCADE
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS portfolio_weights (
                    weight_id INT AUTO_INCREMENT PRIMARY KEY,
                    strategy_name VARCHAR(64) NOT NULL,
                    asset_id INT NOT NULL,
                    weight DOUBLE NOT NULL,
                    effective_date DATE NOT NULL,
                    UNIQUE KEY uq_strategy_asset_date (strategy_name, asset_id, effective_date),
                    CONSTRAINT fk_weights_asset
                        FOREIGN KEY (asset_id) REFERENCES assets(asset_id) ON DELETE CASCADE
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS risk_metrics (
                    metric_id INT AUTO_INCREMENT PRIMARY KEY,
                    entity_name VARCHAR(64) NOT NULL,
                    entity_type ENUM('ASSET', 'PORTFOLIO') NOT NULL,
                    as_of_date DATE NOT NULL,
                    annualized_return DOUBLE NOT NULL,
                    annualized_volatility DOUBLE NOT NULL,
                    sharpe_ratio DOUBLE NOT NULL,
                    sortino_ratio DOUBLE NOT NULL,
                    max_drawdown DOUBLE NOT NULL,
                    var_95 DOUBLE NOT NULL,
                    cvar_95 DOUBLE NOT NULL,
                    beta_vs_benchmark DOUBLE NULL,
                    UNIQUE KEY uq_entity_date (entity_name, entity_type, as_of_date)
                );
                """,
                """
                CREATE TABLE IF NOT EXISTS volatility_forecasts (
                    forecast_id BIGINT AUTO_INCREMENT PRIMARY KEY,
                    ticker VARCHAR(16) NOT NULL,
                    trade_date DATE NOT NULL,
                    model_name VARCHAR(64) NOT NULL,
                    fold_id INT NOT NULL,
                    actual_realized_vol DOUBLE NOT NULL,
                    predicted_vol DOUBLE NOT NULL,
                    abs_error DOUBLE NOT NULL,
                    sq_error DOUBLE NOT NULL,
                    UNIQUE KEY uq_vol_forecast (ticker, trade_date, model_name),
                    INDEX idx_vol_model (model_name, trade_date)
                );
                """,
            ]
            with self.connection() as conn:
                cur = conn.cursor()
                for stmt in ddl_mysql:
                    cur.execute(stmt)

    def upsert_assets(self, assets: Iterable[AssetDefinition]) -> dict[str, int]:
        """Insert or update tracked asset definitions and return ticker -> asset_id map."""
        ph = self._placeholder()
        if self.backend == "sqlite":
            sql = f"""
                INSERT INTO assets (ticker, asset_name, asset_class, sector, is_benchmark)
                VALUES ({ph}, {ph}, {ph}, {ph}, {ph})
                ON CONFLICT(ticker) DO UPDATE SET
                    asset_name = excluded.asset_name,
                    asset_class = excluded.asset_class,
                    sector = excluded.sector,
                    is_benchmark = excluded.is_benchmark;
            """
        else:
            sql = f"""
                INSERT INTO assets (ticker, asset_name, asset_class, sector, is_benchmark)
                VALUES ({ph}, {ph}, {ph}, {ph}, {ph})
                ON DUPLICATE KEY UPDATE
                    asset_name = VALUES(asset_name),
                    asset_class = VALUES(asset_class),
                    sector = VALUES(sector),
                    is_benchmark = VALUES(is_benchmark);
            """

        rows = [
            (a.ticker, a.name, a.asset_class, a.sector, int(a.is_benchmark))
            for a in assets
        ]
        with self.connection() as conn:
            cur = conn.cursor()
            cur.executemany(sql, rows)
            cur.execute("SELECT ticker, asset_id FROM assets;")
            return {row[0]: int(row[1]) for row in cur.fetchall()}

    def upsert_daily_prices(self, prices_df: pd.DataFrame, ticker_to_id: dict[str, int]) -> int:
        """Batch upsert historical OHLCV and return records into daily_prices."""
        ph = self._placeholder()
        if self.backend == "sqlite":
            sql = f"""
                INSERT INTO daily_prices (
                    asset_id, trade_date, open_price, high_price, low_price,
                    close_price, adj_close, volume, daily_return, log_return
                )
                VALUES ({", ".join([ph] * 10)})
                ON CONFLICT(asset_id, trade_date) DO UPDATE SET
                    open_price = excluded.open_price,
                    high_price = excluded.high_price,
                    low_price = excluded.low_price,
                    close_price = excluded.close_price,
                    adj_close = excluded.adj_close,
                    volume = excluded.volume,
                    daily_return = excluded.daily_return,
                    log_return = excluded.log_return;
            """
        else:
            sql = f"""
                INSERT INTO daily_prices (
                    asset_id, trade_date, open_price, high_price, low_price,
                    close_price, adj_close, volume, daily_return, log_return
                )
                VALUES ({", ".join([ph] * 10)})
                ON DUPLICATE KEY UPDATE
                    open_price = VALUES(open_price),
                    high_price = VALUES(high_price),
                    low_price = VALUES(low_price),
                    close_price = VALUES(close_price),
                    adj_close = VALUES(adj_close),
                    volume = VALUES(volume),
                    daily_return = VALUES(daily_return),
                    log_return = VALUES(log_return);
            """

        rows = []
        for rec in prices_df.itertuples(index=False):
            asset_id = ticker_to_id[rec.ticker]
            d_ret = None if pd.isna(rec.daily_return) else float(rec.daily_return)
            l_ret = None if pd.isna(rec.log_return) else float(rec.log_return)
            rows.append(
                (
                    asset_id,
                    str(rec.trade_date),
                    float(rec.open_price),
                    float(rec.high_price),
                    float(rec.low_price),
                    float(rec.close_price),
                    float(rec.adj_close),
                    int(rec.volume),
                    d_ret,
                    l_ret,
                )
            )

        with self.connection() as conn:
            cur = conn.cursor()
            cur.executemany(sql, rows)
        return len(rows)

    def save_portfolio_weights(
        self,
        weights_by_strategy: dict[str, pd.Series],
        ticker_to_id: dict[str, int],
        effective_date: str,
    ) -> int:
        """Persist portfolio allocation weights for each strategy."""
        ph = self._placeholder()
        if self.backend == "sqlite":
            sql = f"""
                INSERT INTO portfolio_weights (strategy_name, asset_id, weight, effective_date)
                VALUES ({ph}, {ph}, {ph}, {ph})
                ON CONFLICT(strategy_name, asset_id, effective_date) DO UPDATE SET
                    weight = excluded.weight;
            """
        else:
            sql = f"""
                INSERT INTO portfolio_weights (strategy_name, asset_id, weight, effective_date)
                VALUES ({ph}, {ph}, {ph}, {ph})
                ON DUPLICATE KEY UPDATE
                    weight = VALUES(weight);
            """

        rows = []
        for strategy, weights in weights_by_strategy.items():
            for ticker, w in weights.items():
                if ticker in ticker_to_id:
                    rows.append((strategy, ticker_to_id[ticker], float(w), effective_date))

        with self.connection() as conn:
            cur = conn.cursor()
            cur.executemany(sql, rows)
        return len(rows)

    def save_risk_metrics(self, metrics_df: pd.DataFrame) -> int:
        """Persist computed asset and portfolio risk metrics."""
        ph = self._placeholder()
        if self.backend == "sqlite":
            sql = f"""
                INSERT INTO risk_metrics (
                    entity_name, entity_type, as_of_date, annualized_return,
                    annualized_volatility, sharpe_ratio, sortino_ratio,
                    max_drawdown, var_95, cvar_95, beta_vs_benchmark
                )
                VALUES ({", ".join([ph] * 11)})
                ON CONFLICT(entity_name, entity_type, as_of_date) DO UPDATE SET
                    annualized_return = excluded.annualized_return,
                    annualized_volatility = excluded.annualized_volatility,
                    sharpe_ratio = excluded.sharpe_ratio,
                    sortino_ratio = excluded.sortino_ratio,
                    max_drawdown = excluded.max_drawdown,
                    var_95 = excluded.var_95,
                    cvar_95 = excluded.cvar_95,
                    beta_vs_benchmark = excluded.beta_vs_benchmark;
            """
        else:
            sql = f"""
                INSERT INTO risk_metrics (
                    entity_name, entity_type, as_of_date, annualized_return,
                    annualized_volatility, sharpe_ratio, sortino_ratio,
                    max_drawdown, var_95, cvar_95, beta_vs_benchmark
                )
                VALUES ({", ".join([ph] * 11)})
                ON DUPLICATE KEY UPDATE
                    annualized_return = VALUES(annualized_return),
                    annualized_volatility = VALUES(annualized_volatility),
                    sharpe_ratio = VALUES(sharpe_ratio),
                    sortino_ratio = VALUES(sortino_ratio),
                    max_drawdown = VALUES(max_drawdown),
                    var_95 = VALUES(var_95),
                    cvar_95 = VALUES(cvar_95),
                    beta_vs_benchmark = VALUES(beta_vs_benchmark);
            """

        rows = []
        for rec in metrics_df.itertuples(index=False):
            beta = None if pd.isna(rec.beta_vs_benchmark) else float(rec.beta_vs_benchmark)
            rows.append(
                (
                    str(rec.entity_name),
                    str(rec.entity_type),
                    str(rec.as_of_date),
                    float(rec.annualized_return),
                    float(rec.annualized_volatility),
                    float(rec.sharpe_ratio),
                    float(rec.sortino_ratio),
                    float(rec.max_drawdown),
                    float(rec.var_95),
                    float(rec.cvar_95),
                    beta,
                )
            )

        with self.connection() as conn:
            cur = conn.cursor()
            cur.executemany(sql, rows)
        return len(rows)

    def save_volatility_forecasts(self, forecasts_df: pd.DataFrame) -> int:
        """Persist out-of-sample ML & statistical volatility forecasts."""
        ph = self._placeholder()
        if self.backend == "sqlite":
            sql = f"""
                INSERT INTO volatility_forecasts (
                    ticker, trade_date, model_name, fold_id,
                    actual_realized_vol, predicted_vol, abs_error, sq_error
                )
                VALUES ({", ".join([ph] * 8)})
                ON CONFLICT(ticker, trade_date, model_name) DO UPDATE SET
                    fold_id = excluded.fold_id,
                    actual_realized_vol = excluded.actual_realized_vol,
                    predicted_vol = excluded.predicted_vol,
                    abs_error = excluded.abs_error,
                    sq_error = excluded.sq_error;
            """
        else:
            sql = f"""
                INSERT INTO volatility_forecasts (
                    ticker, trade_date, model_name, fold_id,
                    actual_realized_vol, predicted_vol, abs_error, sq_error
                )
                VALUES ({", ".join([ph] * 8)})
                ON DUPLICATE KEY UPDATE
                    fold_id = VALUES(fold_id),
                    actual_realized_vol = VALUES(actual_realized_vol),
                    predicted_vol = VALUES(predicted_vol),
                    abs_error = VALUES(abs_error),
                    sq_error = VALUES(sq_error);
            """

        rows = [
            (
                str(rec.ticker),
                str(rec.trade_date),
                str(rec.model_name),
                int(rec.fold_id),
                float(rec.actual_realized_vol),
                float(rec.predicted_vol),
                float(rec.abs_error),
                float(rec.sq_error),
            )
            for rec in forecasts_df.itertuples(index=False)
        ]

        with self.connection() as conn:
            cur = conn.cursor()
            cur.executemany(sql, rows)
        return len(rows)

    def load_prices(self) -> pd.DataFrame:
        """Load the full historical price panel joined with asset metadata."""
        query = """
            SELECT
                a.ticker,
                a.asset_name,
                a.asset_class,
                a.sector,
                a.is_benchmark,
                p.trade_date,
                p.open_price,
                p.high_price,
                p.low_price,
                p.close_price,
                p.adj_close,
                p.volume,
                p.daily_return,
                p.log_return
            FROM daily_prices p
            INNER JOIN assets a ON p.asset_id = a.asset_id
            ORDER BY a.ticker, p.trade_date;
        """
        with self.connection() as conn:
            df = pd.read_sql_query(query, conn)
        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d")
        return df

    def run_sql_audit_queries(self) -> dict[str, pd.DataFrame]:
        """Execute SQL window-function analytics directly inside the database."""
        drawdown_sql = """
            WITH running_peaks AS (
                SELECT
                    a.ticker,
                    a.asset_class,
                    p.trade_date,
                    p.adj_close,
                    p.daily_return,
                    MAX(p.adj_close) OVER (
                        PARTITION BY a.ticker
                        ORDER BY p.trade_date
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    ) AS running_peak
                FROM daily_prices p
                INNER JOIN assets a ON p.asset_id = a.asset_id
            )
            SELECT
                ticker,
                asset_class,
                COUNT(*) AS trading_days,
                MIN(trade_date) AS first_date,
                MAX(trade_date) AS last_date,
                ROUND(MIN((adj_close - running_peak) / running_peak) * 100.0, 2) AS sql_max_drawdown_pct,
                ROUND(AVG(daily_return) * 252.0 * 100.0, 2) AS sql_ann_return_pct
            FROM running_peaks
            GROUP BY ticker, asset_class
            ORDER BY sql_max_drawdown_pct ASC;
        """

        table_counts_sql = """
            SELECT 'assets' AS table_name, COUNT(*) AS row_count FROM assets
            UNION ALL
            SELECT 'daily_prices' AS table_name, COUNT(*) AS row_count FROM daily_prices
            UNION ALL
            SELECT 'portfolio_weights' AS table_name, COUNT(*) AS row_count FROM portfolio_weights
            UNION ALL
            SELECT 'risk_metrics' AS table_name, COUNT(*) AS row_count FROM risk_metrics
            UNION ALL
            SELECT 'volatility_forecasts' AS table_name, COUNT(*) AS row_count FROM volatility_forecasts;
        """

        with self.connection() as conn:
            sql_drawdowns = pd.read_sql_query(drawdown_sql, conn)
            sql_counts = pd.read_sql_query(table_counts_sql, conn)

        return {
            "sql_drawdown_audit": sql_drawdowns,
            "sql_table_counts": sql_counts,
        }
