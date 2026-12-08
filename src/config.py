"""Configuration management for the Financial Market Risk & Portfolio Analytics pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class AssetDefinition:
    """Metadata describing a tracked market asset or benchmark."""

    ticker: str
    name: str
    asset_class: str
    sector: str
    annual_drift: float
    annual_vol: float
    is_benchmark: bool = False


DEFAULT_ASSETS: tuple[AssetDefinition, ...] = (
    AssetDefinition("SPY", "S&P 500 ETF", "Equity Index", "Broad Market", 0.105, 0.175, is_benchmark=True),
    AssetDefinition("QQQ", "Nasdaq 100 ETF", "Equity", "Technology", 0.145, 0.240),
    AssetDefinition("XLF", "Financial Select Sector ETF", "Equity", "Financials", 0.095, 0.215),
    AssetDefinition("XLV", "Health Care Select Sector ETF", "Equity", "Healthcare", 0.090, 0.165),
    AssetDefinition("TLT", "20+ Year Treasury Bond ETF", "Fixed Income", "Government Bonds", 0.040, 0.145),
    AssetDefinition("GLD", "SPDR Gold Trust", "Commodity", "Precious Metals", 0.065, 0.155),
    AssetDefinition("IWM", "Russell 2000 Small Cap ETF", "Equity", "Small Cap", 0.100, 0.235),
)


@dataclass(frozen=True)
class DatabaseConfig:
    """Database connection parameters supporting both SQLite and MySQL."""

    backend: str = field(default_factory=lambda: os.getenv("DB_BACKEND", "sqlite").lower())
    sqlite_path: Path = field(default_factory=lambda: Path(os.getenv("SQLITE_PATH", "data/market_risk.db")))
    mysql_host: str = field(default_factory=lambda: os.getenv("MYSQL_HOST", "127.0.0.1"))
    mysql_port: int = field(default_factory=lambda: int(os.getenv("MYSQL_PORT", "3306")))
    mysql_user: str = field(default_factory=lambda: os.getenv("MYSQL_USER", "root"))
    mysql_password: str = field(default_factory=lambda: os.getenv("MYSQL_PASSWORD", ""))
    mysql_database: str = field(default_factory=lambda: os.getenv("MYSQL_DATABASE", "financial_risk_analytics"))


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration for data generation, risk metrics, ML, and reporting."""

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    start_date: str = "2021-01-04"
    end_date: str = "2026-06-30"
    random_seed: int = 42
    risk_free_rate: float = 0.04
    trading_days_per_year: int = 252
    rolling_vol_window: int = 21
    forecast_horizon_days: int = 21
    n_cv_splits: int = 5
    target_annual_vol: float = 0.12
    output_dir: Path = field(default_factory=lambda: Path("outputs"))
    db: DatabaseConfig = field(default_factory=DatabaseConfig)

    def resolved_output_dir(self) -> Path:
        path = self.output_dir if self.output_dir.is_absolute() else self.project_root / self.output_dir
        path.mkdir(parents=True, exist_ok=True)
        return path

    def resolved_sqlite_path(self) -> Path:
        path = self.db.sqlite_path if self.db.sqlite_path.is_absolute() else self.project_root / self.db.sqlite_path
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
