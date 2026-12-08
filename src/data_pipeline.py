"""Market data generation, CSV ingestion, and preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import AssetDefinition, DEFAULT_ASSETS


def _build_correlation_matrix(tickers: list[str]) -> np.ndarray:
    """Construct a realistic positive-definite cross-asset correlation matrix."""
    base_corr: dict[tuple[str, str], float] = {
        ("SPY", "QQQ"): 0.88,
        ("SPY", "XLF"): 0.80,
        ("SPY", "XLV"): 0.72,
        ("SPY", "TLT"): -0.32,
        ("SPY", "GLD"): 0.08,
        ("SPY", "IWM"): 0.84,
        ("QQQ", "XLF"): 0.62,
        ("QQQ", "XLV"): 0.60,
        ("QQQ", "TLT"): -0.25,
        ("QQQ", "GLD"): 0.05,
        ("QQQ", "IWM"): 0.74,
        ("XLF", "XLV"): 0.58,
        ("XLF", "TLT"): -0.38,
        ("XLF", "GLD"): 0.02,
        ("XLF", "IWM"): 0.79,
        ("XLV", "TLT"): -0.18,
        ("XLV", "GLD"): 0.12,
        ("XLV", "IWM"): 0.61,
        ("TLT", "GLT"): 0.22,
        ("TLT", "GLD"): 0.22,
        ("TLT", "IWM"): -0.30,
        ("GLD", "IWM"): 0.06,
    }
    n = len(tickers)
    mat = np.eye(n, dtype=float)
    for i, t1 in enumerate(tickers):
        for j, t2 in enumerate(tickers):
            if i == j:
                continue
            val = base_corr.get((t1, t2), base_corr.get((t2, t1), 0.25))
            mat[i, j] = val

    # Ensure strict positive definiteness via eigenvalue flooring.
    eigvals, eigvecs = np.linalg.eigh(mat)
    eigvals = np.maximum(eigvals, 1e-4)
    mat = eigvecs @ np.diag(eigvals) @ eigvecs.T
    diag = np.sqrt(np.diag(mat))
    return mat / np.outer(diag, diag)


def generate_market_data(
    assets: Iterable[AssetDefinition] = DEFAULT_ASSETS,
    start_date: str = "2021-01-04",
    end_date: str = "2026-06-30",
    seed: int = 42,
    trading_days_per_year: int = 252,
) -> pd.DataFrame:
    """Simulate realistic multi-asset OHLCV series with GARCH-like volatility clustering.

    Generates correlated daily returns across equities, bonds, and commodities with
    time-varying conditional variance (volatility clustering) and realistic volume
    co-movement, suitable for risk analytics and time-series volatility forecasting.
    """
    asset_list = list(assets)
    if not asset_list:
        raise ValueError("At least one asset definition is required.")

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, end=end_date)
    n_days = len(dates)
    n_assets = len(asset_list)
    tickers = [a.ticker for a in asset_list]

    corr = _build_correlation_matrix(tickers)
    chol = np.linalg.cholesky(corr)

    # Stationary GARCH(1,1) parameters: omega + alpha * eps_{t-1}^2 + beta * sigma_{t-1}^2
    alpha = 0.07
    beta = 0.88
    base_daily_vars = np.array([(a.annual_vol ** 2) / trading_days_per_year for a in asset_list])
    omega = base_daily_vars * (1.0 - alpha - beta)
    daily_mu = np.array([a.annual_drift / trading_days_per_year for a in asset_list])

    # Shared market regime shock (elevated volatility regimes that mean-revert cleanly)
    regime_vol_mult = np.ones(n_days)
    stress_start = int(n_days * 0.24)
    stress_end = int(n_days * 0.36)
    regime_vol_mult[stress_start:stress_end] = 1.55
    second_stress_start = int(n_days * 0.72)
    second_stress_end = int(n_days * 0.78)
    regime_vol_mult[second_stress_start:second_stress_end] = 1.35

    cond_var = base_daily_vars.copy()
    prev_innov = np.zeros(n_assets, dtype=float)
    returns = np.zeros((n_days, n_assets), dtype=float)
    z_all = rng.standard_normal((n_days, n_assets)) @ chol.T

    for t in range(n_days):
        if t > 0:
            cond_var = omega + alpha * (prev_innov ** 2) + beta * cond_var
        innov = np.sqrt(cond_var) * z_all[t]
        prev_innov = innov
        eff_shock = innov * regime_vol_mult[t]
        # Slight negative drift during elevated volatility regimes
        drift_adj = np.where(regime_vol_mult[t] > 1.2, -0.00035, 0.0)
        raw_ret = daily_mu + drift_adj + eff_shock
        returns[t] = np.clip(raw_ret, -0.15, 0.15)

    records: list[pd.DataFrame] = []
    base_prices = np.linspace(110.0, 380.0, n_assets)
    for idx, asset in enumerate(asset_list):
        asset_ret = returns[:, idx]
        # Set day 0 return to NaN after computing price level from base price
        close_prices = base_prices[idx] * np.cumprod(1.0 + asset_ret)
        prev_close = np.concatenate([[base_prices[idx]], close_prices[:-1]])

        # Intraday range scales with realized absolute return + baseline vol
        daily_sigma = np.sqrt(base_daily_vars[idx]) * regime_vol_mult
        intraday_spread = np.abs(rng.normal(0.0, 0.65, n_days)) * daily_sigma + 0.35 * np.abs(asset_ret)
        open_prices = prev_close * (1.0 + rng.normal(0.0, 0.25 * daily_sigma))
        high_prices = np.maximum(open_prices, close_prices) * (1.0 + intraday_spread * 0.55)
        low_prices = np.minimum(open_prices, close_prices) * np.maximum(0.85, 1.0 - intraday_spread * 0.55)

        # Volume correlates positively with absolute return magnitude
        base_vol = 4_500_000 + idx * 1_100_000
        vol_multiplier = 1.0 + 18.0 * np.abs(asset_ret) + rng.uniform(-0.15, 0.25, n_days)
        volumes = np.maximum(250_000, (base_vol * vol_multiplier).astype(np.int64))

        df_asset = pd.DataFrame(
            {
                "ticker": asset.ticker,
                "trade_date": dates.strftime("%Y-%m-%d"),
                "open_price": np.round(open_prices, 4),
                "high_price": np.round(high_prices, 4),
                "low_price": np.round(low_prices, 4),
                "close_price": np.round(close_prices, 4),
                "adj_close": np.round(close_prices, 4),
                "volume": volumes,
            }
        )
        df_asset["daily_return"] = df_asset["adj_close"].pct_change()
        df_asset["log_return"] = np.log(df_asset["adj_close"] / df_asset["adj_close"].shift(1))
        records.append(df_asset)

    combined = pd.concat(records, ignore_index=True)
    combined = combined.sort_values(["ticker", "trade_date"]).reset_index(drop=True)
    return combined


def load_prices_from_csv_dir(csv_dir: Path) -> pd.DataFrame:
    """Load historical OHLCV CSV files from a directory (one CSV per ticker or combined)."""
    csv_files = sorted(Path(csv_dir).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {csv_dir}")

    frames: list[pd.DataFrame] = []
    for file_path in csv_files:
        raw = pd.read_csv(file_path)
        cols = {c.lower().strip().replace(" ", "_"): c for c in raw.columns}

        date_col = cols.get("trade_date") or cols.get("date")
        close_col = cols.get("close_price") or cols.get("close")
        adj_col = cols.get("adj_close") or close_col
        open_col = cols.get("open_price") or cols.get("open") or close_col
        high_col = cols.get("high_price") or cols.get("high") or close_col
        low_col = cols.get("low_price") or cols.get("low") or close_col
        vol_col = cols.get("volume")
        ticker_col = cols.get("ticker")

        if not date_col or not close_col:
            raise ValueError(f"CSV {file_path.name} must contain Date and Close columns.")

        ticker_series = (
            raw[ticker_col].astype(str).str.upper()
            if ticker_col
            else pd.Series(file_path.stem.upper(), index=raw.index)
        )

        df = pd.DataFrame(
            {
                "ticker": ticker_series,
                "trade_date": pd.to_datetime(raw[date_col]).dt.strftime("%Y-%m-%d"),
                "open_price": pd.to_numeric(raw[open_col], errors="coerce"),
                "high_price": pd.to_numeric(raw[high_col], errors="coerce"),
                "low_price": pd.to_numeric(raw[low_col], errors="coerce"),
                "close_price": pd.to_numeric(raw[close_col], errors="coerce"),
                "adj_close": pd.to_numeric(raw[adj_col], errors="coerce"),
                "volume": (
                    pd.to_numeric(raw[vol_col], errors="coerce").fillna(0).astype(np.int64)
                    if vol_col
                    else 1_000_000
                ),
            }
        ).dropna(subset=["trade_date", "adj_close"])

        df = df.sort_values(["ticker", "trade_date"]).drop_duplicates(["ticker", "trade_date"])
        df["daily_return"] = df.groupby("ticker")["adj_close"].pct_change()
        df["log_return"] = np.log(df["adj_close"] / df.groupby("ticker")["adj_close"].shift(1))
        frames.append(df)

    return pd.concat(frames, ignore_index=True).sort_values(["ticker", "trade_date"]).reset_index(drop=True)
