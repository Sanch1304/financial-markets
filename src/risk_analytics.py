"""Historical return, drawdown, VaR/CVaR, and portfolio optimization analytics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass(frozen=True)
class PortfolioBacktestResult:
    """Container for portfolio strategy weights, metrics, and return series."""

    weights: dict[str, pd.Series]
    daily_returns: pd.DataFrame
    cumulative_returns: pd.DataFrame
    drawdowns: pd.DataFrame
    rolling_volatility: pd.DataFrame
    metrics_table: pd.DataFrame


def build_returns_matrix(prices_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot daily price records into a clean date-indexed matrix of daily returns."""
    pivoted = prices_df.pivot(index="trade_date", columns="ticker", values="daily_return")
    pivoted.index = pd.to_datetime(pivoted.index)
    pivoted = pivoted.sort_index()
    # Drop the initial day where returns are NaN across assets
    return pivoted.dropna(how="all").fillna(0.0)


def compute_drawdown_series(returns: pd.Series) -> pd.Series:
    """Compute percentage drawdown series from a daily return series."""
    wealth = (1.0 + returns).cumprod()
    running_peak = wealth.cummax()
    return (wealth - running_peak) / running_peak


def compute_rolling_volatility(
    returns: pd.DataFrame | pd.Series,
    window: int = 21,
    trading_days: int = 252,
) -> pd.DataFrame | pd.Series:
    """Compute annualized rolling sample volatility."""
    return returns.rolling(window=window, min_periods=window).std(ddof=1) * np.sqrt(trading_days)


def compute_var_cvar(returns: pd.Series, confidence: float = 0.95) -> tuple[float, float, float]:
    """Return (historical_var, historical_cvar, parametric_var) as daily return thresholds."""
    clean = returns.dropna().to_numpy(dtype=float)
    if len(clean) == 0:
        return 0.0, 0.0, 0.0
    alpha = 1.0 - confidence
    hist_var = float(np.quantile(clean, alpha))
    tail = clean[clean <= hist_var]
    hist_cvar = float(tail.mean()) if len(tail) > 0 else hist_var

    mu = float(np.mean(clean))
    sigma = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    from scipy.stats import norm

    param_var = float(mu + sigma * norm.ppf(alpha))
    return hist_var, hist_cvar, param_var


def compute_risk_summary(
    returns: pd.Series,
    entity_name: str,
    entity_type: str,
    benchmark_returns: pd.Series | None = None,
    risk_free_rate: float = 0.04,
    trading_days: int = 252,
) -> dict[str, object]:
    """Compute comprehensive annualized risk and performance metrics for an asset or portfolio."""
    clean = returns.dropna()
    n_days = len(clean)
    if n_days == 0:
        raise ValueError(f"Empty return series for {entity_name}")

    cumulative = float((1.0 + clean).prod())
    ann_return = float(cumulative ** (trading_days / n_days) - 1.0)
    ann_vol = float(clean.std(ddof=1) * np.sqrt(trading_days))

    excess_ann_return = ann_return - risk_free_rate
    sharpe = float(excess_ann_return / ann_vol) if ann_vol > 1e-12 else 0.0

    daily_rf = risk_free_rate / trading_days
    downside = np.minimum(clean - daily_rf, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(trading_days))
    sortino = float(excess_ann_return / downside_dev) if downside_dev > 1e-12 else 0.0

    dd_series = compute_drawdown_series(clean)
    max_dd = float(dd_series.min())
    calmar = float(ann_return / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    var_95, cvar_95, param_var_95 = compute_var_cvar(clean, confidence=0.95)
    var_99, cvar_99, _ = compute_var_cvar(clean, confidence=0.99)

    beta = np.nan
    ann_alpha = np.nan
    if benchmark_returns is not None:
        aligned = pd.concat([clean, benchmark_returns], axis=1, join="inner").dropna()
        if len(aligned) > 10:
            r_ent = aligned.iloc[:, 0].to_numpy(dtype=float)
            r_mkt = aligned.iloc[:, 1].to_numpy(dtype=float)
            mkt_var = float(np.var(r_mkt, ddof=1))
            if mkt_var > 1e-12:
                cov = float(np.cov(r_ent, r_mkt, ddof=1)[0, 1])
                beta = cov / mkt_var
                mkt_ann_ret = float(((1.0 + aligned.iloc[:, 1]).prod()) ** (trading_days / len(aligned)) - 1.0)
                ann_alpha = ann_return - (risk_free_rate + beta * (mkt_ann_ret - risk_free_rate))

    return {
        "entity_name": entity_name,
        "entity_type": entity_type,
        "as_of_date": clean.index.max().strftime("%Y-%m-%d"),
        "cumulative_return": cumulative - 1.0,
        "annualized_return": ann_return,
        "annualized_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "max_drawdown": max_dd,
        "var_95": var_95,
        "cvar_95": cvar_95,
        "parametric_var_95": param_var_95,
        "var_99": var_99,
        "cvar_99": cvar_99,
        "beta_vs_benchmark": beta,
        "annualized_alpha": ann_alpha,
    }


def optimize_portfolio_weights(
    returns_df: pd.DataFrame,
    objective: str = "max_sharpe",
    risk_free_rate: float = 0.04,
    trading_days: int = 252,
    max_weight: float = 0.45,
) -> pd.Series:
    """Compute constrained long-only portfolio weights using SLSQP optimization."""
    tickers = list(returns_df.columns)
    n = len(tickers)
    if n == 0:
        raise ValueError("Cannot optimize over an empty asset list.")

    if objective == "equal_weight":
        return pd.Series(np.full(n, 1.0 / n), index=tickers)

    if objective == "inverse_volatility":
        vols = returns_df.std(ddof=1).to_numpy(dtype=float)
        inv = np.where(vols > 1e-12, 1.0 / vols, 0.0)
        weights = inv / inv.sum()
        return pd.Series(weights, index=tickers)

    mu = returns_df.mean().to_numpy(dtype=float) * trading_days
    cov = returns_df.cov().to_numpy(dtype=float) * trading_days
    init_w = np.full(n, 1.0 / n)
    bounds = tuple((0.0, max(max_weight, 1.0 / n)) for _ in range(n))
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)

    if objective == "min_variance":
        def loss(w: np.ndarray) -> float:
            return float(w @ cov @ w)
    elif objective == "max_sharpe":
        def loss(w: np.ndarray) -> float:
            port_ret = float(w @ mu)
            port_vol = float(np.sqrt(max(w @ cov @ w, 1e-12)))
            return -(port_ret - risk_free_rate) / port_vol
    else:
        raise ValueError(f"Unknown portfolio objective: {objective}")

    res = minimize(loss, init_w, method="SLSQP", bounds=bounds, constraints=constraints)
    if not res.success:
        return pd.Series(init_w, index=tickers)

    w_opt = np.maximum(res.x, 0.0)
    w_opt = w_opt / w_opt.sum()
    return pd.Series(w_opt, index=tickers)


def walk_forward_min_variance_returns(
    returns_df: pd.DataFrame,
    lookback_days: int = 252,
    rebalance_freq: int = 21,
    max_weight: float = 0.45,
) -> pd.Series:
    """Simulate a strictly causal walk-forward Minimum Variance portfolio."""
    n_days, n_assets = returns_df.shape
    port_rets = pd.Series(index=returns_df.index, dtype=float)
    current_w = np.full(n_assets, 1.0 / n_assets)

    for i in range(n_days):
        if i >= lookback_days and (i - lookback_days) % rebalance_freq == 0:
            hist_window = returns_df.iloc[i - lookback_days : i]
            w_series = optimize_portfolio_weights(
                hist_window, objective="min_variance", max_weight=max_weight
            )
            current_w = w_series.to_numpy(dtype=float)
        port_rets.iloc[i] = float(returns_df.iloc[i].to_numpy(dtype=float) @ current_w)

    return port_rets


def run_portfolio_analytics(
    returns_matrix: pd.DataFrame,
    benchmark_ticker: str = "SPY",
    risk_free_rate: float = 0.04,
    trading_days: int = 252,
) -> tuple[pd.DataFrame, pd.DataFrame, PortfolioBacktestResult]:
    """Evaluate all individual assets and multi-asset portfolio allocation strategies."""
    benchmark_series = returns_matrix[benchmark_ticker] if benchmark_ticker in returns_matrix else None
    investable_cols = [c for c in returns_matrix.columns if c != benchmark_ticker]
    if not investable_cols:
        investable_cols = list(returns_matrix.columns)
    investable_returns = returns_matrix[investable_cols]

    # 1. Per-asset risk metrics
    asset_rows = [
        compute_risk_summary(
            returns_matrix[col],
            entity_name=col,
            entity_type="ASSET",
            benchmark_returns=benchmark_series,
            risk_free_rate=risk_free_rate,
            trading_days=trading_days,
        )
        for col in returns_matrix.columns
    ]
    asset_metrics_df = pd.DataFrame(asset_rows).sort_values("sharpe_ratio", ascending=False).reset_index(drop=True)

    # 2. Portfolio strategies (static & causal walk-forward)
    weights: dict[str, pd.Series] = {
        "Equal_Weight": optimize_portfolio_weights(investable_returns, "equal_weight"),
        "Inverse_Volatility": optimize_portfolio_weights(investable_returns, "inverse_volatility"),
        "Min_Variance": optimize_portfolio_weights(investable_returns, "min_variance"),
        "Max_Sharpe": optimize_portfolio_weights(
            investable_returns, "max_sharpe", risk_free_rate=risk_free_rate, trading_days=trading_days
        ),
    }

    strat_returns: dict[str, pd.Series] = {
        name: investable_returns @ w for name, w in weights.items()
    }
    strat_returns["WalkForward_MinVar"] = walk_forward_min_variance_returns(investable_returns)
    if benchmark_series is not None:
        strat_returns[f"Benchmark_{benchmark_ticker}"] = benchmark_series

    daily_ret_df = pd.DataFrame(strat_returns)
    cum_ret_df = (1.0 + daily_ret_df).cumprod() - 1.0
    dd_df = daily_ret_df.apply(compute_drawdown_series)
    roll_vol_df = compute_rolling_volatility(daily_ret_df, window=21, trading_days=trading_days)

    port_rows = [
        compute_risk_summary(
            daily_ret_df[col],
            entity_name=col,
            entity_type="PORTFOLIO",
            benchmark_returns=benchmark_series,
            risk_free_rate=risk_free_rate,
            trading_days=trading_days,
        )
        for col in daily_ret_df.columns
    ]
    port_metrics_df = pd.DataFrame(port_rows).sort_values("sharpe_ratio", ascending=False).reset_index(drop=True)

    corr_matrix = returns_matrix.corr()

    return (
        asset_metrics_df,
        corr_matrix,
        PortfolioBacktestResult(
            weights=weights,
            daily_returns=daily_ret_df,
            cumulative_returns=cum_ret_df,
            drawdowns=dd_df,
            rolling_volatility=roll_vol_df,
            metrics_table=port_metrics_df,
        ),
    )
