"""Statistical diagnostics and ML volatility forecasting with TimeSeriesSplit validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.risk_analytics import compute_risk_summary


FEATURE_COLUMNS: tuple[str, ...] = (
    "rv_5d",
    "rv_10d",
    "rv_21d",
    "rv_63d",
    "ewma_vol_94",
    "abs_ret_1d",
    "abs_ret_5d_mean",
    "sq_ret_5d_mean",
    "ret_5d",
    "ret_21d",
    "ret_63d",
    "parkinson_vol_10d",
    "vol_ratio_5_21",
    "volume_zscore_21d",
)


@dataclass(frozen=True)
class VolatilityModelingResult:
    """Results from statistical diagnostics, time-series CV, and vol-targeted backtest."""

    diagnostics_df: pd.DataFrame
    cv_summary_df: pd.DataFrame
    fold_metrics_df: pd.DataFrame
    oos_predictions_df: pd.DataFrame
    vol_targeted_comparison_df: pd.DataFrame


def compute_statistical_diagnostics(
    returns_matrix: pd.DataFrame,
    trading_days: int = 252,
) -> pd.DataFrame:
    """Compute distribution moments, Jarque-Bera normality test, and volatility clustering."""
    rows: list[dict[str, object]] = []
    for ticker in returns_matrix.columns:
        s = returns_matrix[ticker].dropna()
        arr = s.to_numpy(dtype=float)
        jb_stat, jb_pval = stats.jarque_bera(arr)
        sq = pd.Series(arr ** 2)
        acf_sq_1 = float(sq.autocorr(lag=1))
        acf_sq_5 = float(sq.autocorr(lag=5))
        rows.append(
            {
                "ticker": ticker,
                "observations": len(arr),
                "mean_daily_bps": float(np.mean(arr) * 10_000),
                "daily_std_pct": float(np.std(arr, ddof=1) * 100),
                "ann_vol_pct": float(np.std(arr, ddof=1) * np.sqrt(trading_days) * 100),
                "skewness": float(stats.skew(arr)),
                "excess_kurtosis": float(stats.kurtosis(arr)),
                "jarque_bera_stat": float(jb_stat),
                "jarque_bera_pval": float(jb_pval),
                "sq_ret_acf_lag1": acf_sq_1,
                "sq_ret_acf_lag5": acf_sq_5,
            }
        )
    return pd.DataFrame(rows)


def _compute_causal_ewma_vol(
    returns: pd.Series,
    lam: float = 0.94,
    trading_days: int = 252,
) -> pd.Series:
    """Compute causal RiskMetrics EWMA annualized volatility."""
    r = returns.fillna(0.0).to_numpy(dtype=float)
    var_t = np.zeros_like(r)
    init_var = float(np.var(r[: min(21, len(r))], ddof=1)) if len(r) > 2 else 1e-4
    var_t[0] = max(init_var, 1e-8)
    for i in range(1, len(r)):
        var_t[i] = lam * var_t[i - 1] + (1.0 - lam) * (r[i - 1] ** 2)
    return pd.Series(np.sqrt(var_t * trading_days), index=returns.index)


def build_volatility_dataset(
    prices_df: pd.DataFrame,
    ticker: str = "SPY",
    horizon_days: int = 21,
    trading_days: int = 252,
) -> pd.DataFrame:
    """Build a strictly leak-free feature matrix and forward realized volatility target.

    Features at row t only use market observations up to and including date t.
    The target `target_forward_vol` is the realized annualized volatility over (t+1 .. t+horizon_days).
    """
    sub = prices_df[prices_df["ticker"] == ticker].copy()
    if sub.empty:
        raise ValueError(f"Ticker '{ticker}' not found in price dataset.")
    sub["trade_date"] = pd.to_datetime(sub["trade_date"])
    sub = sub.sort_values("trade_date").reset_index(drop=True)

    ret = sub["daily_return"].fillna(0.0)
    log_hl = np.log((sub["high_price"] / sub["low_price"]).clip(lower=1.0))

    feat = pd.DataFrame({"trade_date": sub["trade_date"], "ticker": ticker})
    feat["rv_5d"] = ret.rolling(5).std(ddof=1) * np.sqrt(trading_days)
    feat["rv_10d"] = ret.rolling(10).std(ddof=1) * np.sqrt(trading_days)
    feat["rv_21d"] = ret.rolling(21).std(ddof=1) * np.sqrt(trading_days)
    feat["rv_63d"] = ret.rolling(63).std(ddof=1) * np.sqrt(trading_days)
    feat["ewma_vol_94"] = _compute_causal_ewma_vol(ret, lam=0.94, trading_days=trading_days)

    feat["abs_ret_1d"] = ret.abs()
    feat["abs_ret_5d_mean"] = ret.abs().rolling(5).mean()
    feat["sq_ret_5d_mean"] = (ret ** 2).rolling(5).mean()

    feat["ret_5d"] = (1.0 + ret).rolling(5).apply(np.prod, raw=True) - 1.0
    feat["ret_21d"] = (1.0 + ret).rolling(21).apply(np.prod, raw=True) - 1.0
    feat["ret_63d"] = (1.0 + ret).rolling(63).apply(np.prod, raw=True) - 1.0

    # Parkinson intraday range volatility estimator
    park_const = 1.0 / (4.0 * np.log(2.0))
    feat["parkinson_vol_10d"] = np.sqrt((park_const * (log_hl ** 2)).rolling(10).mean() * trading_days)
    feat["vol_ratio_5_21"] = feat["rv_5d"] / feat["rv_21d"].clip(lower=1e-6)

    vol_mean = sub["volume"].rolling(21).mean()
    vol_std = sub["volume"].rolling(21).std(ddof=1).clip(lower=1.0)
    feat["volume_zscore_21d"] = (sub["volume"] - vol_mean) / vol_std

    # Forward realized volatility over strictly future window [t+1, t+horizon_days]
    forward_vol = (
        ret.shift(-horizon_days)
        .rolling(horizon_days)
        .std(ddof=1)
        * np.sqrt(trading_days)
    )
    feat["target_forward_vol"] = forward_vol

    return feat.dropna().reset_index(drop=True)


def _qlike_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Quasi-likelihood volatility loss (lower is better)."""
    var_true = np.maximum(y_true, 1e-4) ** 2
    var_pred = np.maximum(y_pred, 1e-4) ** 2
    ratio = var_true / var_pred
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def evaluate_volatility_models(
    prices_df: pd.DataFrame,
    portfolio_daily_returns: pd.Series,
    ticker: str = "SPY",
    horizon_days: int = 21,
    n_splits: int = 5,
    target_annual_vol: float = 0.12,
    risk_free_rate: float = 0.04,
    trading_days: int = 252,
    random_seed: int = 42,
) -> VolatilityModelingResult:
    """Run statistical diagnostics, TimeSeriesSplit ML evaluation, and vol-targeted backtest."""
    returns_matrix = (
        prices_df.pivot(index="trade_date", columns="ticker", values="daily_return")
        .sort_index()
        .dropna(how="all")
        .fillna(0.0)
    )
    diagnostics_df = compute_statistical_diagnostics(returns_matrix, trading_days=trading_days)

    dataset = build_volatility_dataset(
        prices_df, ticker=ticker, horizon_days=horizon_days, trading_days=trading_days
    )
    X = dataset[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    y = dataset["target_forward_vol"].to_numpy(dtype=float)
    dates = dataset["trade_date"].dt.strftime("%Y-%m-%d").to_numpy()

    # Expanding-window time-series cross-validation with a gap to avoid overlap at fold boundaries
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=horizon_days)

    estimators = {
        "Ridge_Regression": lambda: Pipeline(
            [("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))]
        ),
        "Random_Forest": lambda: RandomForestRegressor(
            n_estimators=160,
            max_depth=6,
            min_samples_leaf=10,
            random_state=random_seed,
            n_jobs=1,
        ),
        "Hist_Gradient_Boosting": lambda: HistGradientBoostingRegressor(
            max_iter=160,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=15,
            random_state=random_seed,
        ),
    }

    fold_rows: list[dict[str, object]] = []
    oos_rows: list[dict[str, object]] = []

    for fold_id, (train_idx, test_idx) in enumerate(tscv.split(X), start=1):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        test_dates = dates[test_idx]

        fold_preds: dict[str, np.ndarray] = {
            "Naive_RV21_Baseline": np.maximum(dataset["rv_21d"].to_numpy(dtype=float)[test_idx], 1e-4),
            "EWMA_094_Baseline": np.maximum(dataset["ewma_vol_94"].to_numpy(dtype=float)[test_idx], 1e-4),
        }

        for model_name, factory in estimators.items():
            model = factory()
            model.fit(X_train, y_train)
            preds = np.maximum(model.predict(X_test), 1e-4)
            fold_preds[model_name] = preds

        for model_name, preds in fold_preds.items():
            rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
            mae = float(mean_absolute_error(y_test, preds))
            r2 = float(r2_score(y_test, preds))
            qlike = _qlike_loss(y_test, preds)
            fold_rows.append(
                {
                    "model_name": model_name,
                    "fold_id": fold_id,
                    "test_start": str(test_dates[0]),
                    "test_end": str(test_dates[-1]),
                    "n_samples": len(y_test),
                    "rmse": rmse,
                    "mae": mae,
                    "r2": r2,
                    "qlike": qlike,
                }
            )
            for dt, actual_v, pred_v in zip(test_dates, y_test, preds):
                err = float(pred_v - actual_v)
                oos_rows.append(
                    {
                        "ticker": ticker,
                        "trade_date": str(dt),
                        "model_name": model_name,
                        "fold_id": fold_id,
                        "actual_realized_vol": float(actual_v),
                        "predicted_vol": float(pred_v),
                        "abs_error": abs(err),
                        "sq_error": err ** 2,
                    }
                )

    fold_metrics_df = pd.DataFrame(fold_rows)
    oos_predictions_df = pd.DataFrame(oos_rows)

    # Pooled OOS summary per model
    summary_rows: list[dict[str, object]] = []
    for model_name, grp in oos_predictions_df.groupby("model_name", sort=False):
        y_t = grp["actual_realized_vol"].to_numpy(dtype=float)
        y_p = grp["predicted_vol"].to_numpy(dtype=float)
        summary_rows.append(
            {
                "model_name": model_name,
                "oos_observations": len(grp),
                "rmse": float(np.sqrt(mean_squared_error(y_t, y_p))),
                "mae": float(mean_absolute_error(y_t, y_p)),
                "r2": float(r2_score(y_t, y_p)),
                "qlike": _qlike_loss(y_t, y_p),
            }
        )
    cv_summary_df = pd.DataFrame(summary_rows).sort_values("rmse", ascending=True).reset_index(drop=True)

    # Select best ML model (lowest OOS RMSE among ML models) for volatility-targeted overlay evaluation
    ml_candidates = cv_summary_df[cv_summary_df["model_name"].isin(estimators.keys())]
    best_ml_name = str(ml_candidates.iloc[0]["model_name"])
    best_oos = oos_predictions_df[oos_predictions_df["model_name"] == best_ml_name].copy()
    best_oos["trade_date"] = pd.to_datetime(best_oos["trade_date"])
    pred_vol_series = best_oos.set_index("trade_date")["predicted_vol"].sort_index()

    # Align with portfolio daily returns; shift predicted vol by 1 day for strict causality
    aligned = pd.concat(
        [portfolio_daily_returns.rename("raw_port"), pred_vol_series.rename("pred_vol")],
        axis=1,
        join="inner",
    ).dropna()

    leverage = (target_annual_vol / aligned["pred_vol"].shift(1)).clip(lower=0.35, upper=1.35).fillna(1.0)
    vol_targeted_ret = aligned["raw_port"] * leverage

    unhedged_summary = compute_risk_summary(
        aligned["raw_port"],
        entity_name="Unhedged_Equal_Weight_OOS",
        entity_type="PORTFOLIO",
        risk_free_rate=risk_free_rate,
        trading_days=trading_days,
    )
    targeted_summary = compute_risk_summary(
        vol_targeted_ret,
        entity_name=f"VolTargeted_{best_ml_name}_OOS",
        entity_type="PORTFOLIO",
        risk_free_rate=risk_free_rate,
        trading_days=trading_days,
    )
    vol_targeted_comparison_df = pd.DataFrame([unhedged_summary, targeted_summary])

    return VolatilityModelingResult(
        diagnostics_df=diagnostics_df,
        cv_summary_df=cv_summary_df,
        fold_metrics_df=fold_metrics_df,
        oos_predictions_df=oos_predictions_df,
        vol_targeted_comparison_df=vol_targeted_comparison_df,
    )
