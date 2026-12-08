-- MySQL 8.0+ Analytical SQL Queries for Market Returns, Volatility & Drawdowns

-- 1. Historical Daily Returns & 21-Day Rolling Annualized Volatility per Asset
WITH ordered_prices AS (
    SELECT
        a.ticker,
        a.asset_class,
        p.trade_date,
        p.adj_close,
        p.daily_return,
        p.log_return,
        ROW_NUMBER() OVER (PARTITION BY a.ticker ORDER BY p.trade_date) AS rn
    FROM daily_prices p
    INNER JOIN assets a ON p.asset_id = a.asset_id
)
SELECT
    ticker,
    asset_class,
    trade_date,
    adj_close,
    daily_return,
    STDDEV_SAMP(daily_return) OVER (
        PARTITION BY ticker
        ORDER BY trade_date
        ROWS BETWEEN 20 PRECEDING AND CURRENT ROW
    ) * SQRT(252) AS rolling_vol_21d,
    AVG(daily_return) OVER (
        PARTITION BY ticker
        ORDER BY trade_date
        ROWS BETWEEN 20 PRECEDING AND CURRENT ROW
    ) * 252 AS rolling_ann_return_21d
FROM ordered_prices
WHERE rn > 1
ORDER BY ticker, trade_date;

-- 2. Running Peak and Drawdown Calculation per Asset
WITH running_peaks AS (
    SELECT
        a.ticker,
        p.trade_date,
        p.adj_close,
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
    MIN((adj_close - running_peak) / running_peak) AS max_drawdown,
    MIN(trade_date) AS start_date,
    MAX(trade_date) AS end_date
FROM running_peaks
GROUP BY ticker
ORDER BY max_drawdown ASC;

-- 3. Portfolio Strategy Risk Summary Leaderboard
SELECT
    entity_name AS strategy,
    as_of_date,
    ROUND(annualized_return * 100, 2) AS ann_return_pct,
    ROUND(annualized_volatility * 100, 2) AS ann_vol_pct,
    ROUND(sharpe_ratio, 3) AS sharpe_ratio,
    ROUND(sortino_ratio, 3) AS sortino_ratio,
    ROUND(max_drawdown * 100, 2) AS max_drawdown_pct,
    ROUND(var_95 * 100, 2) AS daily_var_95_pct,
    ROUND(cvar_95 * 100, 2) AS daily_cvar_95_pct
FROM risk_metrics
WHERE entity_type = 'PORTFOLIO'
ORDER BY sharpe_ratio DESC;

-- 4. Out-of-Sample Volatility Forecast Accuracy by Model
SELECT
    model_name,
    COUNT(*) AS n_observations,
    ROUND(SQRT(AVG(sq_error)) * 100, 4) AS rmse_pct,
    ROUND(AVG(abs_error) * 100, 4) AS mae_pct
FROM volatility_forecasts
GROUP BY model_name
ORDER BY rmse_pct ASC;
