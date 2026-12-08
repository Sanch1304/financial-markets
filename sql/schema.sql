-- MySQL 8.0+ Schema for Financial Market Risk and Portfolio Analytics

CREATE DATABASE IF NOT EXISTS financial_risk_analytics;
USE financial_risk_analytics;

CREATE TABLE IF NOT EXISTS assets (
    asset_id INT AUTO_INCREMENT PRIMARY KEY,
    ticker VARCHAR(16) NOT NULL UNIQUE,
    asset_name VARCHAR(128) NOT NULL,
    asset_class VARCHAR(64) NOT NULL,
    sector VARCHAR(64) NOT NULL,
    is_benchmark TINYINT(1) NOT NULL DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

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
        FOREIGN KEY (asset_id) REFERENCES assets(asset_id)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS portfolio_weights (
    weight_id INT AUTO_INCREMENT PRIMARY KEY,
    strategy_name VARCHAR(64) NOT NULL,
    asset_id INT NOT NULL,
    weight DOUBLE NOT NULL,
    effective_date DATE NOT NULL,
    UNIQUE KEY uq_strategy_asset_date (strategy_name, asset_id, effective_date),
    CONSTRAINT fk_weights_asset
        FOREIGN KEY (asset_id) REFERENCES assets(asset_id)
        ON DELETE CASCADE
);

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
