"""Historical analytics and transparent, rule-based summary generation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def compute_historical_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute genuine historical market statistics from an OHLCV DataFrame."""
    if df is None or df.empty:
        raise ValueError("Cannot compute statistics on an empty dataset.")

    close = df["Close"].astype(float)
    volume = df["Volume"].astype(float)
    returns = close.pct_change().dropna()

    start_close = float(close.iloc[0])
    end_close = float(close.iloc[-1])
    pct_change = ((end_close - start_close) / start_close * 100.0) if start_close > 0 else 0.0

    daily_vol = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    annualized_vol = daily_vol * math.sqrt(252) * 100.0 if daily_vol > 0 else 0.0

    if math.isnan(daily_vol) or math.isinf(daily_vol):
        daily_vol = 0.0
        annualized_vol = 0.0

    max_idx = close.idxmax()
    min_idx = close.idxmin()

    return {
        "start_date": str(df.index[0])[:10],
        "end_date": str(df.index[-1])[:10],
        "total_records": int(len(df)),
        "start_close": round(start_close, 2),
        "latest_close": round(end_close, 2),
        "avg_close": round(float(close.mean()), 2),
        "median_close": round(float(close.median()), 2),
        "max_close": round(float(close.max()), 2),
        "max_close_date": str(max_idx)[:10],
        "min_close": round(float(close.min()), 2),
        "min_close_date": str(min_idx)[:10],
        "std_close": round(float(close.std(ddof=1)) if len(close) > 1 else 0.0, 2),
        "avg_volume": int(round(float(volume.mean()))) if not np.isnan(volume.mean()) else 0,
        "max_volume": int(round(float(volume.max()))) if not np.isnan(volume.max()) else 0,
        "historical_change": round(end_close - start_close, 2),
        "historical_change_percent": round(pct_change, 2),
        "daily_volatility_percent": round(daily_vol * 100.0, 2),
        "annualized_volatility_percent": round(annualized_vol, 2),
        "period_high": round(float(df["High"].astype(float).max()), 2),
        "period_low": round(float(df["Low"].astype(float).min()), 2),
    }


def _describe_trend(pct_change: float) -> str:
    if pct_change >= 5.0:
        return "notably upward"
    if pct_change >= 1.0:
        return "moderately upward"
    if pct_change <= -5.0:
        return "notably downward"
    if pct_change <= -1.0:
        return "moderately downward"
    return "relatively flat"


def _describe_volatility(ann_vol: float) -> str:
    if ann_vol >= 40.0:
        return "high"
    if ann_vol >= 20.0:
        return "moderate"
    return "relatively low"


def _describe_mape(mape: float | None) -> str:
    if mape is None:
        return "not available"
    if mape < 3.0:
        return "strong historical fit on the holdout window"
    if mape < 7.0:
        return "reasonable historical fit on the holdout window"
    if mape < 12.0:
        return "moderate forecast error on the holdout window"
    return "elevated forecast error on the holdout window; interpret projections cautiously"


def generate_rule_based_summary(
    *,
    ticker_symbol: str,
    company_name: str,
    currency_symbol: str,
    period_label: str,
    hist_stats: dict[str, Any],
    metrics: dict[str, Any],
    training_info: dict[str, Any],
    current_price: float,
    predicted_prices: list[float],
    forecast_dates: list[str],
    forecast_horizon: int,
) -> dict[str, Any]:
    """Generate a transparent, strictly data-driven analysis summary.

    Every statement maps directly to calculated statistics — no fabricated news or claims.
    """
    final_pred = float(predicted_prices[-1]) if predicted_prices else current_price
    delta = final_pred - current_price
    delta_pct = (delta / current_price * 100.0) if current_price > 0 else 0.0
    hist_trend = _describe_trend(hist_stats.get("historical_change_percent", 0.0))
    pred_trend = _describe_trend(delta_pct)
    vol_label = _describe_volatility(hist_stats.get("annualized_volatility_percent", 0.0))
    fit_label = _describe_mape(metrics.get("mape"))

    r2 = metrics.get("r2_score")
    r2_text = f"{r2:.4f}" if isinstance(r2, (int, float)) else "N/A"
    mape = metrics.get("mape")
    mape_text = f"{mape:.2f}%" if isinstance(mape, (int, float)) else "N/A"

    return {
        "stock_overview": (
            f"{company_name} ({ticker_symbol}) was analyzed using {hist_stats['total_records']} "
            f"trading sessions covering the {period_label} window "
            f"({hist_stats['start_date']} to {hist_stats['end_date']}). "
            f"The latest recorded closing price is {currency_symbol}{current_price:,.2f}."
        ),
        "historical_analysis": (
            f"Across the selected period, the closing price moved from "
            f"{currency_symbol}{hist_stats['start_close']:,.2f} to "
            f"{currency_symbol}{hist_stats['latest_close']:,.2f}, a net change of "
            f"{hist_stats['historical_change_percent']:+.2f}% ({hist_trend}). "
            f"The stock recorded an average closing price of {currency_symbol}{hist_stats['avg_close']:,.2f}, "
            f"with a high of {currency_symbol}{hist_stats['max_close']:,.2f} on {hist_stats['max_close_date']} "
            f"and a low of {currency_symbol}{hist_stats['min_close']:,.2f} on {hist_stats['min_close_date']}."
        ),
        "data_statistics": (
            f"Average daily trading volume was {hist_stats['avg_volume']:,} shares "
            f"(peak volume {hist_stats['max_volume']:,}). Daily return volatility measured "
            f"{hist_stats['daily_volatility_percent']:.2f}% (annualized "
            f"{hist_stats['annualized_volatility_percent']:.2f}%, indicating {vol_label} historical dispersion)."
        ),
        "model_performance": (
            f"The PyTorch LSTM model ({training_info.get('num_layers', 1)} layer(s), "
            f"{training_info.get('hidden_size', 32)} hidden units, "
            f"{'stationary log-return' if training_info.get('target_mode', 'log_return') == 'log_return' else 'raw price'} target, "
            f"lookback {training_info.get('lookback', 60)} days) was trained chronologically on "
            f"{training_info.get('train_samples', 0)} sequences, early-stopped/checkpointed strictly on "
            f"{training_info.get('val_samples', 0)} validation sequences (best epoch {training_info.get('best_epoch', 1)}/{training_info.get('epochs', 0)}), "
            f"and evaluated on {training_info.get('test_samples', 0)} genuinely unseen holdout sequences. "
            f"Test metrics: MAE {currency_symbol}{metrics['mae']:.2f}, RMSE {currency_symbol}{metrics['rmse']:.2f}, "
            f"MAPE {mape_text}, R² {r2_text}"
            + (f", Directional Accuracy {metrics['directional_accuracy']:.1f}%" if metrics.get("directional_accuracy") is not None else "")
            + f" — reflecting {fit_label}."
        ),
        "future_prediction_summary": (
            f"Using recursive multi-step forecasting over the next {forecast_horizon} trading day(s) "
            f"({forecast_dates[0]} to {forecast_dates[-1]}), the model projects a closing price of "
            f"{currency_symbol}{final_pred:,.2f} on {forecast_dates[-1]}, representing a projected "
            f"move of {currency_symbol}{delta:+,.2f} ({delta_pct:+.2f}%, {pred_trend}) from the "
            f"reference closing price of {currency_symbol}{current_price:,.2f}."
        ),
        "percentage_change_analysis": {
            "reference_price": round(current_price, 2),
            "target_price": round(final_pred, 2),
            "absolute_change": round(delta, 2),
            "percent_change": round(delta_pct, 2),
            "predicted_high": round(max(predicted_prices), 2) if predicted_prices else round(current_price, 2),
            "predicted_low": round(min(predicted_prices), 2) if predicted_prices else round(current_price, 2),
            "direction": "Bullish Estimate" if delta_pct > 0.5 else ("Bearish Estimate" if delta_pct < -0.5 else "Neutral Estimate"),
        },
        "final_analysis": (
            f"The selected stock ({ticker_symbol}) was analyzed using historical closing prices and "
            "evaluated strictly on a chronological holdout split without random shuffling. "
            "The LSTM model was assessed using MAE, RMSE, MAPE, and R² Score, and recursive "
            "forecasting generated the estimated price trajectory shown above. "
            "These estimates are statistical outputs from historical patterns and are NOT guaranteed "
            "future market prices or financial advice."
        ),
    }
