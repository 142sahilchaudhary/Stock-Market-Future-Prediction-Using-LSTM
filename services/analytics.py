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


def _safe_round(value: Any, decimals: int = 2) -> float | None:
    try:
        num = float(value)
        if math.isnan(num) or math.isinf(num):
            return None
        return round(num, decimals)
    except (TypeError, ValueError):
        return None


def _downsample_indices(length: int, max_points: int = 350) -> list[int]:
    if length <= max_points:
        return list(range(length))
    step = max(1, math.ceil(length / max_points))
    idxs = list(range(0, length, step))
    if idxs[-1] != length - 1:
        idxs.append(length - 1)
    return idxs


def compute_performance_analysis(df: pd.DataFrame, max_chart_points: int = 350) -> dict[str, Any]:
    """Compute comprehensive financial performance analytics for a single stock.

    Formulas:
    - Daily Return (%) = ((Close_t - Close_{t-1}) / Close_{t-1}) * 100
    - Cumulative Return (%) = ((Close_t / Close_0) - 1) * 100
    - Weekly / Monthly / Yearly Return (%) = Resampled period-end close pct_change * 100
    - Annualized Volatility (%) = Daily Return StdDev * sqrt(252) * 100
    """
    if df is None or df.empty:
        raise ValueError("Cannot compute performance analysis on an empty dataset.")

    work = df.copy()
    work.index = pd.to_datetime(work.index)
    work.sort_index(inplace=True)
    work = work[~work.index.duplicated(keep="last")]
    close = pd.to_numeric(work["Close"], errors="coerce")
    volume = pd.to_numeric(work["Volume"], errors="coerce").fillna(0).clip(lower=0)

    valid_mask = close.notna() & (close > 0)
    work = work.loc[valid_mask].copy()
    close = close.loc[valid_mask]
    volume = volume.loc[valid_mask]
    if close.empty:
        raise ValueError("No valid positive closing prices available for performance analysis.")

    # Core daily metrics
    daily_returns = close.pct_change() * 100.0
    daily_returns = daily_returns.replace([np.inf, -np.inf], np.nan)
    valid_daily = daily_returns.dropna()

    first_close = float(close.iloc[0])
    last_close = float(close.iloc[-1])
    cum_returns = ((close / first_close) - 1.0) * 100.0 if first_close > 0 else close * 0.0

    # Volatility (rolling 21 trading-day window ≈ 1 month, annualized by sqrt(252))
    daily_vol_pct = float(valid_daily.std(ddof=1)) if len(valid_daily) > 1 else 0.0
    ann_vol_pct = daily_vol_pct * math.sqrt(252) if daily_vol_pct > 0 else 0.0
    rolling_vol_window = min(21, max(5, len(valid_daily))) if len(valid_daily) >= 5 else 2
    rolling_ann_vol = daily_returns.rolling(window=rolling_vol_window, min_periods=2).std(ddof=1) * math.sqrt(252)

    # Best and worst daily returns
    best_day = None
    worst_day = None
    if not valid_daily.empty:
        best_idx = valid_daily.idxmax()
        worst_idx = valid_daily.idxmin()
        best_day = {"date": str(best_idx)[:10], "return_percent": _safe_round(valid_daily.loc[best_idx], 2)}
        worst_day = {"date": str(worst_idx)[:10], "return_percent": _safe_round(valid_daily.loc[worst_idx], 2)}

    # Resampled periodic returns (pandas 3.0 compatible frequency aliases: W-FRI, ME, YE)
    def _period_table(freq: str, fmt: str) -> list[dict[str, Any]]:
        if len(close) < 2:
            return []
        resampled = close.resample(freq).last().dropna()
        if len(resampled) < 2:
            return []
        pct = resampled.pct_change() * 100.0
        rows: list[dict[str, Any]] = []
        for idx in resampled.index[1:]:
            val = pct.loc[idx]
            if pd.isna(val) or not math.isfinite(float(val)):
                continue
            rows.append(
                {
                    "period": idx.strftime(fmt),
                    "end_date": idx.strftime("%Y-%m-%d"),
                    "close": _safe_round(resampled.loc[idx], 2),
                    "return_percent": _safe_round(val, 2),
                }
            )
        return rows

    weekly_returns = _period_table("W-FRI", "%Y-%m-%d")
    monthly_returns = _period_table("ME", "%Y-%m")
    yearly_returns = _period_table("YE", "%Y")

    # Summary trailing returns (based on available trading sessions)
    def _trailing_return(sessions: int) -> float | None:
        if len(close) <= sessions:
            return None
        base = float(close.iloc[-(sessions + 1)])
        if base <= 0:
            return None
        return _safe_round(((last_close / base) - 1.0) * 100.0, 2)

    base_stats = compute_historical_stats(work)
    base_stats.update(
        {
            "cumulative_return_percent": _safe_round(cum_returns.iloc[-1], 2),
            "avg_daily_return_percent": _safe_round(valid_daily.mean(), 4) if not valid_daily.empty else 0.0,
            "positive_days": int((valid_daily > 0).sum()),
            "negative_days": int((valid_daily < 0).sum()),
            "flat_days": int((valid_daily == 0).sum()),
            "win_rate_percent": _safe_round(float((valid_daily > 0).mean() * 100.0), 1) if not valid_daily.empty else 0.0,
            "best_day": best_day,
            "worst_day": worst_day,
            "latest_weekly_return": weekly_returns[-1]["return_percent"] if weekly_returns else _trailing_return(5),
            "latest_monthly_return": monthly_returns[-1]["return_percent"] if monthly_returns else _trailing_return(21),
            "latest_yearly_return": yearly_returns[-1]["return_percent"] if yearly_returns else _trailing_return(252),
            "trailing_1w_return": _trailing_return(5),
            "trailing_1m_return": _trailing_return(21),
            "trailing_1y_return": _trailing_return(252),
            "daily_volatility_percent": _safe_round(daily_vol_pct, 2),
            "annualized_volatility_percent": _safe_round(ann_vol_pct, 2),
            "latest_volume": int(round(float(volume.iloc[-1]))),
            "volume_vs_avg_ratio": _safe_round(
                float(volume.iloc[-1]) / float(volume.mean()), 2
            ) if float(volume.mean()) > 0 else 1.0,
            "rolling_vol_window": rolling_vol_window,
        }
    )

    # Full daily table DataFrame-ready rows (used by Excel/CSV export)
    daily_records: list[dict[str, Any]] = []
    for dt, row in work.iterrows():
        dr = daily_returns.loc[dt]
        cr = cum_returns.loc[dt]
        rv = rolling_ann_vol.loc[dt]
        daily_records.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "open": _safe_round(row["Open"], 2),
                "high": _safe_round(row["High"], 2),
                "low": _safe_round(row["Low"], 2),
                "close": _safe_round(row["Close"], 2),
                "volume": int(round(float(volume.loc[dt]))),
                "daily_return_percent": _safe_round(dr, 4),
                "cumulative_return_percent": _safe_round(cr, 4),
                "rolling_volatility_percent": _safe_round(rv, 4),
            }
        )

    # Downsampled chart series for fast browser rendering
    sample_idx = _downsample_indices(len(daily_records), max_chart_points)
    sampled_rows = [daily_records[i] for i in sample_idx]

    charts = {
        "dates": [r["date"] for r in sampled_rows],
        "close": [r["close"] for r in sampled_rows],
        "volume": [r["volume"] for r in sampled_rows],
        "daily_returns": [r["daily_return_percent"] for r in sampled_rows],
        "cumulative_returns": [r["cumulative_return_percent"] for r in sampled_rows],
        "rolling_volatility": [r["rolling_volatility_percent"] for r in sampled_rows],
        "monthly_labels": [m["period"] for m in monthly_returns],
        "monthly_returns": [m["return_percent"] for m in monthly_returns],
    }

    # Strictly data-driven observations (zero fabricated claims)
    observations = _build_performance_observations(base_stats, monthly_returns)

    return {
        "metrics": base_stats,
        "weekly_returns": weekly_returns,
        "monthly_returns": monthly_returns,
        "yearly_returns": yearly_returns,
        "daily_records": daily_records,
        "charts": charts,
        "observations": observations,
    }


def _build_performance_observations(
    metrics: dict[str, Any], monthly_returns: list[dict[str, Any]]
) -> list[str]:
    obs: list[str] = []
    cum_ret = metrics.get("cumulative_return_percent")
    if isinstance(cum_ret, (int, float)):
        direction = "positive" if cum_ret > 0 else ("negative" if cum_ret < 0 else "flat")
        obs.append(
            f"The stock delivered a {direction} cumulative return of {cum_ret:+.2f}% "
            f"from {metrics['start_date']} to {metrics['end_date']} ({metrics['total_records']} trading sessions)."
        )

    vol_ratio = metrics.get("volume_vs_avg_ratio")
    if isinstance(vol_ratio, (int, float)):
        if vol_ratio >= 1.2:
            obs.append(
                f"Latest session volume ({metrics['latest_volume']:,}) was {vol_ratio:.2f}x above the period average ({metrics['avg_volume']:,})."
            )
        elif vol_ratio <= 0.8:
            obs.append(
                f"Latest session volume ({metrics['latest_volume']:,}) was {vol_ratio:.2f}x of the period average ({metrics['avg_volume']:,})."
            )
        else:
            obs.append(
                f"Latest session volume ({metrics['latest_volume']:,}) was near the period average ({metrics['avg_volume']:,})."
            )

    ann_vol = metrics.get("annualized_volatility_percent")
    if isinstance(ann_vol, (int, float)):
        obs.append(
            f"Annualized volatility measured {ann_vol:.2f}% ({_describe_volatility(ann_vol)} historical dispersion; "
            f"daily standard deviation {metrics['daily_volatility_percent']:.2f}%)."
        )

    if metrics.get("best_day") and metrics.get("worst_day"):
        obs.append(
            f"Single-day extremes ranged from {metrics['worst_day']['return_percent']:+.2f}% "
            f"({metrics['worst_day']['date']}) to {metrics['best_day']['return_percent']:+.2f}% "
            f"({metrics['best_day']['date']})."
        )

    if monthly_returns:
        best_m = max(monthly_returns, key=lambda m: m["return_percent"] if m["return_percent"] is not None else -9999)
        worst_m = min(monthly_returns, key=lambda m: m["return_percent"] if m["return_percent"] is not None else 9999)
        obs.append(
            f"Across {len(monthly_returns)} completed month(s), the strongest month was {best_m['period']} "
            f"({best_m['return_percent']:+.2f}%) and the weakest was {worst_m['period']} ({worst_m['return_percent']:+.2f}%)."
        )

    return obs


def compute_stock_comparison(
    datasets: dict[str, tuple[pd.DataFrame, dict[str, Any]]],
    max_chart_points: int = 300,
) -> dict[str, Any]:
    """Compare 2 to 5 stocks on an aligned common trading-date index.

    Normalization formula:
        Normalized Price_t = (Close_t / First Available Close) * 100

    Missing dates across different exchanges (e.g. holidays) are excluded via inner join
    so every plotted point compares identical trading dates with zero fabricated prices.
    """
    if len(datasets) < 2:
        raise ValueError("Please provide at least 2 valid stocks to compare.")
    if len(datasets) > 5:
        raise ValueError("A maximum of 5 stocks can be compared at once.")

    close_series: dict[str, pd.Series] = {}
    vol_series: dict[str, pd.Series] = {}
    meta_map: dict[str, dict[str, Any]] = {}
    raw_counts: dict[str, int] = {}

    for symbol, (df, meta) in datasets.items():
        if df is None or df.empty:
            continue
        clean = df.copy()
        clean.index = pd.to_datetime(clean.index)
        clean.sort_index(inplace=True)
        clean = clean[~clean.index.duplicated(keep="last")]
        s_close = pd.to_numeric(clean["Close"], errors="coerce").dropna()
        s_close = s_close[s_close > 0]
        if s_close.empty:
            continue
        close_series[symbol] = s_close
        vol_series[symbol] = pd.to_numeric(clean["Volume"], errors="coerce").reindex(s_close.index).fillna(0).clip(lower=0)
        meta_map[symbol] = meta
        raw_counts[symbol] = int(len(s_close))

    if len(close_series) < 2:
        raise ValueError("At least 2 stocks with valid positive prices are required for comparison.")

    close_df = pd.DataFrame(close_series).sort_index()
    union_count = int(len(close_df))
    aligned_close = close_df.dropna(how="any")
    dropped_dates = union_count - int(len(aligned_close))

    if len(aligned_close) < 2:
        raise ValueError(
            "Selected stocks do not share at least 2 overlapping trading dates in this period. "
            "Try selecting a wider date range."
        )

    aligned_vol = pd.DataFrame(vol_series).reindex(aligned_close.index).fillna(0)
    normalized_df = aligned_close.div(aligned_close.iloc[0], axis=1) * 100.0
    daily_ret_df = aligned_close.pct_change() * 100.0
    cum_ret_df = (aligned_close.div(aligned_close.iloc[0], axis=1) - 1.0) * 100.0

    # Summary table per stock
    summary_rows: list[dict[str, Any]] = []
    for sym in aligned_close.columns:
        c = aligned_close[sym]
        r = daily_ret_df[sym].dropna()
        v = aligned_vol[sym]
        d_vol = float(r.std(ddof=1)) if len(r) > 1 else 0.0
        a_vol = d_vol * math.sqrt(252) if d_vol > 0 else 0.0
        cum_pct = float(((c.iloc[-1] / c.iloc[0]) - 1.0) * 100.0) if float(c.iloc[0]) > 0 else 0.0
        summary_rows.append(
            {
                "symbol": sym,
                "company_name": meta_map[sym].get("company_name", sym),
                "currency_symbol": meta_map[sym].get("currency_symbol", "$"),
                "currency": meta_map[sym].get("currency", "USD"),
                "start_close": _safe_round(c.iloc[0], 2),
                "latest_close": _safe_round(c.iloc[-1], 2),
                "avg_close": _safe_round(c.mean(), 2),
                "max_close": _safe_round(c.max(), 2),
                "min_close": _safe_round(c.min(), 2),
                "cumulative_return_percent": _safe_round(cum_pct, 2),
                "avg_daily_return_percent": _safe_round(r.mean(), 4) if not r.empty else 0.0,
                "daily_volatility_percent": _safe_round(d_vol, 2),
                "annualized_volatility_percent": _safe_round(a_vol, 2),
                "avg_volume": int(round(float(v.mean()))),
                "best_day_percent": _safe_round(r.max(), 2) if not r.empty else None,
                "worst_day_percent": _safe_round(r.min(), 2) if not r.empty else None,
                "raw_records": raw_counts.get(sym, len(c)),
            }
        )

    # Sort copy only for factual historical summary observation
    by_return = sorted(
        summary_rows, key=lambda x: x["cumulative_return_percent"] or -9999, reverse=True
    )
    by_vol = sorted(
        summary_rows, key=lambda x: x["annualized_volatility_percent"] or 0.0
    )

    alignment_note = (
        f"Aligned on {len(aligned_close)} common trading date(s) "
        f"({aligned_close.index[0].strftime('%Y-%m-%d')} to {aligned_close.index[-1].strftime('%Y-%m-%d')}) "
        f"using inner join; {dropped_dates} non-overlapping date(s) across markets/holidays were excluded without fabricating prices."
    )

    observations = [
        alignment_note,
        (
            f"During the selected historical period, {by_return[0]['symbol']} recorded the highest cumulative return "
            f"({by_return[0]['cumulative_return_percent']:+.2f}%), while {by_return[-1]['symbol']} recorded the lowest "
            f"({by_return[-1]['cumulative_return_percent']:+.2f}%). Historical performance does not predict future returns."
        ),
        (
            f"Annualized volatility ranged from {by_vol[0]['annualized_volatility_percent']:.2f}% ({by_vol[0]['symbol']}) "
            f"to {by_vol[-1]['annualized_volatility_percent']:.2f}% ({by_vol[-1]['symbol']})."
        ),
    ]

    # Sample for browser charts
    sample_idx = _downsample_indices(len(aligned_close), max_chart_points)
    dates = [aligned_close.index[i].strftime("%Y-%m-%d") for i in sample_idx]

    def _series_dict(frame: pd.DataFrame, decimals: int = 2) -> dict[str, list[float | None]]:
        return {
            col: [_safe_round(frame[col].iloc[i], decimals) for i in sample_idx]
            for col in frame.columns
        }

    # Build wide comparison records for CSV/Excel export
    aligned_records: list[dict[str, Any]] = []
    for dt in aligned_close.index:
        row: dict[str, Any] = {"date": dt.strftime("%Y-%m-%d")}
        for sym in aligned_close.columns:
            row[f"{sym}_close"] = _safe_round(aligned_close.loc[dt, sym], 2)
            row[f"{sym}_normalized"] = _safe_round(normalized_df.loc[dt, sym], 2)
            row[f"{sym}_daily_return_pct"] = _safe_round(daily_ret_df.loc[dt, sym], 4)
            row[f"{sym}_cum_return_pct"] = _safe_round(cum_ret_df.loc[dt, sym], 4)
            row[f"{sym}_volume"] = int(round(float(aligned_vol.loc[dt, sym])))
        aligned_records.append(row)

    currencies = sorted({r["currency"] for r in summary_rows})
    mixed_currency = len(currencies) > 1

    return {
        "symbols": list(aligned_close.columns),
        "start_date": aligned_close.index[0].strftime("%Y-%m-%d"),
        "end_date": aligned_close.index[-1].strftime("%Y-%m-%d"),
        "aligned_records_count": int(len(aligned_close)),
        "dropped_dates_count": dropped_dates,
        "alignment_note": alignment_note,
        "mixed_currency": mixed_currency,
        "currencies": currencies,
        "summary": summary_rows,
        "observations": observations,
        "aligned_records": aligned_records,
        "charts": {
            "dates": dates,
            "close": _series_dict(aligned_close, 2),
            "normalized": _series_dict(normalized_df, 2),
            "daily_returns": _series_dict(daily_ret_df, 3),
            "cumulative_returns": _series_dict(cum_ret_df, 2),
            "volume": {
                col: [int(round(float(aligned_vol[col].iloc[i]))) for i in sample_idx]
                for col in aligned_vol.columns
            },
        },
    }
