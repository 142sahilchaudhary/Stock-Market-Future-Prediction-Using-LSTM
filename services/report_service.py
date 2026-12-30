"""PDF Report Generator using ReportLab with embedded Matplotlib chart."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#0b1224")
SLATE = colors.HexColor("#1e293b")
CYAN = colors.HexColor("#06b6d4")
BLUE = colors.HexColor("#2563eb")
LIGHT_BG = colors.HexColor("#f1f5f9")
MUTED = colors.HexColor("#475569")
BORDER = colors.HexColor("#cbd5e1")
RED_WARN = colors.HexColor("#991b1b")
WARN_BG = colors.HexColor("#fef2f2")


def _pdf_currency(code: str | None) -> str:
    """Use PDF-safe currency prefixes (standard Helvetica lacks ₹ glyph)."""
    mapping = {"USD": "$", "INR": "INR ", "EUR": "EUR ", "GBP": "GBP ", "JPY": "JPY "}
    return mapping.get((code or "USD").upper(), f"{(code or 'USD').upper()} ")


def _render_forecast_chart(
    *,
    ticker_symbol: str,
    historical_dates: list[str],
    historical_closes: list[float],
    test_dates: list[str],
    test_predicted: list[float],
    forecast_dates: list[str],
    forecast_prices: list[float],
    currency_label: str,
) -> io.BytesIO:
    """Render a crisp historical vs. test vs. future forecast chart as PNG bytes."""
    fig, ax = plt.subplots(figsize=(7.4, 3.2), dpi=180)
    fig.patch.set_facecolor("#0d1629")
    ax.set_facecolor("#0a1222")

    import pandas as pd

    if historical_dates and historical_closes:
        hd = pd.to_datetime(historical_dates)
        ax.plot(hd, historical_closes, color="#38bdf8", linewidth=1.8, label="Historical Close")

    if test_dates and test_predicted:
        td = pd.to_datetime(test_dates)
        ax.plot(
            td,
            test_predicted,
            color="#f59e0b",
            linewidth=1.4,
            linestyle="--",
            label="LSTM Test Prediction",
        )

    if forecast_dates and forecast_prices:
        fd = pd.to_datetime(forecast_dates)
        if historical_dates and historical_closes:
            anchor_d = pd.to_datetime([historical_dates[-1]] + forecast_dates)
            anchor_p = [historical_closes[-1]] + list(forecast_prices)
        else:
            anchor_d = fd
            anchor_p = forecast_prices
        ax.plot(
            anchor_d,
            anchor_p,
            color="#22d3ee",
            linewidth=2.0,
            linestyle="-.",
            marker="o",
            markersize=3.2,
            label="Future Forecast",
        )

    ax.set_title(
        f"{ticker_symbol} — Historical Price vs. LSTM Forecast",
        color="#f8fafc",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.set_ylabel(f"Price ({currency_label.strip()})", color="#94a3b8", fontsize=8.5)
    ax.tick_params(colors="#94a3b8", labelsize=7.5)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=7))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#334155")
    ax.grid(color="#1e293b", linestyle="--", linewidth=0.6, alpha=0.8)

    legend = ax.legend(loc="upper left", fontsize=7.5, facecolor="#0f172a", edgecolor="#334155")
    for text in legend.get_texts():
        text.set_color("#e2e8f0")

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_prediction_pdf(
    prediction: dict[str, Any],
    history: dict[str, Any] | None,
    training: dict[str, Any] | None,
) -> bytes:
    """Build a downloadable PDF analysis report for a saved prediction."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title=f"StockPrediction Report - {prediction.get('ticker_symbol', '')}",
        author="StockPrediction",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "SVTitle", parent=styles["Title"], textColor=colors.white, fontSize=18, leading=22, alignment=0
    )
    subtitle_style = ParagraphStyle(
        "SVSub", parent=styles["Normal"], textColor=colors.HexColor("#bae6fd"), fontSize=9.5, leading=13
    )
    h2_style = ParagraphStyle(
        "SVH2", parent=styles["Heading2"], textColor=NAVY, fontSize=12, spaceBefore=12, spaceAfter=5
    )
    body_style = ParagraphStyle(
        "SVBody", parent=styles["Normal"], textColor=SLATE, fontSize=9.2, leading=13.5, spaceAfter=4
    )
    disclaimer_style = ParagraphStyle(
        "SVDisc", parent=styles["Normal"], textColor=RED_WARN, fontSize=8.5, leading=12
    )

    symbol = str(prediction.get("ticker_symbol", "N/A"))
    company_name = str(prediction.get("company_name") or symbol)
    currency_code = prediction.get("currency", "USD")
    cur = _pdf_currency(currency_code)
    created_at = prediction.get("created_at")
    if isinstance(created_at, datetime):
        analysis_date = created_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    else:
        analysis_date = str(created_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))

    elements: list[Any] = []

    # Header banner
    header_data = [
        [
            Paragraph("StockPrediction", title_style),
            Paragraph(
                f"<b>{symbol}</b><br/>{company_name}<br/>Analysis Date: {analysis_date}",
                ParagraphStyle("RH", parent=subtitle_style, alignment=2),
            ),
        ]
    ]
    header_table = Table(header_data, colWidths=[3.3 * inch, 3.7 * inch])
    header_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 16),
                ("RIGHTPADDING", (0, 0), (-1, -1), 16),
                ("TOPPADDING", (0, 0), (-1, -1), 14),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
                ("LINEBELOW", (0, 0), (-1, -1), 3, CYAN),
            ]
        )
    )
    elements.append(header_table)
    elements.append(Spacer(1, 10))

    # Executive KPI row
    current_price = float(prediction.get("current_price", 0.0))
    pred_prices = prediction.get("predicted_prices", [])
    final_price = float(pred_prices[-1]) if pred_prices else current_price
    pct_change = float(prediction.get("predicted_change_percent", 0.0))
    horizon = int(prediction.get("forecast_horizon", len(pred_prices) or 1))

    kpi_rows = [
        ["Reference Close", f"Projected ({horizon}D)", "Estimated Change", "Model"],
        [
            f"{cur}{current_price:,.2f}",
            f"{cur}{final_price:,.2f}",
            f"{pct_change:+.2f}%",
            str(prediction.get("model_name", "PyTorch LSTM")),
        ],
    ]
    kpi_table = Table(kpi_rows, colWidths=[1.75 * inch] * 4)
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
                ("TEXTCOLOR", (0, 0), (-1, 0), MUTED),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 1), (-1, 1), 11),
                ("TEXTCOLOR", (0, 1), (-1, 1), NAVY),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(kpi_table)
    elements.append(Spacer(1, 10))

    # Chart
    hist_data = (history or {}).get("historical_data") or {}
    pred_data = (history or {}).get("predicted_data") or {}
    chart_buf = _render_forecast_chart(
        ticker_symbol=symbol,
        historical_dates=hist_data.get("dates", []),
        historical_closes=hist_data.get("close", []),
        test_dates=pred_data.get("test_dates", []),
        test_predicted=pred_data.get("test_predicted", []),
        forecast_dates=prediction.get("forecast_dates", []),
        forecast_prices=pred_prices,
        currency_label=cur,
    )
    elements.append(Image(chart_buf, width=7.0 * inch, height=3.02 * inch))
    elements.append(Spacer(1, 8))

    # Historical Statistics
    hist_stats = prediction.get("historical_stats") or {}
    elements.append(Paragraph("Historical Market Statistics", h2_style))
    if hist_stats:
        stat_rows = [
            ["Metric", "Value", "Metric", "Value"],
            ["Period Window", f"{hist_stats.get('start_date', '-')} to {hist_stats.get('end_date', '-')}", "Trading Records", str(hist_stats.get("total_records", "-"))],
            ["Average Close", f"{cur}{float(hist_stats.get('avg_close', 0)):,.2f}", "Historical Change", f"{float(hist_stats.get('historical_change_percent', 0)):+.2f}%"],
            ["Maximum Close", f"{cur}{float(hist_stats.get('max_close', 0)):,.2f}", "Minimum Close", f"{cur}{float(hist_stats.get('min_close', 0)):,.2f}"],
            ["Avg Daily Volume", f"{int(hist_stats.get('avg_volume', 0)):,}", "Annualized Volatility", f"{float(hist_stats.get('annualized_volatility_percent', 0)):.2f}%"],
        ]
        st_table = Table(stat_rows, colWidths=[1.6 * inch, 1.9 * inch, 1.65 * inch, 1.85 * inch])
        st_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        elements.append(st_table)

    # LSTM Metrics
    metrics = (training or {}) or ((history or {}).get("model_metrics") or {}) or prediction.get("metrics", {})
    elements.append(Paragraph("LSTM Model Evaluation Metrics (Unseen Test Split)", h2_style))
    mae = metrics.get("mae")
    rmse = metrics.get("rmse")
    mape = metrics.get("mape")
    r2 = metrics.get("r2_score")
    da = metrics.get("directional_accuracy")
    if da is None and prediction.get("metrics"):
        da = prediction["metrics"].get("directional_accuracy")
    metric_rows = [
        ["MAE", "RMSE", "MAPE", "R² Score", "Dir. Accuracy", "Epochs"],
        [
            f"{cur}{float(mae):.4f}" if isinstance(mae, (int, float)) else "N/A",
            f"{cur}{float(rmse):.4f}" if isinstance(rmse, (int, float)) else "N/A",
            f"{float(mape):.2f}%" if isinstance(mape, (int, float)) else "N/A",
            f"{float(r2):.4f}" if isinstance(r2, (int, float)) else "N/A",
            f"{float(da):.1f}%" if isinstance(da, (int, float)) else "N/A",
            str(metrics.get("epochs", (prediction.get("hyperparameters") or {}).get("epochs", "-"))),
        ],
    ]
    m_table = Table(metric_rows, colWidths=[1.16 * inch] * 6)
    m_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), BLUE),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(m_table)

    # Prediction Table
    elements.append(Paragraph("Future Stock Price Forecast Table", h2_style))
    forecast_dates = prediction.get("forecast_dates", [])
    pred_rows = [["Step", "Forecast Date", "Predicted Close", "Change vs. Reference"]]
    for idx, price in enumerate(pred_prices[:30], start=1):
        p = float(price)
        fdate = forecast_dates[idx - 1] if idx - 1 < len(forecast_dates) else f"Day +{idx}"
        chg = ((p - current_price) / current_price * 100.0) if current_price > 0 else 0.0
        pred_rows.append([f"Day +{idx}", fdate, f"{cur}{p:,.2f}", f"{chg:+.2f}%"])
    p_table = Table(pred_rows, colWidths=[1.0 * inch, 2.0 * inch, 2.0 * inch, 2.0 * inch], repeatRows=1)
    p_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    elements.append(p_table)

    # Summary Narrative
    summary = prediction.get("summary") or {}
    if summary:
        elements.append(Paragraph("Data-Driven Analysis Summary", h2_style))
        for key, label in [
            ("stock_overview", "Overview"),
            ("historical_analysis", "Historical Trend"),
            ("model_performance", "Model Performance"),
            ("future_prediction_summary", "Forecast Outlook"),
            ("final_analysis", "Conclusion"),
        ]:
            text = summary.get(key)
            if text:
                elements.append(Paragraph(f"<b>{label}:</b> {text}", body_style))

    elements.append(Spacer(1, 10))
    disc_table = Table(
        [[
            Paragraph(
                "<b>DISCLAIMER:</b> StockPrediction forecasts are generated by a machine learning model "
                "trained strictly on historical market data. They are statistical estimates for "
                "educational and analytical purposes only and do NOT constitute financial advice or "
                "guaranteed future returns.",
                disclaimer_style,
            )
        ]],
        colWidths=[7.0 * inch],
    )
    disc_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
                ("BOX", (0, 0), (-1, -1), 0.8, RED_WARN),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.append(disc_table)

    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()


def _render_analytics_dual_chart(
    ticker_symbol: str,
    dates: list[str],
    cum_returns: list[float | None],
    rolling_vol: list[float | None],
) -> io.BytesIO:
    """Render cumulative returns and rolling annualized volatility side-by-side."""
    import pandas as pd

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.7), dpi=170)
    fig.patch.set_facecolor("#0d1629")

    dt = pd.to_datetime(dates) if dates else []
    for ax in (ax1, ax2):
        ax.set_facecolor("#0a1222")
        ax.tick_params(colors="#94a3b8", labelsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#334155")
        ax.grid(color="#1e293b", linestyle="--", linewidth=0.5, alpha=0.8)

    if len(dt) > 0:
        cr = [float(v) if v is not None else float("nan") for v in cum_returns]
        rv = [float(v) if v is not None else float("nan") for v in rolling_vol]
        ax1.plot(dt, cr, color="#22d3ee", linewidth=1.7)
        ax1.axhline(0, color="#64748b", linewidth=0.8, linestyle="--")
        ax2.plot(dt, rv, color="#f59e0b", linewidth=1.6)
        for ax in (ax1, ax2):
            ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=5))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    ax1.set_title(f"{ticker_symbol} Cumulative Return (%)", color="#f8fafc", fontsize=9.5, fontweight="bold")
    ax2.set_title(f"{ticker_symbol} Rolling Volatility (%)", color="#f8fafc", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


def _render_monthly_returns_chart(
    ticker_symbol: str,
    monthly_labels: list[str],
    monthly_returns: list[float | None],
) -> io.BytesIO:
    """Render monthly return bars colored green/red."""
    fig, ax = plt.subplots(figsize=(7.6, 2.4), dpi=170)
    fig.patch.set_facecolor("#0d1629")
    ax.set_facecolor("#0a1222")

    vals = [float(v) if v is not None else 0.0 for v in monthly_returns[-18:]]
    labels = monthly_labels[-18:]
    bar_colors = ["#10b981" if v >= 0 else "#f43f5e" for v in vals]

    if labels:
        ax.bar(labels, vals, color=bar_colors, width=0.68)
        ax.axhline(0, color="#64748b", linewidth=0.8)
        plt.setp(ax.get_xticklabels(), rotation=32, ha="right", fontsize=6.5, color="#94a3b8")
    ax.set_title(f"{ticker_symbol} Monthly Returns (%)", color="#f8fafc", fontsize=10, fontweight="bold")
    ax.tick_params(colors="#94a3b8", labelsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#334155")
    ax.grid(axis="y", color="#1e293b", linestyle="--", linewidth=0.5, alpha=0.8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


def _render_comparison_norm_chart(comparison: dict[str, Any]) -> io.BytesIO:
    """Render normalized price comparison (Base = 100) for 2–5 stocks."""
    import pandas as pd

    palette = ["#22d3ee", "#10b981", "#f59e0b", "#a78bfa", "#f43f5e"]
    fig, ax = plt.subplots(figsize=(7.6, 3.0), dpi=170)
    fig.patch.set_facecolor("#0d1629")
    ax.set_facecolor("#0a1222")

    charts = comparison.get("charts") or {}
    dates = pd.to_datetime(charts.get("dates") or [])
    norm_map = charts.get("normalized") or {}

    if len(dates) > 0:
        for idx, sym in enumerate(comparison.get("symbols") or []):
            vals = norm_map.get(sym) or []
            ax.plot(dates, vals, label=sym, color=palette[idx % len(palette)], linewidth=1.8)
        ax.axhline(100, color="#64748b", linewidth=0.8, linestyle="--")
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=7))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    ax.set_title("Normalized Price Comparison (Base = 100)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_ylabel("Index (First Close = 100)", color="#94a3b8", fontsize=8)
    ax.tick_params(colors="#94a3b8", labelsize=7.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#334155")
    ax.grid(color="#1e293b", linestyle="--", linewidth=0.5, alpha=0.8)
    legend = ax.legend(loc="upper left", fontsize=7.5, facecolor="#0f172a", edgecolor="#334155")
    for text in legend.get_texts():
        text.set_color("#e2e8f0")

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


def _make_disclaimer_box(width: float = 7.0 * inch) -> Table:
    styles = getSampleStyleSheet()
    disc_style = ParagraphStyle("SVDisc2", parent=styles["Normal"], textColor=RED_WARN, fontSize=8.2, leading=11.5)
    tbl = Table(
        [[
            Paragraph(
                "<b>LIMITATIONS &amp; DISCLAIMER:</b> This report is generated by StockPrediction strictly from "
                "historical market data for analytical and educational purposes. Historical returns and volatility "
                "do not guarantee future outcomes. Any LSTM forecasts shown are statistical estimates from past "
                "patterns and do NOT constitute financial or investment advice.",
                disc_style,
            )
        ]],
        colWidths=[width],
    )
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
                ("BOX", (0, 0), (-1, -1), 0.8, RED_WARN),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return tbl


def generate_stock_analysis_pdf(
    metadata: dict[str, Any],
    analysis: dict[str, Any],
    *,
    latest_prediction: dict[str, Any] | None = None,
) -> bytes:
    """Generate a comprehensive historical performance & BI PDF report for one stock."""
    buffer = io.BytesIO()
    symbol = str(metadata.get("ticker_symbol", "STOCK"))
    company = str(metadata.get("company_name") or symbol)
    cur = _pdf_currency(metadata.get("currency", "USD"))
    m = analysis.get("metrics") or {}
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.58 * inch,
        rightMargin=0.58 * inch,
        topMargin=0.52 * inch,
        bottomMargin=0.52 * inch,
        title=f"StockPrediction Analytics Report - {symbol}",
        author="StockPrediction",
    )

    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("ATitle", parent=styles["Title"], textColor=colors.white, fontSize=18, leading=22, alignment=0)
    sub_st = ParagraphStyle("ASub", parent=styles["Normal"], textColor=colors.HexColor("#bae6fd"), fontSize=9, leading=12.5)
    h2_st = ParagraphStyle("AH2", parent=styles["Heading2"], textColor=NAVY, fontSize=11.5, spaceBefore=11, spaceAfter=4)
    body_st = ParagraphStyle("ABody", parent=styles["Normal"], textColor=SLATE, fontSize=8.9, leading=13, spaceAfter=3)

    elements: list[Any] = []
    # 1-4 Header
    hdr = Table(
        [[
            Paragraph("StockPrediction<br/><font size=10 color='#bae6fd'>Stock Performance &amp; BI Report</font>", title_st),
            Paragraph(
                f"<b>{symbol}</b> — {company}<br/>Period: {m.get('start_date', '-')} to {m.get('end_date', '-')}<br/>Generated: {generated}",
                ParagraphStyle("ARH", parent=sub_st, alignment=2),
            ),
        ]],
        colWidths=[3.4 * inch, 3.65 * inch],
    )
    hdr.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), NAVY),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 14),
            ("RIGHTPADDING", (0, 0), (-1, -1), 14),
            ("TOPPADDING", (0, 0), (-1, -1), 12),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
            ("LINEBELOW", (0, 0), (-1, -1), 3, CYAN),
        ])
    )
    elements.append(hdr)
    elements.append(Spacer(1, 8))

    # 5 Executive Summary KPIs
    elements.append(Paragraph("Executive Summary &amp; Historical Performance Metrics", h2_st))
    kpi_rows = [
        ["Latest Close", "Cumulative Return", "Ann. Volatility", "Win Rate", "Avg Daily Volume"],
        [
            f"{cur}{float(m.get('latest_close', 0)):,.2f}",
            f"{float(m.get('cumulative_return_percent', 0)):+.2f}%",
            f"{float(m.get('annualized_volatility_percent', 0)):.2f}%",
            f"{float(m.get('win_rate_percent', 0)):.1f}%",
            f"{int(m.get('avg_volume', 0)):,}",
        ],
    ]
    kt = Table(kpi_rows, colWidths=[1.41 * inch] * 5)
    kt.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 8),
            ("FONTSIZE", (0, 1), (-1, 1), 10),
            ("TEXTCOLOR", (0, 0), (-1, 0), MUTED),
            ("TEXTCOLOR", (0, 1), (-1, 1), NAVY),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ])
    )
    elements.append(kt)
    elements.append(Spacer(1, 6))

    stat_rows = [
        ["Metric", "Value", "Metric", "Value"],
        ["Start Close", f"{cur}{float(m.get('start_close', 0)):,.2f}", "Average Close", f"{cur}{float(m.get('avg_close', 0)):,.2f}"],
        ["Max Close", f"{cur}{float(m.get('max_close', 0)):,.2f} ({m.get('max_close_date', '-')})", "Min Close", f"{cur}{float(m.get('min_close', 0)):,.2f} ({m.get('min_close_date', '-')})"],
        ["Latest Weekly Return", f"{m['latest_weekly_return']:+.2f}%" if m.get("latest_weekly_return") is not None else "N/A", "Latest Monthly Return", f"{m['latest_monthly_return']:+.2f}%" if m.get("latest_monthly_return") is not None else "N/A"],
        ["Daily Volatility", f"{float(m.get('daily_volatility_percent', 0)):.2f}%", "Trading Sessions", str(m.get("total_records", 0))],
        ["Best Day", f"{m['best_day']['return_percent']:+.2f}% ({m['best_day']['date']})" if m.get("best_day") else "N/A", "Worst Day", f"{m['worst_day']['return_percent']:+.2f}% ({m['worst_day']['date']})" if m.get("worst_day") else "N/A"],
    ]
    st = Table(stat_rows, colWidths=[1.6 * inch, 1.92 * inch, 1.62 * inch, 1.91 * inch])
    st.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.2),
            ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    elements.append(st)
    elements.append(Spacer(1, 8))

    # Charts
    charts = analysis.get("charts") or {}
    dual_buf = _render_analytics_dual_chart(
        symbol, charts.get("dates", []), charts.get("cumulative_returns", []), charts.get("rolling_volatility", [])
    )
    elements.append(Image(dual_buf, width=7.05 * inch, height=2.5 * inch))
    elements.append(Spacer(1, 6))

    if charts.get("monthly_labels"):
        m_buf = _render_monthly_returns_chart(symbol, charts["monthly_labels"], charts["monthly_returns"])
        elements.append(Image(m_buf, width=7.05 * inch, height=2.22 * inch))

    # LSTM Evaluation Section (clearly separated from historical analysis)
    elements.append(Paragraph("Historical LSTM Model Evaluation (Separate from Future Forecasts)", h2_st))
    if latest_prediction:
        lm = latest_prediction.get("metrics") or {}
        nm = latest_prediction.get("naive_metrics") or {}
        lrows = [
            ["Model", "MAE", "RMSE", "MAPE", "R²", "Dir. Acc", "Naive MAE"],
            [
                str(latest_prediction.get("model_name", "LSTM")),
                f"{cur}{float(lm.get('mae', 0)):.2f}" if lm.get("mae") is not None else "N/A",
                f"{cur}{float(lm.get('rmse', 0)):.2f}" if lm.get("rmse") is not None else "N/A",
                f"{float(lm['mape']):.2f}%" if lm.get("mape") is not None else "N/A",
                f"{float(lm['r2_score']):.4f}" if lm.get("r2_score") is not None else "N/A",
                f"{float(lm['directional_accuracy']):.1f}%" if lm.get("directional_accuracy") is not None else "N/A",
                f"{cur}{float(nm['mae']):.2f}" if nm.get("mae") is not None else "N/A",
            ],
        ]
        lt = Table(lrows, colWidths=[1.55 * inch, 0.9 * inch, 0.9 * inch, 0.85 * inch, 0.85 * inch, 0.95 * inch, 1.05 * inch])
        lt.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), BLUE),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ])
        )
        elements.append(lt)
    else:
        elements.append(Paragraph("No saved LSTM evaluation exists yet for this ticker in your account.", body_st))

    # Key Data-Driven Observations
    elements.append(Paragraph("Key Data-Driven Observations", h2_st))
    for obs in analysis.get("observations") or []:
        elements.append(Paragraph(f"&bull; {obs}", body_st))

    # Methodology & Data Quality
    quality = metadata.get("data_quality") or {}
    elements.append(Paragraph("Methodology &amp; Data Quality Audit", h2_st))
    elements.append(
        Paragraph(
            "Prices are split- and dividend-adjusted daily OHLCV records fetched from yfinance. "
            "Daily Return = ((Close_t - Close_{t-1}) / Close_{t-1}) × 100; Cumulative Return = ((Close_t / Close_0) - 1) × 100; "
            "Annualized Volatility = StdDev(Daily Returns) × sqrt(252). "
            + " ".join(quality.get("cleaning_notes") or []),
            body_st,
        )
    )
    elements.append(Spacer(1, 8))
    elements.append(_make_disclaimer_box(7.05 * inch))

    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()


def generate_comparison_pdf(comparison: dict[str, Any]) -> bytes:
    """Generate a multi-stock comparison PDF report with normalized base-100 chart."""
    buffer = io.BytesIO()
    symbols = comparison.get("symbols") or []
    symbols_txt = ", ".join(symbols)
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.52 * inch,
        bottomMargin=0.52 * inch,
        title=f"StockPrediction Comparison Report - {symbols_txt}",
        author="StockPrediction",
    )

    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("CTitle", parent=styles["Title"], textColor=colors.white, fontSize=17, leading=21, alignment=0)
    sub_st = ParagraphStyle("CSub", parent=styles["Normal"], textColor=colors.HexColor("#bae6fd"), fontSize=9, leading=12)
    h2_st = ParagraphStyle("CH2", parent=styles["Heading2"], textColor=NAVY, fontSize=11.5, spaceBefore=11, spaceAfter=4)
    body_st = ParagraphStyle("CBody", parent=styles["Normal"], textColor=SLATE, fontSize=8.9, leading=13, spaceAfter=3)

    elements: list[Any] = []
    hdr = Table(
        [[
            Paragraph("StockPrediction<br/><font size=10 color='#bae6fd'>Multi-Stock Comparison Report</font>", title_st),
            Paragraph(
                f"<b>{symbols_txt}</b><br/>Aligned: {comparison.get('start_date', '-')} to {comparison.get('end_date', '-')}<br/>Generated: {generated}",
                ParagraphStyle("CRH", parent=sub_st, alignment=2),
            ),
        ]],
        colWidths=[3.3 * inch, 3.8 * inch],
    )
    hdr.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), NAVY),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 14),
            ("RIGHTPADDING", (0, 0), (-1, -1), 14),
            ("TOPPADDING", (0, 0), (-1, -1), 12),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
            ("LINEBELOW", (0, 0), (-1, -1), 3, CYAN),
        ])
    )
    elements.append(hdr)
    elements.append(Spacer(1, 10))

    elements.append(Image(_render_comparison_norm_chart(comparison), width=7.1 * inch, height=2.8 * inch))
    elements.append(Spacer(1, 8))

    elements.append(Paragraph("Performance Summary Table (Aligned Common Trading Dates)", h2_st))
    rows = [["Ticker", "Cur", "Start", "Latest", "Cum. Ret %", "Ann. Vol %", "Avg Vol", "Best / Worst"]]
    for r in comparison.get("summary") or []:
        rows.append([
            r["symbol"],
            r["currency"],
            f"{float(r['start_close']):,.2f}",
            f"{float(r['latest_close']):,.2f}",
            f"{float(r['cumulative_return_percent']):+.2f}%",
            f"{float(r['annualized_volatility_percent']):.2f}%",
            f"{int(r['avg_volume']):,}",
            f"{r['best_day_percent']:+.1f}% / {r['worst_day_percent']:+.1f}%",
        ])
    tbl = Table(rows, colWidths=[1.15 * inch, 0.55 * inch, 0.85 * inch, 0.85 * inch, 0.9 * inch, 0.85 * inch, 0.95 * inch, 1.0 * inch])
    tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.8),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    elements.append(tbl)

    elements.append(Paragraph("Key Comparative Observations", h2_st))
    for obs in comparison.get("observations") or []:
        elements.append(Paragraph(f"&bull; {obs}", body_st))

    elements.append(Spacer(1, 10))
    elements.append(_make_disclaimer_box(7.1 * inch))

    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()
