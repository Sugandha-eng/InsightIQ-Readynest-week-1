"""Filtered report summaries and PDF export generation."""

from __future__ import annotations

from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.graphics.shapes import Drawing, String
from reportlab.graphics.charts.barcharts import VerticalBarChart

from src.analysis import (
    AnalysisDataError,
    calculate_average_discount,
    calculate_average_order_value,
    calculate_total_customers,
    calculate_total_orders,
    calculate_total_profit,
    calculate_total_quantity,
    calculate_total_sales,
    category_sales_analysis,
    monthly_sales_analysis,
    regional_sales_analysis,
)
from src.forecasting import ForecastingDataError, forecast_sales
from src.segmentation import (
    SegmentationDataError,
    calculate_rfm,
    summarize_segments,
)


NAVY = colors.HexColor("#102A43")
TEAL = colors.HexColor("#0F9D9A")
LIGHT_GREY = colors.HexColor("#F2F5F7")


def build_report_context(
    dataframe: pd.DataFrame,
    *,
    source_name: str,
    source_type: str = "unknown",
    forecast_horizon: int = 3,
) -> dict[str, Any]:
    """Calculate report data and insights from the supplied filtered records."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    has_profit = _has_field(dataframe, {"profit", "netprofit"})
    has_order_id = _has_field(dataframe, {"orderid"})
    has_quantity = _has_field(dataframe, {"quantity", "qty", "units"})
    has_discount = _has_field(
        dataframe,
        {"discount", "discountpercent", "discountpercentage"},
    )
    metrics: dict[str, Any] = {
        "filtered_rows": int(len(dataframe)),
        "total_revenue": calculate_total_sales(dataframe),
        "total_profit": calculate_total_profit(dataframe) if has_profit else None,
        "total_orders": calculate_total_orders(dataframe) if has_order_id else None,
        "total_quantity": calculate_total_quantity(dataframe) if has_quantity else None,
        "average_discount": calculate_average_discount(dataframe) if has_discount else None,
    }
    try:
        metrics["total_customers"] = calculate_total_customers(dataframe)
    except (ValueError, KeyError):
        metrics["total_customers"] = None
    metrics["average_order_value"] = (
        calculate_average_order_value(dataframe) if has_order_id else None
    )

    monthly = monthly_sales_analysis(dataframe)
    category = _optional_grouped_analysis(
        dataframe, "category", category_sales_analysis
    )
    regional = _optional_grouped_analysis(
        dataframe, "region", regional_sales_analysis
    )
    profit_by_category = category.copy()
    if not profit_by_category.empty and "profit" in profit_by_category:
        profit_by_category = profit_by_category.sort_values(
            "profit", ascending=False, kind="stable"
        )

    insights: list[str] = []
    _append_leader_insight(insights, category, "category", "sales", "Highest-revenue category")
    _append_leader_insight(insights, regional, "region", "sales", "Best-performing region")
    _append_leader_insight(
        insights, profit_by_category, "category", "profit", "Most profitable category"
    )
    if not monthly.empty:
        latest = monthly.iloc[-1]
        insights.append(
            f"Latest observed sales month: {pd.Timestamp(latest['month']).strftime('%B %Y')} "
            f"(${float(latest['sales']):,.2f})."
        )
        growth = monthly.assign(
            growth=pd.to_numeric(monthly["sales"], errors="coerce").pct_change(fill_method=None)
        )
        last_growth = growth.iloc[-1]["growth"]
        if pd.notna(last_growth) and np.isfinite(last_growth):
            insights.append(
                f"Latest month-over-month sales growth: {float(last_growth) * 100:.2f}%."
            )

    segmentation, segment_summary, segment_error = _segment_report(dataframe)
    if not segment_summary.empty:
        leader = segment_summary.sort_values(
            "revenue", ascending=False, kind="stable"
        ).iloc[0]
        insights.append(
            f"Customer segment with the highest revenue: {leader['segment']} "
            f"(${float(leader['revenue']):,.2f})."
        )

    forecast, forecast_error = _forecast_report(dataframe, forecast_horizon)
    if forecast is not None and not forecast.future_forecast.empty:
        forecast_total = float(forecast.future_forecast["predicted_sales"].sum())
        insights.append(
            f"Expected revenue over the next {forecast_horizon} months: "
            f"${forecast_total:,.2f} using {forecast.selected_model}."
        )

    summary_rows = [
        ("Dataset", source_name),
        ("Source type", source_type),
        ("Filtered rows", metrics["filtered_rows"]),
        ("Total revenue", metrics["total_revenue"]),
        ("Total profit", metrics["total_profit"]),
        ("Total orders", metrics["total_orders"]),
        ("Total customers", metrics["total_customers"]),
        ("Average order value", metrics["average_order_value"]),
        ("Total quantity sold", metrics["total_quantity"]),
        ("Average discount", metrics["average_discount"]),
    ]
    return {
        "source_name": source_name,
        "source_type": source_type,
        "row_count": len(dataframe),
        "metrics": metrics,
        "monthly_sales": monthly,
        "category_performance": category,
        "regional_performance": regional,
        "segment_summary": segment_summary,
        "rfm_customers": segmentation,
        "segmentation_error": segment_error,
        "forecast": forecast,
        "forecast_error": forecast_error,
        "insights": insights,
        "summary_rows": summary_rows,
        "forecast_horizon": forecast_horizon,
    }


def build_summary_csv(context: dict[str, Any]) -> bytes:
    """Serialize report KPIs and insight statements as a UTF-8 CSV."""
    rows = [
        {"section": "KPI", "item": label, "value": value}
        for label, value in context["summary_rows"]
    ]
    rows.extend(
        {"section": "Business insight", "item": f"Insight {index}", "value": insight}
        for index, insight in enumerate(context["insights"], start=1)
    )
    return pd.DataFrame(rows, columns=["section", "item", "value"]).to_csv(
        index=False
    ).encode("utf-8")


def build_pdf_report(context: dict[str, Any]) -> bytes:
    """Generate an A4 report with actual KPIs, insights, and vector charts."""
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="InsightIQ Business Intelligence Report",
        author="InsightIQ",
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="InsightIQTitle",
            parent=styles["Title"],
            textColor=NAVY,
            alignment=TA_CENTER,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="InsightIQSection",
            parent=styles["Heading2"],
            textColor=NAVY,
            spaceBefore=10,
            spaceAfter=6,
        )
    )

    story = [
        Paragraph("InsightIQ – Business Intelligence Report", styles["InsightIQTitle"]),
        Paragraph(
            f"Dataset: {_escape(context['source_name'])} · "
            f"Source: {_escape(context['source_type'])} · "
            f"Filtered records: {context['row_count']:,}",
            styles["Normal"],
        ),
        Spacer(1, 8),
        Paragraph("KPI Summary", styles["InsightIQSection"]),
        _report_table(
            [
                ["Metric", "Value"],
                *[
                    [str(label), _format_metric(label, value)]
                    for label, value in context["summary_rows"][2:]
                ],
            ]
        ),
    ]
    if context["insights"]:
        story.extend(
            [
                Paragraph("Business Insights", styles["InsightIQSection"]),
                *[
                    Paragraph(f"• {_escape(insight)}", styles["BodyText"])
                    for insight in context["insights"]
                ],
            ]
        )

    story.append(Paragraph("Sales Performance", styles["InsightIQSection"]))
    charts = [
        _bar_chart_image(
            context["category_performance"],
            "category",
            "sales",
            "Revenue by Category",
        ),
        _bar_chart_image(
            context["regional_performance"],
            "region",
            "sales",
            "Revenue by Region",
        ),
    ]
    available_charts = [chart for chart in charts if chart is not None]
    if available_charts:
        chart_row = Table([available_charts], colWidths=[87 * mm] * len(available_charts))
        chart_row.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 2),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                    ("TOPPADDING", (0, 0), (-1, -1), 2),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ]
            )
        )
        story.append(chart_row)
    else:
        story.append(Paragraph("No category or regional revenue fields are available.", styles["BodyText"]))

    for section, key in (
        ("Regional Performance", "regional_performance"),
        ("Category Performance", "category_performance"),
        ("Customer Segmentation Summary", "segment_summary"),
    ):
        table_data = context[key]
        if isinstance(table_data, pd.DataFrame) and not table_data.empty:
            story.extend(
                [
                    Paragraph(section, styles["InsightIQSection"]),
                    _report_table(_dataframe_table_rows(table_data)),
                ]
            )

    forecast = context["forecast"]
    story.append(Paragraph("Forecast Summary", styles["InsightIQSection"]))
    if forecast is None:
        story.append(Paragraph(_escape(context["forecast_error"] or "Forecast unavailable."), styles["BodyText"]))
    else:
        forecast_rows = [
            ["Forecast month", "Predicted sales"],
            *[
                [
                    pd.Timestamp(row.month).strftime("%b %Y"),
                    f"${float(row.predicted_sales):,.2f}",
                ]
                for row in forecast.future_forecast.itertuples(index=False)
            ],
        ]
        story.append(_report_table(forecast_rows))
        story.append(
            Paragraph(
                f"Selected model: {_escape(forecast.selected_model)}. "
                f"Historical trend: {_escape(forecast.historical_trend['trend'])}.",
                styles["BodyText"],
            )
        )

    document.build(story)
    return buffer.getvalue()


def _segment_report(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, str | None]:
    try:
        rfm = calculate_rfm(dataframe)
        return rfm, summarize_segments(rfm), None
    except (SegmentationDataError, ValueError) as error:
        return pd.DataFrame(), pd.DataFrame(), str(error)


def _forecast_report(dataframe: pd.DataFrame, horizon: int):
    try:
        return forecast_sales(dataframe, horizon=horizon), None
    except (ForecastingDataError, ValueError) as error:
        return None, str(error)


def _has_sales(dataframe: pd.DataFrame) -> bool:
    normalized_columns = {
        "".join(character for character in str(column).casefold() if character.isalnum())
        for column in dataframe.columns
    }
    return bool(normalized_columns & {"sales", "revenue", "totalsales", "salesamount"})


def _has_field(dataframe: pd.DataFrame, aliases: set[str]) -> bool:
    normalized_aliases = {
        "".join(character for character in alias.casefold() if character.isalnum())
        for alias in aliases
    }
    return any(
        "".join(character for character in str(column).casefold() if character.isalnum())
        in normalized_aliases
        for column in dataframe.columns
    )


def _optional_grouped_analysis(dataframe: pd.DataFrame, dimension: str, function):
    aliases = {
        "category": {"category", "productcategory"},
        "region": {"region", "salesregion"},
    }[dimension]
    if not _has_sales(dataframe) or not _has_field(dataframe, aliases):
        return pd.DataFrame()
    try:
        return function(dataframe)
    except AnalysisDataError:
        return pd.DataFrame()


def _append_leader_insight(
    insights: list[str],
    dataframe: pd.DataFrame,
    dimension: str,
    metric: str,
    label: str,
) -> None:
    if dataframe.empty or dimension not in dataframe or metric not in dataframe:
        return
    valid = dataframe.loc[pd.to_numeric(dataframe[metric], errors="coerce").notna()]
    if valid.empty:
        return
    leader = valid.sort_values(metric, ascending=False, kind="stable").iloc[0]
    insights.append(f"{label}: {leader[dimension]} (${float(leader[metric]):,.2f}).")


def _bar_chart_image(
    dataframe: pd.DataFrame,
    category_column: str,
    value_column: str,
    title: str,
) -> Drawing | None:
    if (
        dataframe.empty
        or category_column not in dataframe
        or value_column not in dataframe
    ):
        return None
    ordered = dataframe.sort_values(value_column, ascending=True, kind="stable").tail(8)
    drawing = Drawing(240, 145)
    chart = VerticalBarChart()
    chart.x = 28
    chart.y = 34
    chart.height = 88
    chart.width = 198
    chart.data = [pd.to_numeric(ordered[value_column], errors="coerce").fillna(0).tolist()]
    chart.categoryAxis.categoryNames = ordered[category_column].astype(str).tolist()
    chart.categoryAxis.labels.angle = 25
    chart.categoryAxis.labels.fontSize = 7
    chart.valueAxis.labels.fontSize = 7
    chart.bars[0].fillColor = TEAL
    chart.valueAxis.visibleGrid = True
    drawing.add(chart)
    drawing.add(
        String(120, 132, title, textAnchor="middle", fontSize=9, fillColor=NAVY)
    )
    return drawing


def _report_table(rows: list[list[Any]]) -> Table:
    table = Table(rows, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("LEADING", (0, 0), (-1, -1), 10),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GREY]),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#D7DEE5")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _dataframe_table_rows(dataframe: pd.DataFrame) -> list[list[str]]:
    visible = dataframe.head(30)
    headers = [str(column).replace("_", " ").title() for column in visible.columns]
    rows = [headers]
    for record in visible.itertuples(index=False, name=None):
        rows.append(
            [
                "" if pd.isna(value) else _format_table_value(value)
                for value in record
            ]
        )
    return rows


def _format_table_value(value: Any) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{float(value):,.2f}"
    return str(value)


def _format_metric(label: str, value: Any) -> str:
    if value is None:
        return "Unavailable"
    if isinstance(value, (float, np.floating)):
        if "discount" in label.casefold():
            return f"{float(value):.2%}"
        if "revenue" in label.casefold() or "profit" in label.casefold() or "order value" in label.casefold():
            return f"${float(value):,.2f}"
        return f"{float(value):,.2f}"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    return str(value)


def _escape(value: Any) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
