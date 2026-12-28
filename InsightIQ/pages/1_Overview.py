from __future__ import annotations

import re

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analysis import (
    AnalysisDataError,
    calculate_average_discount,
    calculate_average_order_value,
    calculate_sales_growth,
    calculate_total_customers,
    calculate_total_orders,
    calculate_total_profit,
    calculate_total_quantity,
    calculate_total_sales,
    category_sales_analysis,
    monthly_profit_analysis,
    monthly_sales_analysis,
    product_sales_analysis,
    profit_analysis,
    regional_sales_analysis,
    segment_sales_analysis,
)
from src.dashboard_state import get_filtered_dataframe, get_source_name
from src.data_cleaning import convert_data_types


NAVY = "#102a43"
TEAL = "#0f9d9a"
PALETTE = [NAVY, TEAL, "#3c7895", "#78c7c4", "#e9a23b", "#9aa9b6"]


def _has_column(dataframe: pd.DataFrame, *aliases: str) -> bool:
    normalized_aliases = {
        re.sub(r"[^a-z0-9]", "", alias.casefold()) for alias in aliases
    }
    return any(
        re.sub(r"[^a-z0-9]", "", str(column).casefold()) in normalized_aliases
        for column in dataframe.columns
    )


def _chart_message(title: str, message: str) -> None:
    st.markdown(f"**{title}**")
    st.info(message)


st.title("Business Intelligence Overview")
st.caption(
    f"Live view of **{get_source_name()}**. All dashboard metrics, charts, "
    "and insights reflect the global filters in the sidebar."
)

active_dataframe = get_filtered_dataframe()
if active_dataframe is None:
    st.info("Select a dataset in the sidebar to load the dashboard.")
    st.stop()

dataframe = convert_data_types(active_dataframe)
st.caption(f"Showing {len(dataframe):,} filtered order-line records.")

revenue = calculate_total_sales(dataframe)
try:
    profit_display = f"${calculate_total_profit(dataframe):,.2f}" if _has_column(dataframe, "profit") else "N/A"
except AnalysisDataError:
    profit_display = "N/A"
try:
    customers_display = f"{calculate_total_customers(dataframe):,}"
except AnalysisDataError:
    customers_display = "N/A"

kpi_columns = st.columns(5)
kpi_columns[0].metric("Total Rows", f"{len(dataframe):,}")
kpi_columns[1].metric("Total Revenue", f"${revenue:,.2f}")
kpi_columns[2].metric("Total Profit", profit_display)
kpi_columns[3].metric("Total Orders", f"{calculate_total_orders(dataframe):,}")
kpi_columns[4].metric("Total Customers", customers_display)

secondary_kpis = st.columns(3)
secondary_kpis[0].metric(
    "Average Order Value",
    f"${calculate_average_order_value(dataframe):,.2f}",
)
secondary_kpis[1].metric(
    "Total Quantity Sold",
    f"{calculate_total_quantity(dataframe):,.0f}"
    if _has_column(dataframe, "quantity", "qty", "units")
    else "N/A",
)
secondary_kpis[2].metric(
    "Average Discount",
    f"{calculate_average_discount(dataframe):.1%}"
    if _has_column(dataframe, "discount", "discountpercent", "discountpercentage")
    else "N/A",
)

st.divider()
st.subheader("Revenue and profitability trends")
trend_columns = st.columns(2)
monthly_sales = monthly_sales_analysis(dataframe)
monthly_profit = monthly_profit_analysis(dataframe)
growth = calculate_sales_growth(dataframe)
with trend_columns[0]:
    with st.container(border=True):
        if monthly_sales.empty:
            _chart_message("Monthly Revenue Trend", "No valid dated revenue is available.")
        else:
            figure = px.line(
                monthly_sales,
                x="month",
                y="sales",
                markers=True,
                labels={"month": "Month", "sales": "Revenue"},
                color_discrete_sequence=[TEAL],
            )
            figure.update_layout(yaxis_tickprefix="$", hovermode="x unified")
            st.markdown("**Monthly Revenue Trend**")
            st.plotly_chart(figure, width="stretch")
with trend_columns[1]:
    with st.container(border=True):
        if monthly_profit.empty:
            _chart_message("Monthly Profit Trend", "A profit column is not available.")
        else:
            figure = px.line(
                monthly_profit,
                x="month",
                y="profit",
                markers=True,
                labels={"month": "Month", "profit": "Profit"},
                color_discrete_sequence=[NAVY],
            )
            figure.update_layout(yaxis_tickprefix="$", hovermode="x unified")
            st.markdown("**Monthly Profit Trend**")
            st.plotly_chart(figure, width="stretch")

st.subheader("Sales performance")
performance_columns = st.columns(2)
category_sales = pd.DataFrame()
regional_sales = pd.DataFrame()
with performance_columns[0]:
    with st.container(border=True):
        if _has_column(dataframe, "category", "productcategory"):
            category_sales = category_sales_analysis(dataframe)
            if category_sales.empty:
                _chart_message("Category-wise Revenue", "No category revenue is available.")
            else:
                figure = px.bar(
                    category_sales,
                    x="category",
                    y="sales",
                    labels={"category": "Category", "sales": "Revenue"},
                    color_discrete_sequence=[TEAL],
                )
                figure.update_layout(yaxis_tickprefix="$")
                st.markdown("**Category-wise Revenue**")
                st.plotly_chart(figure, width="stretch")
        else:
            _chart_message("Category-wise Revenue", "This dataset has no category field.")
with performance_columns[1]:
    with st.container(border=True):
        if _has_column(dataframe, "region", "salesregion"):
            regional_sales = regional_sales_analysis(dataframe)
            if regional_sales.empty:
                _chart_message("Regional Revenue", "No regional revenue is available.")
            else:
                figure = px.bar(
                    regional_sales,
                    x="region",
                    y="sales",
                    labels={"region": "Region", "sales": "Revenue"},
                    color_discrete_sequence=[NAVY],
                )
                figure.update_layout(yaxis_tickprefix="$")
                st.markdown("**Regional Revenue**")
                st.plotly_chart(figure, width="stretch")
        else:
            _chart_message("Regional Revenue", "This dataset has no region field.")

st.subheader("Customers and products")
customer_columns = st.columns(2)
segment_sales = pd.DataFrame()
product_sales = pd.DataFrame()
with customer_columns[0]:
    with st.container(border=True):
        if _has_column(dataframe, "segment", "customersegment"):
            segment_sales = segment_sales_analysis(dataframe)
            customer_column = next(
                (
                    column
                    for column in ("customer_id", "Customer ID", "customer_name", "Customer Name")
                    if column in dataframe.columns
                ),
                None,
            )
            if customer_column is not None:
                distribution = (
                    dataframe.groupby("segment", as_index=False)[customer_column]
                    .nunique()
                    .rename(columns={customer_column: "customers"})
                )
            else:
                distribution = (
                    dataframe.groupby("segment", as_index=False)
                    .size()
                    .rename(columns={"size": "customers"})
                )
            if distribution.empty:
                _chart_message("Customer Segment Distribution", "No customer segments are available.")
            else:
                figure = px.pie(
                    distribution,
                    names="segment",
                    values="customers",
                    hole=0.38,
                    color_discrete_sequence=PALETTE,
                )
                st.markdown("**Customer Segment Distribution**")
                st.plotly_chart(figure, width="stretch")
        else:
            _chart_message("Customer Segment Distribution", "This dataset has no customer segment field.")
with customer_columns[1]:
    with st.container(border=True):
        if _has_column(dataframe, "product_name", "productname", "product"):
            product_sales = product_sales_analysis(dataframe).head(10).sort_values(
                "sales", ascending=True
            )
            if product_sales.empty:
                _chart_message("Top 10 Products by Revenue", "No product sales are available.")
            else:
                figure = px.bar(
                    product_sales,
                    x="sales",
                    y="product",
                    orientation="h",
                    labels={"sales": "Revenue", "product": "Product"},
                    color_discrete_sequence=[TEAL],
                )
                figure.update_layout(xaxis_tickprefix="$")
                st.markdown("**Top 10 Products by Revenue**")
                st.plotly_chart(figure, width="stretch")
        else:
            _chart_message("Top 10 Products by Revenue", "This dataset has no product field.")

st.subheader("Profit versus revenue")
with st.container(border=True):
    if _has_column(dataframe, "profit") and not dataframe.empty:
        scatter = dataframe.copy()
        color_column = "category" if "category" in scatter.columns else None
        figure = px.scatter(
            scatter,
            x="sales",
            y="profit",
            color=color_column,
            hover_data=[
                column
                for column in ("order_id", "customer_id", "product_name")
                if column in scatter.columns
            ],
            labels={"sales": "Revenue", "profit": "Profit"},
            opacity=0.65,
            color_discrete_sequence=PALETTE,
        )
        figure.update_layout(xaxis_tickprefix="$", yaxis_tickprefix="$")
        st.plotly_chart(figure, width="stretch")
    else:
        st.info("A profit field and matching sales records are required for this chart.")

st.subheader("Sales growth analysis")
with st.container(border=True):
    if growth.empty:
        st.info("No monthly sales growth can be calculated for the current selection.")
    else:
        figure = px.bar(
            growth,
            x="month",
            y="sales_growth_pct",
            labels={"month": "Month", "sales_growth_pct": "Month-over-month growth (%)"},
            color="sales_growth_pct",
            color_continuous_scale=["#c75b39", "#dce6e8", TEAL],
        )
        figure.add_hline(y=0, line_color=NAVY, line_width=1)
        st.plotly_chart(figure, width="stretch")
        latest_growth = growth["sales_growth_pct"].dropna()
        if not latest_growth.empty:
            st.metric("Latest monthly sales growth", f"{latest_growth.iloc[-1]:+.1f}%")

st.subheader("Dynamic business insights")
if dataframe.empty:
    st.info("The current filter selection contains no rows; clear or reset filters to continue.")
else:
    best_category = category_sales.iloc[0] if not category_sales.empty else None
    best_region = regional_sales.iloc[0] if not regional_sales.empty else None
    profitable_category = None
    if _has_column(dataframe, "profit") and not category_sales.empty:
        category_profit = profit_analysis(dataframe)
        if not category_profit.empty:
            profitable_category = category_profit.sort_values(
                "profit", ascending=False, kind="stable"
            ).iloc[0]
    best_product = product_sales.iloc[-1] if not product_sales.empty else None
    best_segment = segment_sales.iloc[0] if not segment_sales.empty else None
    latest = growth["sales_growth_pct"].dropna()

    insight_columns = st.columns(3)
    insight_columns[0].metric(
        "Best Performing Region",
        str(best_region["region"]) if best_region is not None else "N/A",
    )
    insight_columns[1].metric(
        "Highest Revenue Category",
        str(best_category["category"]) if best_category is not None else "N/A",
    )
    insight_columns[2].metric(
        "Most Profitable Category",
        str(profitable_category["category"]) if profitable_category is not None else "N/A",
    )
    insight_columns = st.columns(3)
    insight_columns[0].metric(
        "Top Selling Product",
        str(best_product["product"]) if best_product is not None else "N/A",
    )
    insight_columns[1].metric(
        "Highest Revenue Customer Segment",
        str(best_segment["segment"]) if best_segment is not None else "N/A",
    )
    insight_columns[2].metric(
        "Latest Monthly Sales Growth",
        f"{latest.iloc[-1]:+.1f}%" if not latest.empty else "N/A",
    )

    narrative_insights: list[str] = []
    if best_category is not None and revenue > 0:
        cat_share = float(best_category["sales"]) / revenue * 100.0
        narrative_insights.append(
            f"**Highest revenue category:** {best_category['category']} generated "
            f"${float(best_category['sales']):,.2f} ({cat_share:.1f}% of filtered revenue)."
        )
    if best_region is not None and revenue > 0:
        reg_share = float(best_region["sales"]) / revenue * 100.0
        narrative_insights.append(
            f"**Best-performing region:** {best_region['region']} led with "
            f"${float(best_region['sales']):,.2f} ({reg_share:.1f}% of filtered revenue)."
        )
    if not monthly_sales.empty:
        peak_month = monthly_sales.loc[monthly_sales["sales"].idxmax()]
        trend_note = (
            f" Latest month-over-month change is **{latest.iloc[-1]:+.1f}%**."
            if not latest.empty
            else ""
        )
        narrative_insights.append(
            f"**Monthly revenue trend:** Peak sales occurred in "
            f"{peak_month['month'].strftime('%B %Y')} "
            f"(${float(peak_month['sales']):,.2f}).{trend_note}"
        )
    if _has_column(dataframe, "profit") and revenue != 0:
        total_profit = calculate_total_profit(dataframe)
        margin_pct = total_profit / revenue * 100.0
        margin_detail = (
            f"**Profitability:** Overall profit margin is **{margin_pct:.1f}%** "
            f"(${total_profit:,.2f} profit on ${revenue:,.2f} revenue)."
        )
        if profitable_category is not None:
            cat_profit_sorted = profit_analysis(dataframe).sort_values(
                "profit", ascending=False, kind="stable"
            )
            if len(cat_profit_sorted) > 1:
                lowest_cat = cat_profit_sorted.iloc[-1]
                margin_detail += (
                    f" Highest profit category: **{profitable_category['category']}** "
                    f"(${float(profitable_category['profit']):,.2f}); lowest: "
                    f"**{lowest_cat['category']}** "
                    f"(${float(lowest_cat['profit']):,.2f})."
                )
        narrative_insights.append(margin_detail)

    if narrative_insights:
        st.markdown("**Key analytical takeaways**")
        for bullet in narrative_insights:
            st.markdown(f"- {bullet}")
