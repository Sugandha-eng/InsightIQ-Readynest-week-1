"""Customer-level revenue and purchasing behavior analytics."""

from __future__ import annotations

import re

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analysis import AnalysisDataError, customer_sales_analysis
from src.dashboard_state import get_filtered_dataframe, get_source_name
from src.data_cleaning import convert_data_types


def _find_column(dataframe: pd.DataFrame, *aliases: str) -> str | None:
    normalized_aliases = {
        re.sub(r"[^a-z0-9]", "", alias.casefold()) for alias in aliases
    }
    return next(
        (
            str(column)
            for column in dataframe.columns
            if re.sub(r"[^a-z0-9]", "", str(column).casefold())
            in normalized_aliases
        ),
        None,
    )


st.title("Customer Analytics")
dataframe = get_filtered_dataframe()
if dataframe is None:
    st.info("Select a dataset in the sidebar to analyze customers.")
    st.stop()

dataframe = convert_data_types(dataframe)
st.caption(
    f"{get_source_name()} · {len(dataframe):,} rows after global filters."
)
if dataframe.empty:
    st.info("The current global filters contain no records.")
    st.stop()

try:
    customers = customer_sales_analysis(dataframe)
except AnalysisDataError as error:
    st.info(f"Customer analytics are unavailable: {error}")
    st.stop()

if customers.empty:
    st.info("No customer records are available in the selected data.")
    st.stop()

customer_key = (
    "customer_id"
    if customers["customer_id"].notna().any()
    else "customer_name"
)
customer_count = int(customers[customer_key].nunique(dropna=True))
revenue = float(pd.to_numeric(customers["sales"], errors="coerce").sum())
average_customer_revenue = revenue / customer_count if customer_count else 0.0
top_customer = customers.iloc[0]

order_column = _find_column(dataframe, "orderid", "transactionid", "invoiceid")
source_customer_column = _find_column(
    dataframe,
    "customerid",
    "clientid",
    "customernumber",
)
if source_customer_column is None or not dataframe[source_customer_column].notna().any():
    source_customer_column = _find_column(dataframe, "customername", "clientname")
repeat_customers = None
if order_column is not None and source_customer_column is not None:
    order_counts = dataframe.groupby(source_customer_column)[order_column].nunique()
    repeat_customers = int(order_counts.gt(1).sum())

kpis = st.columns(4)
kpis[0].metric("Customers", f"{customer_count:,}")
kpis[1].metric("Customer revenue", f"${revenue:,.2f}")
kpis[2].metric(
    "Average revenue per customer",
    f"${average_customer_revenue:,.2f}",
)
kpis[3].metric(
    "Repeat customers",
    f"{repeat_customers:,}" if repeat_customers is not None else "Unavailable",
)

st.subheader("Customer value")
top_customers = customers.head(10).sort_values("sales", ascending=True, kind="stable")
top_customers = top_customers.copy()
top_customers["customer_label"] = top_customers["customer_name"].fillna(
    top_customers["customer_id"]
)
figure = px.bar(
    top_customers,
    x="sales",
    y="customer_label",
    orientation="h",
    labels={"sales": "Revenue", "customer_label": "Customer"},
    color_discrete_sequence=["#0f9d9a"],
)
figure.update_layout(xaxis_tickprefix="$")
st.plotly_chart(figure, width="stretch")

segment_column = _find_column(dataframe, "segment", "customersegment")
if segment_column is not None:
    st.subheader("Revenue by customer segment")
    segment_revenue = (
        dataframe.groupby(segment_column, as_index=False)
        .agg(sales=("sales", "sum"))
        .sort_values("sales", ascending=False, kind="stable")
    )
    segment_figure = px.pie(
        segment_revenue,
        names=segment_column,
        values="sales",
        hole=0.38,
        color_discrete_sequence=["#102a43", "#0f9d9a", "#78c7c4", "#e9a23b"],
    )
    st.plotly_chart(segment_figure, width="stretch")

st.subheader("Customer sales table")
st.dataframe(customers, width="stretch", hide_index=True)
st.download_button(
    "Download customer analytics CSV",
    data=customers.to_csv(index=False).encode("utf-8"),
    file_name="insightiq_customer_analytics.csv",
    mime="text/csv",
)

