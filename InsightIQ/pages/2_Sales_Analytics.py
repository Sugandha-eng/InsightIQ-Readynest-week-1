import pandas as pd
import plotly.express as px
import streamlit as st

from src.analysis import (
    calculate_average_order_value,
    calculate_sales_growth,
    calculate_total_orders,
    calculate_total_sales,
    category_sales_analysis,
    monthly_sales_analysis,
    product_sales_analysis,
)
from src.dashboard_state import get_filtered_dataframe, get_source_name
from src.data_cleaning import convert_data_types


st.title("Sales Analytics")
dataframe = get_filtered_dataframe()
if dataframe is None:
    st.info("Select a dataset in the sidebar to analyze sales.")
    st.stop()
dataframe = convert_data_types(dataframe)
st.caption(f"{get_source_name()} · {len(dataframe):,} rows after global filters.")

kpis = st.columns(4)
kpis[0].metric("Revenue", f"${calculate_total_sales(dataframe):,.2f}")
kpis[1].metric("Orders", f"{calculate_total_orders(dataframe):,}")
kpis[2].metric("Average Order Value", f"${calculate_average_order_value(dataframe):,.2f}")
kpis[3].metric("Order Lines", f"{len(dataframe):,}")

monthly = monthly_sales_analysis(dataframe)
growth = calculate_sales_growth(dataframe)
category = category_sales_analysis(dataframe) if "category" in dataframe.columns else pd.DataFrame()
products = (
    product_sales_analysis(dataframe)
    if "product_name" in dataframe.columns
    else pd.DataFrame()
)

columns = st.columns(2)
with columns[0]:
    st.markdown("**Monthly revenue**")
    if monthly.empty:
        st.info("No monthly revenue is available.")
    else:
        figure = px.line(monthly, x="month", y="sales", markers=True)
        figure.update_layout(yaxis_tickprefix="$", hovermode="x unified")
        st.plotly_chart(figure, width="stretch")
with columns[1]:
    st.markdown("**Monthly revenue growth**")
    if growth.empty:
        st.info("No monthly growth can be calculated.")
    else:
        figure = px.bar(
            growth,
            x="month",
            y="sales_growth_pct",
            color="sales_growth_pct",
            color_continuous_scale=["#c75b39", "#dce6e8", "#0f9d9a"],
            labels={"sales_growth_pct": "Growth (%)"},
        )
        figure.add_hline(y=0, line_color="#102a43")
        st.plotly_chart(figure, width="stretch")

columns = st.columns(2)
with columns[0]:
    st.markdown("**Revenue by category**")
    if category.empty:
        st.info("This dataset has no category revenue.")
    else:
        figure = px.bar(
            category,
            x="category",
            y="sales",
            color_discrete_sequence=["#0f9d9a"],
            labels={"sales": "Revenue", "category": "Category"},
        )
        figure.update_layout(yaxis_tickprefix="$")
        st.plotly_chart(figure, width="stretch")
with columns[1]:
    st.markdown("**Top 10 products**")
    if products.empty:
        st.info("This dataset has no product-name field.")
    else:
        figure = px.bar(
            products.head(10).sort_values("sales"),
            x="sales",
            y="product",
            orientation="h",
            labels={"sales": "Revenue", "product": "Product"},
            color_discrete_sequence=["#102a43"],
        )
        figure.update_layout(xaxis_tickprefix="$")
        st.plotly_chart(figure, width="stretch")

st.subheader("Filtered sales table")
st.dataframe(category, width="stretch", hide_index=True)
