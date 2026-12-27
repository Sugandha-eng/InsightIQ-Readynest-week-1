import pandas as pd
import plotly.express as px
import streamlit as st

from src.analysis import (
    calculate_average_discount,
    calculate_average_order_value,
    calculate_sales_growth,
    calculate_total_customers,
    calculate_total_orders,
    calculate_total_profit,
    calculate_total_quantity,
    calculate_total_sales,
    category_sales_analysis,
    customer_sales_analysis,
    filter_dataframe,
    monthly_profit_analysis,
    monthly_sales_analysis,
    product_sales_analysis,
    profit_analysis,
    regional_sales_analysis,
    segment_sales_analysis,
)
from src.dashboard_state import get_active_dataframe, get_filtered_dataframe, get_source_name
from src.data_cleaning import convert_data_types


FILTER_KEYS = {
    "date_range": "insightiq_eda_date_range",
    "regions": "insightiq_eda_regions",
    "categories": "insightiq_eda_categories",
    "sub_categories": "insightiq_eda_sub_categories",
    "segments": "insightiq_eda_segments",
    "states": "insightiq_eda_states",
}

st.title("Exploratory Data Analysis")
st.caption("Interactive analysis uses the selected dataset and global sidebar filters.")

active_dataframe = get_active_dataframe()
global_dataframe = get_filtered_dataframe()
if active_dataframe is None or global_dataframe is None:
    st.info("Select a dataset in the sidebar before opening Exploratory Analysis.")
    st.stop()

dataframe = convert_data_types(global_dataframe)
st.caption(f"Source: {get_source_name()} · {len(dataframe):,} rows after global filters.")

required_columns = [
    "order_date",
    "order_id",
    "customer_id",
    "customer_name",
    "sales",
    "profit",
    "quantity",
    "discount",
    "category",
    "sub_category",
    "region",
    "segment",
    "state",
    "product_name",
]
missing_columns = [column for column in required_columns if column not in dataframe.columns]
if missing_columns:
    st.error(
        "The cleaned dataset is missing fields required for the Superstore EDA: "
        + ", ".join(missing_columns)
    )
    st.stop()

valid_dates = dataframe["order_date"].dropna()
if valid_dates.empty:
    st.info("No rows with valid order dates match the current global filters.")
    st.stop()

minimum_date = valid_dates.min().date()
maximum_date = valid_dates.max().date()
regions = sorted(dataframe["region"].dropna().astype(str).unique().tolist())
categories = sorted(dataframe["category"].dropna().astype(str).unique().tolist())
sub_categories = sorted(dataframe["sub_category"].dropna().astype(str).unique().tolist())
segments = sorted(dataframe["segment"].dropna().astype(str).unique().tolist())
states = sorted(dataframe["state"].dropna().astype(str).unique().tolist())

filter_defaults = {
    FILTER_KEYS["date_range"]: (minimum_date, maximum_date),
    FILTER_KEYS["regions"]: regions,
    FILTER_KEYS["categories"]: categories,
    FILTER_KEYS["sub_categories"]: sub_categories,
    FILTER_KEYS["segments"]: segments,
    FILTER_KEYS["states"]: states,
}
source_signature = (
    f"{get_source_name()}:{len(dataframe)}:"
    f"{pd.util.hash_pandas_object(dataframe, index=True).sum()}"
)
signature_key = "insightiq_eda_source_signature"
if st.session_state.get(signature_key) != source_signature:
    for key in FILTER_KEYS.values():
        st.session_state.pop(key, None)
    st.session_state[signature_key] = source_signature
for key, default in filter_defaults.items():
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("EDA filters")
    if st.button("Reset EDA filters", width="stretch"):
        for key, default in filter_defaults.items():
            st.session_state[key] = default

    selected_dates = st.date_input(
        "Order date range",
        min_value=minimum_date,
        max_value=maximum_date,
        key=FILTER_KEYS["date_range"],
    )
    selected_regions = st.multiselect(
        "Region",
        regions,
        key=FILTER_KEYS["regions"],
    )
    selected_categories = st.multiselect(
        "Category",
        categories,
        key=FILTER_KEYS["categories"],
    )
    selected_sub_categories = st.multiselect(
        "Sub-Category",
        sub_categories,
        key=FILTER_KEYS["sub_categories"],
    )
    selected_segments = st.multiselect(
        "Customer Segment",
        segments,
        key=FILTER_KEYS["segments"],
    )
    selected_states = st.multiselect(
        "State",
        states,
        key=FILTER_KEYS["states"],
    )

if isinstance(selected_dates, (tuple, list)):
    selected_start = selected_dates[0] if selected_dates else None
    selected_end = selected_dates[-1] if selected_dates else None
else:
    selected_start = selected_end = selected_dates

filtered_dataframe = filter_dataframe(
    dataframe,
    date_range=(selected_start, selected_end),
    regions=selected_regions,
    categories=selected_categories,
    sub_categories=selected_sub_categories,
    segments=selected_segments,
    states=selected_states,
)
st.caption(
    f"Showing {len(filtered_dataframe):,} of {len(dataframe):,} cleaned order-line records."
)

kpi_columns = st.columns(4)
kpi_columns[0].metric("Total Revenue", f"${calculate_total_sales(filtered_dataframe):,.2f}")
kpi_columns[1].metric("Total Profit", f"${calculate_total_profit(filtered_dataframe):,.2f}")
kpi_columns[2].metric("Total Orders", f"{calculate_total_orders(filtered_dataframe):,}")
kpi_columns[3].metric("Total Customers", f"{calculate_total_customers(filtered_dataframe):,}")

secondary_kpi_columns = st.columns(3)
secondary_kpi_columns[0].metric(
    "Average Order Value",
    f"${calculate_average_order_value(filtered_dataframe):,.2f}",
)
secondary_kpi_columns[1].metric(
    "Total Quantity Sold",
    f"{calculate_total_quantity(filtered_dataframe):,.0f}",
)
secondary_kpi_columns[2].metric(
    "Average Discount",
    f"{calculate_average_discount(filtered_dataframe):.1%}",
)

monthly_sales = monthly_sales_analysis(filtered_dataframe)
monthly_profit = monthly_profit_analysis(filtered_dataframe)
category_sales = category_sales_analysis(filtered_dataframe)
regional_sales = regional_sales_analysis(filtered_dataframe)
segment_sales = segment_sales_analysis(filtered_dataframe)
product_sales = product_sales_analysis(filtered_dataframe)
customer_sales = customer_sales_analysis(filtered_dataframe)

st.subheader("Sales and profit trends")
trend_columns = st.columns(2)
with trend_columns[0]:
    st.markdown("**Monthly Sales Trend**")
    if monthly_sales.empty:
        st.info("No monthly sales are available for the selected filters.")
    else:
        sales_figure = px.line(
            monthly_sales,
            x="month",
            y="sales",
            markers=True,
            labels={"month": "Month", "sales": "Revenue"},
            color_discrete_sequence=["#0f9d9a"],
        )
        sales_figure.update_layout(yaxis_tickprefix="$", hovermode="x unified")
        st.plotly_chart(sales_figure, width="stretch")
with trend_columns[1]:
    st.markdown("**Monthly Profit Trend**")
    if monthly_profit.empty:
        st.info("No monthly profit is available for the selected filters.")
    else:
        profit_figure = px.line(
            monthly_profit,
            x="month",
            y="profit",
            markers=True,
            labels={"month": "Month", "profit": "Profit"},
            color_discrete_sequence=["#102a43"],
        )
        profit_figure.update_layout(yaxis_tickprefix="$", hovermode="x unified")
        st.plotly_chart(profit_figure, width="stretch")

st.subheader("Sales breakdown")
breakdown_columns = st.columns(2)
with breakdown_columns[0]:
    st.markdown("**Category-wise Sales**")
    if category_sales.empty:
        st.info("No category sales are available for the selected filters.")
    else:
        category_figure = px.bar(
            category_sales,
            x="category",
            y="sales",
            labels={"category": "Category", "sales": "Revenue"},
            color_discrete_sequence=["#0f9d9a"],
        )
        category_figure.update_layout(yaxis_tickprefix="$")
        st.plotly_chart(category_figure, width="stretch")
with breakdown_columns[1]:
    st.markdown("**Region-wise Sales**")
    if regional_sales.empty:
        st.info("No regional sales are available for the selected filters.")
    else:
        region_figure = px.bar(
            regional_sales,
            x="region",
            y="sales",
            labels={"region": "Region", "sales": "Revenue"},
            color_discrete_sequence=["#102a43"],
        )
        region_figure.update_layout(yaxis_tickprefix="$")
        st.plotly_chart(region_figure, width="stretch")

st.subheader("Customers and products")
customer_product_columns = st.columns(2)
with customer_product_columns[0]:
    st.markdown("**Customer Segment Distribution**")
    if filtered_dataframe.empty:
        st.info("No customer segments are available for the selected filters.")
    else:
        segment_distribution = (
            filtered_dataframe.groupby("segment", as_index=False)["customer_id"]
            .nunique()
            .rename(columns={"customer_id": "customers"})
        )
        segment_figure = px.pie(
            segment_distribution,
            names="segment",
            values="customers",
            hole=0.35,
            color_discrete_sequence=["#102a43", "#0f9d9a", "#78c7c4", "#b8d9d8"],
        )
        st.plotly_chart(segment_figure, width="stretch")
with customer_product_columns[1]:
    st.markdown("**Top 10 Products by Revenue**")
    if product_sales.empty:
        st.info("No product sales are available for the selected filters.")
    else:
        top_products = product_sales.head(10).sort_values("sales", ascending=True)
        product_figure = px.bar(
            top_products,
            x="sales",
            y="product",
            orientation="h",
            labels={"sales": "Revenue", "product": "Product"},
            color_discrete_sequence=["#0f9d9a"],
        )
        product_figure.update_layout(xaxis_tickprefix="$")
        st.plotly_chart(product_figure, width="stretch")

st.subheader("Customer value and profitability")
value_columns = st.columns(2)
with value_columns[0]:
    st.markdown("**Top 10 Customers by Sales**")
    if customer_sales.empty:
        st.info("No customer sales are available for the selected filters.")
    else:
        top_customers = customer_sales.head(10).copy()
        top_customers["customer_label"] = top_customers["customer_name"].fillna(
            top_customers["customer_id"]
        )
        top_customers = top_customers.sort_values("sales", ascending=True)
        customer_figure = px.bar(
            top_customers,
            x="sales",
            y="customer_label",
            orientation="h",
            labels={"sales": "Revenue", "customer_label": "Customer"},
            color_discrete_sequence=["#102a43"],
        )
        customer_figure.update_layout(xaxis_tickprefix="$")
        st.plotly_chart(customer_figure, width="stretch")
with value_columns[1]:
    st.markdown("**Profit vs Sales**")
    if filtered_dataframe.empty:
        st.info("No sales and profit pairs are available for the selected filters.")
    else:
        scatter_figure = px.scatter(
            filtered_dataframe,
            x="sales",
            y="profit",
            color="category",
            hover_data=["order_id", "product_name"],
            labels={"sales": "Revenue", "profit": "Profit", "category": "Category"},
            opacity=0.65,
            color_discrete_sequence=["#102a43", "#0f9d9a", "#78c7c4"],
        )
        scatter_figure.update_layout(xaxis_tickprefix="$", yaxis_tickprefix="$")
        st.plotly_chart(scatter_figure, width="stretch")

st.subheader("Business insights")
if filtered_dataframe.empty:
    st.info("Select filters that include data to generate business insights.")
else:
    profit_by_category = profit_analysis(filtered_dataframe)
    best_category = category_sales.iloc[0] if not category_sales.empty else None
    best_region = regional_sales.iloc[0] if not regional_sales.empty else None
    most_profitable_category = (
        profit_by_category.sort_values("profit", ascending=False).iloc[0]
        if not profit_by_category.empty
        else None
    )
    top_product = product_sales.iloc[0] if not product_sales.empty else None
    top_customer = customer_sales.iloc[0] if not customer_sales.empty else None
    best_month = (
        monthly_sales.loc[monthly_sales["sales"].idxmax()]
        if not monthly_sales.empty
        else None
    )
    sales_growth = calculate_sales_growth(filtered_dataframe)
    latest_growth = sales_growth["sales_growth_pct"].dropna()

    insight_columns = st.columns(4)
    insight_columns[0].metric(
        "Best Performing Category",
        str(best_category["category"]) if best_category is not None else "N/A",
    )
    insight_columns[1].metric(
        "Highest Revenue Region",
        str(best_region["region"]) if best_region is not None else "N/A",
    )
    insight_columns[2].metric(
        "Most Profitable Category",
        (
            str(most_profitable_category["category"])
            if most_profitable_category is not None
            else "N/A"
        ),
    )
    insight_columns[3].metric(
        "Highest Selling Product",
        str(top_product["product"]) if top_product is not None else "N/A",
    )

    additional_insights = st.columns(3)
    if top_customer is not None:
        customer_label = top_customer["customer_name"]
        if pd.isna(customer_label):
            customer_label = top_customer["customer_id"]
        additional_insights[0].metric("Top Customer by Revenue", str(customer_label))
    else:
        additional_insights[0].metric("Top Customer by Revenue", "N/A")
    additional_insights[1].metric(
        "Best Sales Month",
        best_month["month"].strftime("%B %Y") if best_month is not None else "N/A",
    )
    if latest_growth.empty:
        additional_insights[2].metric("Latest Monthly Sales Growth", "N/A")
    else:
        additional_insights[2].metric(
            "Latest Monthly Sales Growth",
            f"{latest_growth.iloc[-1]:+.1f}%",
            help="Latest month-over-month revenue change in the filtered date range.",
        )

with st.expander("View filtered analysis tables"):
    table_columns = st.columns(2)
    with table_columns[0]:
        st.markdown("**Monthly sales**")
        st.dataframe(monthly_sales, width="stretch", hide_index=True)
        st.markdown("**Category sales and profit**")
        st.dataframe(category_sales, width="stretch", hide_index=True)
        st.markdown("**Regional sales and profit**")
        st.dataframe(regional_sales, width="stretch", hide_index=True)
        st.markdown("**Segment sales and profit**")
        st.dataframe(segment_sales, width="stretch", hide_index=True)
    with table_columns[1]:
        st.markdown("**Product sales**")
        st.dataframe(product_sales, width="stretch", hide_index=True)
        st.markdown("**Customer sales**")
        st.dataframe(customer_sales, width="stretch", hide_index=True)
        st.markdown("**Category profit analysis**")
        st.dataframe(profit_analysis(filtered_dataframe), width="stretch", hide_index=True)
