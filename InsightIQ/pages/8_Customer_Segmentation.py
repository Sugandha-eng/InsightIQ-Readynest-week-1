import pandas as pd
import plotly.express as px
import streamlit as st

from src.dashboard_state import get_active_dataframe, get_filtered_dataframe, get_source_name
from src.data_cleaning import convert_data_types
from src.segmentation import (
    SEGMENT_ORDER,
    SegmentationDataError,
    calculate_rfm,
    filter_transactions,
    summarize_segments,
)


FILTER_KEYS = {
    "segments": "insightiq_rfm_segments",
    "regions": "insightiq_rfm_regions",
    "states": "insightiq_rfm_states",
    "categories": "insightiq_rfm_categories",
}
SEGMENT_COLORS = {
    "Champions": "#0f9d9a",
    "Loyal Customers": "#102a43",
    "Potential Loyalists": "#3c7895",
    "New Customers": "#78c7c4",
    "At Risk": "#e9a23b",
    "Hibernating Customers": "#9aa9b6",
}

st.title("Customer Segmentation")
st.caption("RFM segmentation respects the selected dataset and global sidebar filters.")

active_dataframe = get_active_dataframe()
global_dataframe = get_filtered_dataframe()
if active_dataframe is None or global_dataframe is None:
    st.info("Select a dataset in the sidebar before opening customer segmentation.")
    st.stop()

dataframe = convert_data_types(active_dataframe)
global_dataframe = convert_data_types(global_dataframe)
try:
    full_rfm = calculate_rfm(dataframe)
except SegmentationDataError as error:
    st.error(str(error))
    st.stop()

reference_date = full_rfm.attrs.get("reference_date")
if pd.isna(reference_date):
    st.error("There are no valid customer transactions available for RFM analysis.")
    st.stop()

filter_dimensions = {
    "region": "Region",
    "state": "State",
    "category": "Category",
}
dimension_options = {
    column: sorted(dataframe[column].dropna().astype(str).unique().tolist())
    for column in filter_dimensions
    if column in dataframe.columns
}
filter_defaults = {
    FILTER_KEYS["segments"]: list(SEGMENT_ORDER),
}
for column, key in (
    ("region", FILTER_KEYS["regions"]),
    ("state", FILTER_KEYS["states"]),
    ("category", FILTER_KEYS["categories"]),
):
    if column in dimension_options:
        filter_defaults[key] = dimension_options[column]
source_signature = (
    f"{get_source_name()}:{len(dataframe)}:"
    f"{pd.util.hash_pandas_object(dataframe, index=True).sum()}"
)
signature_key = "insightiq_rfm_source_signature"
if st.session_state.get(signature_key) != source_signature:
    for key in FILTER_KEYS.values():
        st.session_state.pop(key, None)
    st.session_state[signature_key] = source_signature
for key, default in filter_defaults.items():
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("Segmentation filters")
    if st.button("Reset segmentation filters", width="stretch"):
        for key, default in filter_defaults.items():
            st.session_state[key] = default

    selected_segments = st.multiselect(
        "Customer segment",
        SEGMENT_ORDER,
        key=FILTER_KEYS["segments"],
    )
    selected_regions = (
        st.multiselect(
            "Region",
            dimension_options["region"],
            key=FILTER_KEYS["regions"],
        )
        if "region" in dimension_options
        else None
    )
    selected_states = (
        st.multiselect(
            "State",
            dimension_options["state"],
            key=FILTER_KEYS["states"],
        )
        if "state" in dimension_options
        else None
    )
    selected_categories = (
        st.multiselect(
            "Category",
            dimension_options["category"],
            key=FILTER_KEYS["categories"],
        )
        if "category" in dimension_options
        else None
    )

filtered_transactions = filter_transactions(
    global_dataframe,
    regions=selected_regions,
    states=selected_states,
    categories=selected_categories,
)
filtered_rfm = calculate_rfm(
    filtered_transactions,
    reference_date=reference_date,
)
filtered_rfm = filtered_rfm.loc[
    filtered_rfm["segment"].isin(selected_segments)
].copy()
summary = summarize_segments(filtered_rfm)

st.caption(
    f"Reference date: {reference_date:%B %d, %Y} "
    "(one day after the latest valid order date in the full cleaned dataset). "
    f"Showing {len(filtered_rfm):,} of {len(full_rfm):,} customers."
)
if full_rfm.attrs.get("duplicate_rows_removed", 0):
    st.caption(
        f"Excluded {full_rfm.attrs['duplicate_rows_removed']:,} exact duplicate "
        "transaction row(s) before RFM aggregation."
    )
if full_rfm.attrs.get("excluded_rows", 0):
    st.caption(
        f"Excluded {full_rfm.attrs['excluded_rows']:,} transaction row(s) missing "
        "a required customer ID, order ID, usable order date, or finite sales amount."
    )
if full_rfm.attrs.get("excluded_customers", 0):
    st.caption(
        f"Excluded {full_rfm.attrs['excluded_customers']:,} customer(s) with no usable "
        "transactions."
    )

total_customers = int(len(filtered_rfm))
total_revenue = float(filtered_rfm["monetary"].sum()) if total_customers else 0.0
average_spending = (
    float(filtered_rfm["monetary"].mean()) if total_customers else 0.0
)
active_segments = int(summary["customers"].gt(0).sum())

kpi_columns = st.columns(4)
kpi_columns[0].metric("Total Customers", f"{total_customers:,}")
kpi_columns[1].metric("Active Segments", f"{active_segments:,}")
kpi_columns[2].metric("Revenue in Selection", f"${total_revenue:,.2f}")
kpi_columns[3].metric("Average Customer Spending", f"${average_spending:,.2f}")

with st.expander("RFM scoring and segment methodology"):
    st.markdown(
        """
        - **Reference date:** one day after the latest valid order date in the full
          cleaned dataset; filters do not move this reference date.
        - **Recency:** elapsed days from a customer's latest order to the reference
          date. **Frequency:** distinct order IDs, not order-line count.
          **Monetary:** sum of valid sales lines.
        - **Scores:** scikit-learn `QuantileTransformer` assigns empirical 1–5
          quantile scores. Higher recency scores mean fewer days since purchase;
          higher frequency and monetary scores mean more orders and revenue.
          Tied values share a score; a constant measure receives neutral score 3.
        - **Rule priority:** Champions (R>=4,F>=4,M>=4); Loyal Customers
          (R>=3,F>=4,M>=3); Potential Loyalists (R>=4,F>=2,M>=2); New Customers
          (one order and R>=3); At Risk (R<=2 and (F>=3 or M>=4)); all remaining
          valid profiles are Hibernating Customers.
        - Exact duplicate transaction rows are removed before aggregation. Multiple
          distinct line items for the same order remain in monetary value while
          counting as one order. Rows missing a required RFM field are excluded.
        """
    )

st.subheader("Segment summary")
summary_display = summary.rename(
    columns={
        "customers": "Customers",
        "revenue": "Revenue",
        "average_spending": "Average spending",
        "average_frequency": "Average frequency",
        "average_recency": "Average recency (days)",
        "customer_percentage": "Customer share (%)",
        "revenue_contribution_pct": "Revenue contribution (%)",
    }
)
st.dataframe(summary_display, width="stretch", hide_index=True)

chart_columns = st.columns(2)
with chart_columns[0]:
    st.markdown("**RFM score distribution**")
    if filtered_rfm.empty:
        st.info("No customers match the selected filters.")
    else:
        rfm_distribution = (
            filtered_rfm[["R_score", "F_score", "M_score"]]
            .melt(var_name="RFM metric", value_name="Score")
            .groupby(["RFM metric", "Score"], as_index=False)
            .size()
            .rename(columns={"size": "Customers"})
        )
        rfm_figure = px.bar(
            rfm_distribution,
            x="Score",
            y="Customers",
            color="RFM metric",
            barmode="group",
            category_orders={"Score": [1, 2, 3, 4, 5]},
            color_discrete_sequence=["#102a43", "#0f9d9a", "#78c7c4"],
        )
        st.plotly_chart(rfm_figure, width="stretch")
with chart_columns[1]:
    st.markdown("**Customer segment distribution**")
    segment_distribution = summary.loc[summary["customers"].gt(0)]
    if segment_distribution.empty:
        st.info("No customers match the selected filters.")
    else:
        segment_figure = px.pie(
            segment_distribution,
            names="segment",
            values="customers",
            hole=0.38,
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
        )
        st.plotly_chart(segment_figure, width="stretch")

revenue_columns = st.columns(2)
with revenue_columns[0]:
    st.markdown("**Revenue by segment**")
    revenue_figure = px.bar(
        summary,
        x="segment",
        y="revenue",
        color="segment",
        color_discrete_map=SEGMENT_COLORS,
        labels={"segment": "Customer segment", "revenue": "Revenue"},
    )
    revenue_figure.update_layout(yaxis_tickprefix="$", showlegend=False)
    st.plotly_chart(revenue_figure, width="stretch")
with revenue_columns[1]:
    st.markdown("**Recency vs Monetary**")
    if filtered_rfm.empty:
        st.info("No customers match the selected filters.")
    else:
        recency_figure = px.scatter(
            filtered_rfm,
            x="recency",
            y="monetary",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            hover_data=["customer_id", "frequency", "RFM_Score"],
            labels={
                "recency": "Recency (days)",
                "monetary": "Monetary revenue",
                "segment": "Segment",
            },
            opacity=0.75,
        )
        recency_figure.update_layout(yaxis_tickprefix="$")
        st.plotly_chart(recency_figure, width="stretch")

st.markdown("**Frequency vs Monetary**")
if filtered_rfm.empty:
    st.info("No customers match the selected filters.")
else:
    frequency_figure = px.scatter(
        filtered_rfm,
        x="frequency",
        y="monetary",
        color="segment",
        color_discrete_map=SEGMENT_COLORS,
        hover_data=["customer_id", "recency", "RFM_Score"],
        labels={
            "frequency": "Unique orders",
            "monetary": "Monetary revenue",
            "segment": "Segment",
        },
        opacity=0.75,
    )
    frequency_figure.update_layout(yaxis_tickprefix="$")
    st.plotly_chart(frequency_figure, width="stretch")

st.subheader("Customer RFM records")
detail_columns = [
    "customer_id",
    "recency",
    "frequency",
    "monetary",
    "R_score",
    "F_score",
    "M_score",
    "RFM_Score",
    "segment",
    "reference_date",
]
detail_columns.extend(
    column for column in ("region", "state", "category") if column in filtered_rfm.columns
)
customer_table = filtered_rfm[detail_columns].sort_values(
    "monetary",
    ascending=False,
    kind="stable",
)
customer_table.attrs = {}
st.dataframe(customer_table, width="stretch", hide_index=True)

st.subheader("Export segmentation data")
export_columns = st.columns(3)
with export_columns[0]:
    st.download_button(
        "Download complete RFM analysis",
        data=full_rfm.to_csv(index=False).encode("utf-8"),
        file_name="customer_rfm_analysis.csv",
        mime="text/csv",
    )
with export_columns[1]:
    st.download_button(
        "Download segment summary",
        data=summary.to_csv(index=False).encode("utf-8"),
        file_name="customer_segment_summary.csv",
        mime="text/csv",
    )
with export_columns[2]:
    st.download_button(
        "Download filtered customer records",
        data=customer_table.to_csv(index=False).encode("utf-8"),
        file_name="filtered_customer_rfm.csv",
        mime="text/csv",
    )
