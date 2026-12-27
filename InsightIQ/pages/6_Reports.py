"""Filtered business reporting, exports, and database-backed report history."""

from __future__ import annotations

import hashlib
import json

import plotly.express as px
import streamlit as st

from src.dashboard_state import get_filtered_dataframe, get_source_name, get_source_type
from src.data_cleaning import clean_data
from src.database import (
    DatabaseIntegrationError,
    get_dataset,
    list_analysis_summaries,
    list_dataset_uploads,
    save_analysis_summary,
)
from src.reporting import build_pdf_report, build_report_context, build_summary_csv


def _currency_display(value):
    return f"${value:,.2f}" if value is not None else "Unavailable"


@st.cache_data(show_spinner="Preparing filtered report...")
def _cached_report_context(dataframe, source_name, source_type, horizon):
    return build_report_context(
        dataframe,
        source_name=source_name,
        source_type=source_type,
        forecast_horizon=horizon,
    )


@st.cache_data(show_spinner=False)
def _cached_cleaned_dataframe(dataframe):
    return clean_data(dataframe)[0]


@st.cache_data(show_spinner=False)
def _cached_pdf_report(dataframe, source_name, source_type, horizon):
    context = _cached_report_context(dataframe, source_name, source_type, horizon)
    return build_pdf_report(context)


st.title("Reports")
dataframe = get_filtered_dataframe()
if dataframe is None:
    st.info("Select a dataset in the sidebar to prepare a report.")
    st.stop()

source_name = get_source_name()
source_type = get_source_type()
st.caption(
    f"Report scope: **{source_name}** · Source type: **{source_type}** · "
    "All report content and exports reflect the current global filters."
)

horizon = st.selectbox(
    "Forecast summary horizon",
    options=(3, 6, 12),
    format_func=lambda value: f"Next {value} months",
    key="insightiq_report_forecast_horizon",
)
context = _cached_report_context(
    dataframe,
    source_name,
    source_type,
    horizon,
)

st.subheader("Sales and revenue summary")
metrics = context["metrics"]
cards = st.columns(4)
cards[0].metric("Filtered rows", f"{metrics['filtered_rows']:,}")
cards[1].metric("Revenue", f"${metrics['total_revenue']:,.2f}")
cards[2].metric("Profit", _currency_display(metrics["total_profit"]))
cards[3].metric(
    "Orders",
    f"{metrics['total_orders']:,}"
    if metrics["total_orders"] is not None
    else "Unavailable",
)
cards = st.columns(4)
cards[0].metric(
    "Customers",
    f"{metrics['total_customers']:,}"
    if metrics["total_customers"] is not None
    else "Unavailable",
)
cards[1].metric("Average order value", _currency_display(metrics["average_order_value"]))
cards[2].metric(
    "Quantity sold",
    f"{metrics['total_quantity']:,.0f}"
    if metrics["total_quantity"] is not None
    else "Unavailable",
)
cards[3].metric(
    "Average discount",
    f"{metrics['average_discount']:.2%}"
    if metrics["average_discount"] is not None
    else "Unavailable",
)

if context["insights"]:
    st.subheader("Business insights")
    for insight in context["insights"]:
        st.markdown(f"- {insight}")

with st.expander("Performance details", expanded=True):
    monthly, category, regional, segments = st.tabs(
        ["Monthly sales", "Category", "Region", "Customer segments"]
    )
    with monthly:
        st.dataframe(context["monthly_sales"], width="stretch", hide_index=True)
    with category:
        performance = context["category_performance"]
        if not performance.empty:
            st.dataframe(performance, width="stretch", hide_index=True)
            st.plotly_chart(
                px.bar(
                    performance,
                    x="category",
                    y="sales",
                    color_discrete_sequence=["#0F9D9A"],
                    title="Revenue by category",
                ),
                width="stretch",
            )
        else:
            st.info("Category performance is unavailable for this dataset.")
    with regional:
        performance = context["regional_performance"]
        if not performance.empty:
            st.dataframe(performance, width="stretch", hide_index=True)
            st.plotly_chart(
                px.bar(
                    performance,
                    x="region",
                    y="sales",
                    color_discrete_sequence=["#0F9D9A"],
                    title="Revenue by region",
                ),
                width="stretch",
            )
        else:
            st.info("Regional performance is unavailable for this dataset.")
    with segments:
        if not context["segment_summary"].empty:
            st.dataframe(
                context["segment_summary"],
                width="stretch",
                hide_index=True,
            )
        elif context["segmentation_error"]:
            st.info(f"Customer segmentation is unavailable: {context['segmentation_error']}")
        else:
            st.info("Customer segmentation is unavailable for this dataset.")

st.subheader("Forecasting summary")
forecast = context["forecast"]
if forecast is None:
    st.info(f"Forecasting is unavailable for the current selection: {context['forecast_error']}")
else:
    forecast_cards = st.columns(3)
    forecast_cards[0].metric("Selected model", forecast.selected_model)
    forecast_cards[1].metric(
        f"Expected next {horizon} months",
        f"${forecast.future_forecast['predicted_sales'].sum():,.2f}",
    )
    forecast_cards[2].metric("Historical trend", forecast.historical_trend["trend"])
    st.dataframe(forecast.future_forecast, width="stretch", hide_index=True)

st.subheader("Download reports")
cleaned_dataframe = _cached_cleaned_dataframe(dataframe)
customer_csv = (
    context["rfm_customers"].to_csv(index=False).encode("utf-8")
    if not context["rfm_customers"].empty
    else b""
)
download_columns = st.columns(2)
download_columns[0].download_button(
    "Download cleaned CSV",
    data=cleaned_dataframe.to_csv(index=False).encode("utf-8"),
    file_name="insightiq_cleaned_filtered.csv",
    mime="text/csv",
    width="stretch",
)
download_columns[1].download_button(
    "Download filtered sales CSV",
    data=dataframe.to_csv(index=False).encode("utf-8"),
    file_name="insightiq_filtered_sales.csv",
    mime="text/csv",
    width="stretch",
)
download_columns = st.columns(2)
download_columns[0].download_button(
    "Download customer segmentation CSV",
    data=customer_csv,
    file_name="insightiq_customer_segmentation.csv",
    mime="text/csv",
    disabled=not bool(customer_csv),
    width="stretch",
)
download_columns[1].download_button(
    "Download summary report CSV",
    data=build_summary_csv(context),
    file_name="insightiq_summary_report.csv",
    mime="text/csv",
    width="stretch",
)
if forecast is not None:
    st.download_button(
        "Download forecast CSV",
        data=forecast.future_forecast.to_csv(index=False).encode("utf-8"),
        file_name=f"insightiq_{horizon}_month_forecast.csv",
        mime="text/csv",
    )
try:
    pdf_report = _cached_pdf_report(dataframe, source_name, source_type, horizon)
except (ValueError, OSError, TypeError) as error:
    st.error(f"Could not generate the PDF report: {error}")
else:
    st.download_button(
        "Download PDF report",
        data=pdf_report,
        file_name="insightiq_business_intelligence_report.pdf",
        mime="application/pdf",
    )

st.subheader("Saved analysis and dataset history")
dataset_id = st.session_state.get("insightiq_dataset_id")
filter_state = st.session_state.get("insightiq_global_filters", {})
filter_hash = hashlib.sha256(
    json.dumps(filter_state, default=str, sort_keys=True).encode("utf-8")
).hexdigest()

if dataset_id is None:
    st.info("The selected dataset is not currently saved in the local database.")
else:
    try:
        metadata = get_dataset(dataset_id)
        if metadata:
            st.caption(
                f"Saved dataset ID {metadata['id']} · {metadata['row_count']:,} rows · "
                f"{metadata['column_count']:,} columns"
            )

        if st.button("Save current analysis summary", key="insightiq_save_report_summary"):
            saved_summary_id = save_analysis_summary(
                dataset_id,
                "filtered_sales_report",
                {
                    "metrics": metrics,
                    "insights": context["insights"],
                    "forecast": (
                        {
                            "selected_model": forecast.selected_model,
                            "horizon_months": horizon,
                            "predicted_sales": forecast.future_forecast.to_dict(
                                orient="records"
                            ),
                            "historical_trend": forecast.historical_trend,
                        }
                        if forecast is not None
                        else None
                    ),
                },
                filter_hash=filter_hash,
            )
            st.success(f"Analysis summary saved (record {saved_summary_id}).")

        history, summaries = st.tabs(["Import history", "Saved summaries"])
        with history:
            uploads = list_dataset_uploads(dataset_id, limit=20)
            if uploads:
                st.dataframe(uploads, width="stretch", hide_index=True)
            else:
                st.info("No dataset import history is available.")
        with summaries:
            saved_summaries = list_analysis_summaries(dataset_id)
            if saved_summaries:
                st.dataframe(
                    [
                        {
                            "summary_type": item["summary_type"],
                            "updated_at": item["updated_at"],
                            "filter_hash": item["filter_hash"][:12],
                        }
                        for item in saved_summaries
                    ],
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("No saved analysis summaries yet.")
    except DatabaseIntegrationError as error:
        st.error(f"Database reporting is unavailable: {error}")
