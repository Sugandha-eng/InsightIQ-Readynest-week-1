import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard_state import get_filtered_dataframe, get_source_name
from src.data_cleaning import convert_data_types
from src.forecasting import (
    FORECAST_HORIZONS,
    ForecastingDataError,
    forecast_sales,
    future_forecast_figure,
    historical_sales_figure,
    validation_figure,
)


st.title("Sales Forecasting")
st.caption(
    "Chronological validation compares a naive baseline, a trailing moving "
    "average, and Statsmodels exponential smoothing."
)

dataframe = get_filtered_dataframe()
if dataframe is None:
    st.info("Select a dataset in the sidebar to forecast sales.")
    st.stop()
dataframe = convert_data_types(dataframe)
st.caption(
    f"Source: **{get_source_name()}** · {len(dataframe):,} records after shared "
    "date, region, category, sub-category, and customer-segment filters."
)

with st.sidebar:
    horizon = st.selectbox(
        "Forecast duration",
        FORECAST_HORIZONS,
        format_func=lambda months: f"Next {months} months",
        key="insightiq_forecast_horizon",
    )

try:
    result = forecast_sales(dataframe, horizon=int(horizon))
except ForecastingDataError as error:
    st.warning(str(error))
    st.info(
        "Select a dataset with valid Order Date and Sales fields, and at least "
        "six consecutive months of usable observations."
    )
    st.stop()

future = result.future_forecast
expected_revenue = float(future["predicted_sales"].sum())
average_future_sales = float(future["predicted_sales"].mean())
recent_average = float(result.historical_sales["sales"].tail(3).mean())
predicted_growth = (
    (average_future_sales / recent_average - 1.0) * 100.0
    if not np.isclose(recent_average, 0.0)
    else np.nan
)
best_period = future.loc[future["predicted_sales"].idxmax()]
selected_metrics = result.model_comparison.set_index("model").loc[result.selected_model]

kpis = st.columns(4)
kpis[0].metric("Expected forecast revenue", f"${expected_revenue:,.2f}")
kpis[1].metric(
    "Predicted growth vs recent 3-month average",
    f"{predicted_growth:+.1f}%" if np.isfinite(predicted_growth) else "N/A",
)
kpis[2].metric("Selected model", result.selected_model)
kpis[3].metric(
    "Validation RMSE",
    f"${selected_metrics['RMSE']:,.2f}",
)

st.subheader("Historical sales")
st.plotly_chart(historical_sales_figure(result), width="stretch")
st.caption(
    f"Historical trend: **{result.historical_trend['trend']}** · "
    f"Growth ({result.historical_trend['comparison_description']}): "
    f"{result.historical_trend['comparison_growth_pct']:+.1f}%"
    if np.isfinite(result.historical_trend["comparison_growth_pct"])
    else (
        f"Historical trend: **{result.historical_trend['trend']}** · "
        f"Growth ({result.historical_trend['comparison_description']}) is "
        "undefined because its starting sales value is zero."
    )
)

st.subheader("Chronological model validation")
st.caption(
    f"Trained on the first {result.train_size:,} months and evaluated on the "
    f"final {result.test_size:,} months; observations were not shuffled. "
    "The selected model minimizes validation RMSE."
)
st.plotly_chart(validation_figure(result), width="stretch")

comparison_display = result.model_comparison.copy()
for metric in ("MAE", "RMSE"):
    comparison_display[metric] = comparison_display[metric].map(
        lambda value: f"${value:,.2f}"
    )
comparison_display["MAPE"] = comparison_display["MAPE"].map(
    lambda value: f"{value:.2f}%" if np.isfinite(value) else "N/A (all actuals are zero)"
)
st.markdown("**Model comparison on held-out months**")
st.dataframe(comparison_display, width="stretch", hide_index=True)
st.caption(
    "MAPE excludes zero-valued actual months; when every validation actual is "
    "zero, MAPE is undefined and displayed as N/A."
)

st.subheader(f"Next {horizon} months forecast")
st.plotly_chart(future_forecast_figure(result), width="stretch")
forecast_display = future.rename(
    columns={"month": "Month", "predicted_sales": "Forecast sales"}
)
st.dataframe(
    forecast_display.assign(
        **{"Forecast sales": forecast_display["Forecast sales"].map(lambda value: f"${value:,.2f}")}
    ),
    width="stretch",
    hide_index=True,
)

st.subheader("Forecast interpretation")
interpretation = st.columns(3)
interpretation[0].metric(
    "Best performing forecast period",
    best_period["month"].strftime("%B %Y"),
    f"${best_period['predicted_sales']:,.2f} predicted revenue",
)
interpretation[1].metric(
    "Annual seasonality",
    "Detected" if result.seasonality["detected"] else "Not detected",
    f"Strength {result.seasonality['strength']:.2f}"
    if np.isfinite(result.seasonality["strength"])
    else result.seasonality["reason"],
)
interpretation[2].metric(
    "Historical monthly trend",
    result.historical_trend["trend"],
    f"${result.historical_trend['monthly_slope']:,.2f} per month (linear fit)",
)
st.caption(result.seasonality["reason"])
st.write(
    f"The **{result.selected_model}** model was selected using the lowest "
    f"chronological validation RMSE. The forecast totals **${expected_revenue:,.2f}** "
    f"over the selected horizon. Predicted average monthly sales are "
    f"{predicted_growth:+.1f}% versus the previous three-month average."
    if np.isfinite(predicted_growth)
    else (
        f"The **{result.selected_model}** model was selected using the lowest "
        f"chronological validation RMSE. The forecast totals "
        f"**${expected_revenue:,.2f}** over the selected horizon. Growth versus "
        "the previous three-month average is unavailable because that average is zero."
    )
)

st.download_button(
    "Download forecast CSV",
    data=future.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8"),
    file_name=f"insightiq_sales_forecast_{horizon}_months.csv",
    mime="text/csv",
)
