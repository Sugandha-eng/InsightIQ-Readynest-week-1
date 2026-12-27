from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.analysis import filter_dataframe
from src.data_loader import apply_column_mapping, detect_column_mapping, load_csv
from src.forecasting import (
    ForecastingDataError,
    aggregate_monthly_sales,
    chronological_train_test_split,
    detect_seasonality,
    evaluate_forecast,
    forecast_sales,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_SUPERSTORE_PATH = PROJECT_ROOT / "data" / "raw" / "Sample - Superstore.csv"
CLEANED_SUPERSTORE_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_superstore.csv"


def _monthly_transactions(values, start="2020-01-01"):
    return pd.DataFrame(
        {
            "Order Date": pd.date_range(start, periods=len(values), freq="MS"),
            "Sales": values,
        }
    )


def test_monthly_aggregation_fills_missing_months_with_zero_and_ignores_invalid_rows():
    dataframe = pd.DataFrame(
        {
            "Order Date": ["2020-01-02", "2020-01-20", "2020-03-08", "invalid", "2020-03-15"],
            "Sales": [10.0, 5.0, 12.0, 99.0, np.inf],
        }
    )

    monthly = aggregate_monthly_sales(dataframe)

    assert monthly["month"].dt.strftime("%Y-%m").tolist() == [
        "2020-01",
        "2020-02",
        "2020-03",
    ]
    assert monthly["sales"].tolist() == [15.0, 0.0, 12.0]
    assert dataframe.shape[0] == 5


def test_monthly_aggregation_accepts_canonical_columns_and_empty_data():
    canonical = pd.DataFrame(
        {"order_date": ["2021-01-01", "2021-02-01"], "sales": [3.0, 4.0]}
    )

    assert aggregate_monthly_sales(canonical)["sales"].tolist() == [3.0, 4.0]
    assert aggregate_monthly_sales(pd.DataFrame()).empty


def test_chronological_split_orders_months_and_keeps_final_months_for_test():
    monthly = pd.DataFrame(
        {
            "month": pd.date_range("2020-01-01", periods=10, freq="MS")[::-1],
            "sales": list(range(10)),
        }
    )

    train, test = chronological_train_test_split(monthly, test_months=2)

    assert train["month"].max() < test["month"].min()
    assert test["month"].dt.strftime("%Y-%m").tolist() == ["2020-09", "2020-10"]
    assert train["sales"].tolist() == list(range(9, 1, -1))


def test_evaluation_metrics_ignore_zero_actuals_for_mape_safely():
    metrics = evaluate_forecast([0.0, 100.0], [25.0, 120.0])
    all_zero_metrics = evaluate_forecast([0.0, 0.0], [1.0, 2.0])

    assert metrics["MAE"] == pytest.approx(22.5)
    assert metrics["RMSE"] == pytest.approx(np.sqrt((25.0**2 + 20.0**2) / 2))
    assert metrics["MAPE"] == pytest.approx(20.0)
    assert np.isnan(all_zero_metrics["MAPE"])
    assert np.isfinite(all_zero_metrics["RMSE"])


def test_forecast_compares_models_and_produces_selected_horizon():
    values = [
        110 + month * 2 + 15 * np.sin(2 * np.pi * month / 12)
        for month in range(36)
    ]
    result = forecast_sales(_monthly_transactions(values), horizon=6)

    assert result.train_size + result.test_size == 36
    assert result.validation_predictions["month"].min() > result.historical_sales.iloc[
        result.train_size - 1
    ]["month"]
    assert set(result.model_comparison["model"]) == {
        "Naive baseline",
        "3-month moving average",
        "Exponential smoothing",
    }
    assert result.selected_model == result.model_comparison.iloc[0]["model"]
    assert result.model_comparison["RMSE"].iloc[0] == pytest.approx(
        result.model_comparison["RMSE"].min()
    )
    assert len(result.future_forecast) == 6
    assert result.future_forecast["month"].iloc[0] == pd.Timestamp("2023-01-01")
    assert np.isfinite(result.future_forecast["predicted_sales"]).all()
    assert result.future_forecast["predicted_sales"].ge(0).all()


def test_forecast_zero_sales_handles_undefined_mape():
    result = forecast_sales(_monthly_transactions([0.0] * 12), horizon=3)

    assert result.future_forecast["predicted_sales"].tolist() == [0.0, 0.0, 0.0]
    assert result.model_comparison["MAPE"].isna().all()


def test_forecast_rejects_insufficient_history_and_invalid_horizon():
    with pytest.raises(ForecastingDataError, match="At least 6 consecutive"):
        forecast_sales(_monthly_transactions([1, 2, 3, 4, 5]))

    with pytest.raises(ForecastingDataError, match="3, 6, or 12"):
        forecast_sales(_monthly_transactions([1, 2, 3, 4, 5, 6]), horizon=4)


def test_seasonality_is_reported_only_after_two_years_of_history():
    values = [
        100 + month + 30 * np.sin(2 * np.pi * month / 12)
        for month in range(36)
    ]
    result = forecast_sales(_monthly_transactions(values), horizon=3)
    short_result = detect_seasonality(
        aggregate_monthly_sales(_monthly_transactions(values[:18]))
    )

    assert result.seasonality["detected"]
    assert result.seasonality["strength"] >= 0.1
    assert not short_result["detected"]
    assert "24 consecutive months" in short_result["reason"]


def test_actual_superstore_forecast_and_filtered_data():
    if not CLEANED_SUPERSTORE_PATH.is_file() or not RAW_SUPERSTORE_PATH.is_file():
        pytest.skip("The local Kaggle Superstore dataset is not present.")

    raw = load_csv(RAW_SUPERSTORE_PATH)
    mapping = detect_column_mapping(list(raw.columns))
    dataframe = apply_column_mapping(raw, mapping)
    east = filter_dataframe(dataframe, regions=["East"])

    result = forecast_sales(load_csv(CLEANED_SUPERSTORE_PATH), horizon=3)
    east_result = forecast_sales(east, horizon=3)

    assert len(result.historical_sales) == 48
    assert result.selected_model == "Exponential smoothing"
    assert result.seasonality["detected"]
    assert result.train_size == 38
    assert result.test_size == 10
    assert np.isfinite(result.model_comparison[["MAE", "RMSE"]].to_numpy()).all()
    assert result.historical_sales["sales"].sum() == pytest.approx(2297200.8603)
    assert result.future_forecast["month"].tolist() == list(
        pd.date_range("2018-01-01", periods=3, freq="MS")
    )
    assert len(east_result.historical_sales) == 48
    assert east_result.historical_sales["sales"].sum() < result.historical_sales["sales"].sum()


def test_forecasting_page_renders_and_recalculates_selected_duration():
    app = (
        AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
        .run()
        .switch_page("pages/5_Forecasting.py")
        .run()
    )

    assert not app.exception
    assert "Sales Forecasting" in {title.value for title in app.title}
    assert len(app.get("plotly_chart")) == 3
    assert len(app.get("download_button")) == 1
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Selected model"] == "Exponential smoothing"
    assert metrics["Expected forecast revenue"] == "$163,126.38"

    horizon_selector = next(
        selector for selector in app.selectbox if selector.label == "Forecast duration"
    )
    horizon_selector.set_value(6)
    app.run()

    assert not app.exception
    updated_metrics = {metric.label: metric.value for metric in app.metric}
    assert updated_metrics["Expected forecast revenue"] == "$354,437.71"
    assert len(app.get("download_button")) == 1
