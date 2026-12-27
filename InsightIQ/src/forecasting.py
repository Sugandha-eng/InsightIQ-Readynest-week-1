"""Monthly sales aggregation, chronological model validation, and forecasting."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose


FORECAST_HORIZONS = (3, 6, 12)
MINIMUM_HISTORY_MONTHS = 6
MOVING_AVERAGE_WINDOW = 3
MODEL_COLUMNS = {
    "Naive baseline": "naive_baseline",
    "3-month moving average": "moving_average",
    "Exponential smoothing": "exponential_smoothing",
}
_FIELD_ALIASES = {
    "order_date": {"orderdate", "dateoforder", "transactiondate"},
    "sales": {"sales", "revenue", "totalsales", "salesamount"},
}


class ForecastingDataError(ValueError):
    """Raised when a dataset cannot support monthly sales forecasting."""


@dataclass(frozen=True)
class ForecastResult:
    """Forecast output, validation predictions, and historical diagnostics."""

    historical_sales: pd.DataFrame
    validation_predictions: pd.DataFrame
    model_comparison: pd.DataFrame
    future_forecast: pd.DataFrame
    selected_model: str
    train_size: int
    test_size: int
    seasonality: dict[str, Any]
    historical_trend: dict[str, Any]


def aggregate_monthly_sales(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Sum finite sales by month and fill unobserved intervening months with zero.

    A month without transaction rows between the first and last valid order
    month is treated as zero sales. Rows with an invalid date or sales amount
    are excluded; the input dataframe is never modified.
    """
    _require_dataframe(dataframe)
    if dataframe.empty:
        return _empty_monthly()

    date_column = _resolve_column(dataframe, "order_date")
    sales_column = _resolve_column(dataframe, "sales")
    missing_columns = [
        label
        for label, column in (("Order Date", date_column), ("Sales", sales_column))
        if column is None
    ]
    if missing_columns:
        raise ForecastingDataError(
            "Forecasting requires " + " and ".join(missing_columns) + "."
        )

    dates = pd.to_datetime(dataframe[date_column], errors="coerce", format="mixed")
    sales = pd.to_numeric(dataframe[sales_column], errors="coerce").replace(
        [np.inf, -np.inf],
        np.nan,
    )
    valid = dates.notna() & sales.notna()
    if not valid.any():
        return _empty_monthly()

    monthly_values = pd.DataFrame(
        {
            "month": dates.loc[valid].dt.to_period("M").dt.to_timestamp(),
            "sales": sales.loc[valid].to_numpy(dtype=float),
        }
    )
    monthly = monthly_values.groupby("month")["sales"].sum().sort_index()
    complete_months = pd.date_range(monthly.index.min(), monthly.index.max(), freq="MS")
    return (
        monthly.reindex(complete_months, fill_value=0.0)
        .rename_axis("month")
        .reset_index()
        .astype({"sales": "float64"})
    )


def detect_seasonality(monthly_sales: pd.DataFrame) -> dict[str, Any]:
    """Estimate annual seasonal strength when at least two years are present.

    Seasonal decomposition is considered supported only when at least 24
    consecutive monthly observations exist and the estimated strength is at
    least 0.1. The additive seasonal model is used because sales may include
    zero values.
    """
    series = _validated_monthly_values(monthly_sales, minimum=1)
    if len(series) < 24:
        return {
            "detected": False,
            "strength": np.nan,
            "period_months": 12,
            "reason": "At least 24 consecutive months are needed to assess annual seasonality.",
        }

    if np.isclose(float(series.var(ddof=0)), 0.0):
        return {
            "detected": False,
            "strength": 0.0,
            "period_months": 12,
            "reason": "Sales are constant; no seasonal variation was detected.",
        }

    try:
        decomposition = seasonal_decompose(
            series,
            model="additive",
            period=12,
        )
    except (ValueError, ZeroDivisionError, np.linalg.LinAlgError) as error:
        return {
            "detected": False,
            "strength": np.nan,
            "period_months": 12,
            "reason": f"Seasonality could not be estimated: {error}",
        }

    remainder = decomposition.resid.dropna().to_numpy(dtype=float)
    seasonal_component = decomposition.seasonal.loc[decomposition.resid.dropna().index]
    residual_variance = float(np.var(remainder, ddof=0))
    combined_variance = float(
        np.var((seasonal_component + decomposition.resid.dropna()).to_numpy(), ddof=0)
    )
    strength = (
        max(0.0, 1.0 - residual_variance / combined_variance)
        if combined_variance > 0
        else 0.0
    )
    detected = bool(np.isfinite(strength) and strength >= 0.1)
    return {
        "detected": detected,
        "strength": strength,
        "period_months": 12,
        "reason": (
            "Annual seasonality is supported by the historical series."
            if detected
            else "No strong annual seasonal pattern was detected."
        ),
    }


def historical_sales_analysis(monthly_sales: pd.DataFrame) -> dict[str, Any]:
    """Describe linear trend and comparable-period revenue growth."""
    series = _validated_monthly_values(monthly_sales, minimum=1)
    x_values = np.arange(len(series), dtype=float).reshape(-1, 1)
    slope = float(LinearRegression().fit(x_values, series.to_numpy()).coef_[0])
    scale = max(abs(float(series.mean())), 1.0)
    threshold = scale * 0.001
    trend = "Increasing" if slope > threshold else "Decreasing" if slope < -threshold else "Stable"

    if len(series) >= 24:
        prior_period = float(series.iloc[-24:-12].mean())
        recent_period = float(series.iloc[-12:].mean())
    else:
        prior_period = float(series.iloc[0])
        recent_period = float(series.iloc[-1])
    growth = (
        (recent_period / prior_period - 1.0) * 100.0
        if not np.isclose(prior_period, 0.0)
        else np.nan
    )
    return {
        "trend": trend,
        "monthly_slope": slope,
        "comparison_growth_pct": float(growth),
        "comparison_description": (
            "latest 12-month average versus prior 12-month average"
            if len(series) >= 24
            else "last observed month versus first observed month"
        ),
    }


def chronological_train_test_split(
    monthly_sales: pd.DataFrame,
    test_months: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ordered monthly observations without shuffling.

    By default, the final 20% (capped at 12 months and at least one month) is
    held out for validation. At least six monthly observations are required.
    """
    _require_monthly_columns(monthly_sales)
    monthly = monthly_sales.sort_values("month", kind="stable").reset_index(drop=True)
    if len(monthly) < MINIMUM_HISTORY_MONTHS:
        raise ForecastingDataError(
            f"At least {MINIMUM_HISTORY_MONTHS} consecutive monthly observations "
            "are required for chronological model validation."
        )

    if test_months is None:
        test_size = min(12, max(1, int(np.ceil(len(monthly) * 0.2))))
    else:
        if isinstance(test_months, bool) or not isinstance(test_months, (int, np.integer)):
            raise ForecastingDataError("The validation period must be a positive whole number of months.")
        test_size = int(test_months)
    if test_size < 1 or len(monthly) - test_size < 4:
        raise ForecastingDataError(
            "The chronological split must leave at least four training months and one test month."
        )

    train = monthly.iloc[:-test_size].copy().reset_index(drop=True)
    test = monthly.iloc[-test_size:].copy().reset_index(drop=True)
    return train, test


def evaluate_forecast(actual: Any, predicted: Any) -> dict[str, float]:
    """Calculate MAE, RMSE, and zero-safe MAPE.

    MAPE excludes observations whose actual value is zero. If all actuals are
    zero, MAPE is NaN (undefined) while MAE and RMSE remain valid.
    """
    actual_values = np.asarray(actual, dtype=float).reshape(-1)
    predicted_values = np.asarray(predicted, dtype=float).reshape(-1)
    if actual_values.size == 0:
        raise ForecastingDataError("At least one actual/predicted pair is required for evaluation.")
    if actual_values.shape != predicted_values.shape:
        raise ForecastingDataError("Actual and predicted values must have matching lengths.")
    if not np.isfinite(actual_values).all() or not np.isfinite(predicted_values).all():
        raise ForecastingDataError("Evaluation values must be finite numbers.")

    nonzero_actuals = ~np.isclose(actual_values, 0.0)
    mape = (
        float(
            np.mean(
                np.abs(
                    (actual_values[nonzero_actuals] - predicted_values[nonzero_actuals])
                    / actual_values[nonzero_actuals]
                )
            )
            * 100.0
        )
        if nonzero_actuals.any()
        else np.nan
    )
    return {
        "MAE": float(mean_absolute_error(actual_values, predicted_values)),
        "RMSE": float(np.sqrt(mean_squared_error(actual_values, predicted_values))),
        "MAPE": mape,
    }


def forecast_sales(dataframe: pd.DataFrame, horizon: int = 3) -> ForecastResult:
    """Compare baseline, moving-average, and ETS models, then forecast ahead.

    The model with the lowest chronological validation RMSE is refit on the
    complete monthly history. Forecast horizons are limited to 3, 6, or 12
    months, matching the dashboard controls.
    """
    if isinstance(horizon, bool) or horizon not in FORECAST_HORIZONS:
        raise ForecastingDataError(
            "Forecast horizon must be one of 3, 6, or 12 months."
        )

    historical = aggregate_monthly_sales(dataframe)
    train, test = chronological_train_test_split(historical)
    train_values = train["sales"].to_numpy(dtype=float)
    test_size = len(test)

    validation_predictions = pd.DataFrame(
        {
            "month": test["month"].to_numpy(),
            "actual": test["sales"].to_numpy(dtype=float),
            MODEL_COLUMNS["Naive baseline"]: _naive_forecast(train_values, test_size),
            MODEL_COLUMNS["3-month moving average"]: _moving_average_forecast(
                train_values,
                test_size,
            ),
            MODEL_COLUMNS["Exponential smoothing"]: _exponential_smoothing_forecast(
                train_values,
                test_size,
            ),
        }
    )
    comparison_rows = []
    for model_name, column in MODEL_COLUMNS.items():
        comparison_rows.append(
            {
                "model": model_name,
                **evaluate_forecast(
                    validation_predictions["actual"],
                    validation_predictions[column],
                ),
            }
        )
    comparison = pd.DataFrame(comparison_rows)
    model_order = {name: index for index, name in enumerate(MODEL_COLUMNS)}
    comparison["_order"] = comparison["model"].map(model_order)
    comparison = comparison.sort_values(
        ["RMSE", "MAE", "_order"],
        na_position="last",
        kind="stable",
    ).drop(columns="_order").reset_index(drop=True)
    selected_model = str(comparison.iloc[0]["model"])

    history_values = historical["sales"].to_numpy(dtype=float)
    future_values = _predict_model(
        selected_model,
        history_values,
        int(horizon),
    )
    future_months = pd.date_range(
        historical["month"].iloc[-1] + pd.offsets.MonthBegin(1),
        periods=int(horizon),
        freq="MS",
    )
    future_forecast = pd.DataFrame(
        {
            "month": future_months,
            "predicted_sales": future_values,
        }
    )

    return ForecastResult(
        historical_sales=historical,
        validation_predictions=validation_predictions,
        model_comparison=comparison,
        future_forecast=future_forecast,
        selected_model=selected_model,
        train_size=len(train),
        test_size=len(test),
        seasonality=detect_seasonality(historical),
        historical_trend=historical_sales_analysis(historical),
    )


def historical_sales_figure(result: ForecastResult) -> go.Figure:
    """Return a Plotly chart of the monthly historical sales series."""
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=result.historical_sales["month"],
            y=result.historical_sales["sales"],
            mode="lines+markers",
            name="Historical sales",
            line={"color": "#0f9d9a", "width": 3},
        )
    )
    return _style_figure(figure, "Historical monthly sales")


def validation_figure(result: ForecastResult) -> go.Figure:
    """Compare held-out actuals with the selected model's prediction."""
    prediction_column = MODEL_COLUMNS[result.selected_model]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=result.validation_predictions["month"],
            y=result.validation_predictions["actual"],
            mode="lines+markers",
            name="Actual",
            line={"color": "#102a43", "width": 3},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=result.validation_predictions["month"],
            y=result.validation_predictions[prediction_column],
            mode="lines+markers",
            name=f"Predicted · {result.selected_model}",
            line={"color": "#0f9d9a", "width": 3, "dash": "dash"},
        )
    )
    return _style_figure(figure, "Validation: actual vs predicted sales")


def future_forecast_figure(result: ForecastResult) -> go.Figure:
    """Plot recent historical values together with the selected future forecast."""
    recent_history = result.historical_sales.tail(18)
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=recent_history["month"],
            y=recent_history["sales"],
            mode="lines+markers",
            name="Historical sales",
            line={"color": "#102a43", "width": 3},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=result.future_forecast["month"],
            y=result.future_forecast["predicted_sales"],
            mode="lines+markers",
            name="Forecast",
            line={"color": "#0f9d9a", "width": 3, "dash": "dash"},
        )
    )
    return _style_figure(figure, "Projected monthly sales")


def _predict_model(model_name: str, values: np.ndarray, periods: int) -> np.ndarray:
    if model_name == "Naive baseline":
        return _naive_forecast(values, periods)
    if model_name == "3-month moving average":
        return _moving_average_forecast(values, periods)
    if model_name == "Exponential smoothing":
        return _exponential_smoothing_forecast(values, periods)
    raise ForecastingDataError(f"Unknown forecast model: {model_name}.")


def _naive_forecast(values: np.ndarray, periods: int) -> np.ndarray:
    return np.full(periods, float(values[-1]), dtype=float)


def _moving_average_forecast(
    values: np.ndarray,
    periods: int,
    window: int = MOVING_AVERAGE_WINDOW,
) -> np.ndarray:
    history = [float(value) for value in values]
    predictions = []
    for _ in range(periods):
        prediction = float(np.mean(history[-window:]))
        predictions.append(prediction)
        history.append(prediction)
    return np.asarray(predictions, dtype=float)


def _exponential_smoothing_forecast(values: np.ndarray, periods: int) -> np.ndarray:
    observations = np.asarray(values, dtype=float)
    seasonality = detect_seasonality(
        pd.DataFrame(
            {
                "month": pd.date_range("2000-01-01", periods=len(observations), freq="MS"),
                "sales": observations,
            }
        )
    )
    use_seasonality = bool(seasonality["detected"]) and len(observations) >= 24
    trend = "add" if len(observations) >= 6 and not np.isclose(observations.var(), 0.0) else None
    fit_errors = (ValueError, ZeroDivisionError, np.linalg.LinAlgError, FloatingPointError)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ExponentialSmoothing(
                observations,
                trend=trend,
                seasonal="add" if use_seasonality else None,
                seasonal_periods=12 if use_seasonality else None,
                initialization_method="estimated",
            )
            fitted = model.fit(optimized=True)
            forecast = np.asarray(fitted.forecast(periods), dtype=float)
    except fit_errors:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fallback = ExponentialSmoothing(
                    observations,
                    initialization_method="estimated",
                ).fit(optimized=True)
                forecast = np.asarray(fallback.forecast(periods), dtype=float)
        except fit_errors as fallback_error:
            raise ForecastingDataError(
                "Exponential smoothing could not be fit to this sales history."
            ) from fallback_error

    if forecast.size != periods or not np.isfinite(forecast).all():
        raise ForecastingDataError(
            "Exponential smoothing produced non-finite forecast values."
        )
    return forecast


def _validated_monthly_values(
    monthly_sales: pd.DataFrame,
    *,
    minimum: int,
) -> pd.Series:
    _require_monthly_columns(monthly_sales)
    ordered = monthly_sales.sort_values("month", kind="stable")
    values = pd.to_numeric(ordered["sales"], errors="coerce").replace(
        [np.inf, -np.inf],
        np.nan,
    )
    if values.isna().any():
        raise ForecastingDataError("Monthly sales values must be finite numbers.")
    if len(values) < minimum:
        raise ForecastingDataError("There are not enough monthly sales values for this analysis.")
    return pd.Series(values.to_numpy(dtype=float), index=pd.DatetimeIndex(ordered["month"]))


def _require_monthly_columns(monthly_sales: pd.DataFrame) -> None:
    _require_dataframe(monthly_sales)
    missing = {"month", "sales"} - set(monthly_sales.columns)
    if missing:
        raise ForecastingDataError(
            "Monthly sales input must contain 'month' and 'sales' columns."
        )


def _resolve_column(dataframe: pd.DataFrame, field: str):
    aliases = {_normalize_name(value) for value in _FIELD_ALIASES[field]}
    return next(
        (
            column
            for column in dataframe.columns
            if _normalize_name(column) in aliases
        ),
        None,
    )


def _normalize_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _empty_monthly() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "month": pd.Series(dtype="datetime64[ns]"),
            "sales": pd.Series(dtype="float64"),
        }
    )


def _style_figure(figure: go.Figure, title: str) -> go.Figure:
    figure.update_layout(
        title=title,
        xaxis_title="Month",
        yaxis_title="Sales",
        yaxis_tickprefix="$",
        hovermode="x unified",
        template="plotly_white",
        margin={"l": 12, "r": 12, "t": 48, "b": 12},
        legend_title_text="",
    )
    return figure


def _require_dataframe(dataframe: pd.DataFrame) -> None:
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
