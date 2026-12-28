"""Reusable business metrics, grouped analyses, and EDA filtering."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd


_COLUMN_ALIASES = {
    "order_date": {"orderdate", "dateoforder", "transactiondate"},
    "order_id": {"orderid"},
    "ship_date": {"shipdate"},
    "sales": {"sales", "revenue", "totalsales", "salesamount"},
    "profit": {"profit", "netprofit"},
    "quantity": {"quantity", "qty", "units"},
    "discount": {"discount", "discountpercent", "discountpercentage"},
    "category": {"category", "productcategory"},
    "sub_category": {"subcategory", "productsubcategory"},
    "region": {"region", "salesregion"},
    "segment": {"segment", "customersegment"},
    "customer_id": {"customerid", "clientid", "customernumber"},
    "customer_name": {"customername", "clientname"},
    "state": {"state", "province", "territory"},
    "product_name": {"productname", "product"},
}


class AnalysisDataError(ValueError):
    """Raised when an analysis needs a field the dataset does not contain."""


def calculate_total_sales(dataframe: pd.DataFrame) -> float:
    """Return revenue summed over the selected rows."""
    sales_column = _required_column(dataframe, "sales")
    if sales_column is None:
        return 0.0
    return float(_numeric_values(dataframe[sales_column]).sum())


def calculate_total_profit(dataframe: pd.DataFrame) -> float:
    """Return profit summed over the selected rows."""
    _require_dataframe(dataframe)
    profit_column = _resolve_column(dataframe, "profit")
    if profit_column is None:
        return 0.0
    return float(_numeric_values(dataframe[profit_column]).sum())


def calculate_total_orders(dataframe: pd.DataFrame) -> int:
    """Count distinct order IDs, falling back to row count when no ID is supplied."""
    _require_dataframe(dataframe)
    if dataframe.empty:
        return 0
    order_id_column = _resolve_column(dataframe, "order_id")
    if order_id_column is None:
        return int(len(dataframe))
    return int(dataframe[order_id_column].nunique(dropna=True))


def calculate_total_customers(dataframe: pd.DataFrame) -> int:
    """Count distinct customer IDs, or names when IDs are unavailable."""
    _require_dataframe(dataframe)
    if dataframe.empty:
        return 0
    customer_column = _resolve_column(dataframe, "customer_id")
    if customer_column is None:
        customer_column = _resolve_column(dataframe, "customer_name")
    if customer_column is None:
        raise AnalysisDataError("Customer analytics require a customer ID or customer name column.")
    return int(dataframe[customer_column].nunique(dropna=True))


def calculate_average_order_value(dataframe: pd.DataFrame) -> float:
    """Return revenue divided by the number of orders."""
    order_count = calculate_total_orders(dataframe)
    return calculate_total_sales(dataframe) / order_count if order_count else 0.0


def calculate_total_quantity(dataframe: pd.DataFrame) -> float:
    """Return the sum of the quantity measure."""
    _require_dataframe(dataframe)
    quantity_column = _resolve_column(dataframe, "quantity")
    if quantity_column is None:
        return 0.0
    return float(_numeric_values(dataframe[quantity_column]).sum())


def calculate_average_discount(dataframe: pd.DataFrame) -> float:
    """Return the mean discount as a fraction (for example, 0.2 is 20%)."""
    _require_dataframe(dataframe)
    discount_column = _resolve_column(dataframe, "discount")
    if discount_column is None:
        return 0.0
    values = _numeric_values(dataframe[discount_column]).dropna()
    return float(values.mean()) if not values.empty else 0.0


def monthly_sales_analysis(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sales by calendar month, omitting rows with invalid dates."""
    return _monthly_analysis(dataframe, "sales")


def monthly_profit_analysis(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Aggregate profit by calendar month, omitting rows with invalid dates."""
    return _monthly_analysis(dataframe, "profit")


def category_sales_analysis(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sales and available profit by product category."""
    return _dimension_sales_analysis(dataframe, "category", "category")


def regional_sales_analysis(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sales and available profit by region."""
    return _dimension_sales_analysis(dataframe, "region", "region")


def segment_sales_analysis(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sales and available profit by customer segment."""
    return _dimension_sales_analysis(dataframe, "segment", "segment")


def product_sales_analysis(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sales and available profit by product name."""
    return _dimension_sales_analysis(dataframe, "product_name", "product")


def customer_sales_analysis(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sales and profit by customer, preferring customer IDs."""
    _require_dataframe(dataframe)
    if dataframe.empty:
        return pd.DataFrame(
            columns=["customer_id", "customer_name", "sales", "profit"]
        )
    sales_column = _required_column(dataframe, "sales")
    customer_id_column = _resolve_column(dataframe, "customer_id")
    customer_name_column = _resolve_column(dataframe, "customer_name")
    if customer_id_column is None and customer_name_column is None:
        if dataframe.empty:
            return pd.DataFrame(
                columns=["customer_id", "customer_name", "sales", "profit"]
            )
        raise AnalysisDataError(
            "Customer sales analysis requires a customer ID or customer name column."
        )

    working = pd.DataFrame(index=dataframe.index)
    if customer_id_column is not None:
        working["customer_id"] = dataframe[customer_id_column].astype("string").fillna("Unknown")
    else:
        working["customer_id"] = pd.Series(pd.NA, index=dataframe.index, dtype="string")
    if customer_name_column is not None:
        working["customer_name"] = (
            dataframe[customer_name_column].astype("string").fillna("Unknown")
        )
    else:
        working["customer_name"] = working["customer_id"]
    working["sales"] = _numeric_values(dataframe[sales_column])

    profit_column = _resolve_column(dataframe, "profit")
    if profit_column is not None:
        working["profit"] = _numeric_values(dataframe[profit_column])

    grouping_column = "customer_id" if customer_id_column is not None else "customer_name"
    aggregations: dict[str, Any] = {"sales": "sum"}
    if "profit" in working:
        aggregations["profit"] = "sum"
    if grouping_column == "customer_id" and "customer_name" in working:
        aggregations["customer_name"] = "first"

    result = (
        working.groupby(grouping_column, dropna=False, as_index=False)
        .agg(aggregations)
        .sort_values("sales", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    if "customer_id" not in result.columns:
        result["customer_id"] = pd.NA
    if "customer_name" not in result.columns:
        result["customer_name"] = result["customer_id"]
    result_columns = ["customer_id", "customer_name", "sales"]
    if "profit" in result.columns:
        result_columns.append("profit")
    return result[result_columns]


def profit_analysis(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Summarize sales, profit, and profit margin by category."""
    result = category_sales_analysis(dataframe)
    if "profit" not in result.columns:
        if result.empty:
            result["profit"] = pd.Series(dtype="float64")
            result["profit_margin_pct"] = pd.Series(dtype="float64")
            return result
        raise AnalysisDataError("Profit analysis requires a profit column.")
    result["profit_margin_pct"] = np.where(
        result["sales"].ne(0),
        result["profit"] / result["sales"] * 100.0,
        np.nan,
    )
    return result


def calculate_sales_growth(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return monthly sales and month-over-month growth percentage."""
    monthly = monthly_sales_analysis(dataframe)
    if monthly.empty:
        monthly["sales_growth_pct"] = pd.Series(dtype="float64")
        return monthly

    monthly = monthly.set_index("month").asfreq("MS", fill_value=0)
    monthly["sales_growth_pct"] = monthly["sales"].pct_change(fill_method=None) * 100.0
    monthly["sales_growth_pct"] = monthly["sales_growth_pct"].replace(
        [np.inf, -np.inf],
        np.nan,
    )
    return monthly.reset_index()


def filter_dataframe(
    dataframe: pd.DataFrame,
    *,
    date_range: tuple[Any, Any] | None = None,
    regions: Iterable[str] | None = None,
    categories: Iterable[str] | None = None,
    sub_categories: Iterable[str] | None = None,
    segments: Iterable[str] | None = None,
    states: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Return a filtered copy using inclusive dates and optional category sets.

    Passing ``None`` leaves a dimension unfiltered. Passing an empty iterable
    selects no rows for that dimension.
    """
    _require_dataframe(dataframe)
    filtered = dataframe.copy()

    if date_range is not None:
        date_column = _required_column(filtered, "order_date")
        if date_column is None:
            return filtered
        dates = pd.to_datetime(filtered[date_column], errors="coerce", format="mixed")
        start, end = date_range
        mask = dates.notna()
        if start is not None:
            mask &= dates.dt.date >= pd.Timestamp(start).date()
        if end is not None:
            mask &= dates.dt.date <= pd.Timestamp(end).date()
        filtered = filtered.loc[mask]

    dimension_filters = (
        ("region", regions),
        ("category", categories),
        ("sub_category", sub_categories),
        ("segment", segments),
        ("state", states),
    )
    for dimension, selected_values in dimension_filters:
        if selected_values is None:
            continue
        column = _required_column(filtered, dimension)
        if column is None:
            continue
        selected_list = [str(item) for item in selected_values]
        if pd.api.types.is_string_dtype(filtered[column].dtype) or pd.api.types.is_object_dtype(
            filtered[column].dtype
        ):
            filtered = filtered.loc[filtered[column].isin(selected_list)]
        else:
            filtered = filtered.loc[filtered[column].astype("string").isin(selected_list)]
    return filtered.copy()


def _monthly_analysis(dataframe: pd.DataFrame, measure: str) -> pd.DataFrame:
    _require_dataframe(dataframe)
    date_column = _resolve_column(dataframe, "order_date")
    measure_column = _resolve_column(dataframe, measure)
    if date_column is None or measure_column is None:
        return pd.DataFrame(
            {
                "month": pd.Series(dtype="datetime64[ns]"),
                measure: pd.Series(dtype="float64"),
            }
        )
    dates = pd.to_datetime(dataframe[date_column], errors="coerce", format="mixed")
    values = _numeric_values(dataframe[measure_column])
    valid = dates.notna() & values.notna()
    if not valid.any():
        return pd.DataFrame(
            {
                "month": pd.Series(dtype="datetime64[ns]"),
                measure: pd.Series(dtype="float64"),
            }
        )

    monthly = pd.DataFrame(
        {
            "month": dates.loc[valid].dt.to_period("M").dt.to_timestamp(),
            measure: values.loc[valid].to_numpy(),
        }
    )
    return (
        monthly.groupby("month", as_index=False)[measure]
        .sum()
        .sort_values("month")
        .reset_index(drop=True)
    )


def _dimension_sales_analysis(
    dataframe: pd.DataFrame,
    dimension: str,
    result_dimension: str,
) -> pd.DataFrame:
    _require_dataframe(dataframe)
    dimension_column = _required_column(dataframe, dimension)
    sales_column = _required_column(dataframe, "sales")
    profit_column = _resolve_column(dataframe, "profit")
    if dimension_column is None or sales_column is None:
        columns = [result_dimension, "sales"]
        if profit_column is not None:
            columns.append("profit")
        return pd.DataFrame(columns=columns)
    working = pd.DataFrame(
        {
            result_dimension: (
                dataframe[dimension_column].astype("string").fillna("Unknown")
            ),
            "sales": _numeric_values(dataframe[sales_column]),
        }
    )
    aggregations: dict[str, str] = {"sales": "sum"}
    if profit_column is not None:
        working["profit"] = _numeric_values(dataframe[profit_column])
        aggregations["profit"] = "sum"

    if working.empty:
        return pd.DataFrame(columns=[result_dimension, *aggregations])
    return (
        working.groupby(result_dimension, dropna=False, as_index=False)
        .agg(aggregations)
        .sort_values("sales", ascending=False, kind="stable")
        .reset_index(drop=True)
    )


def _required_column(dataframe: pd.DataFrame, field: str) -> Any | None:
    _require_dataframe(dataframe)
    column = _resolve_column(dataframe, field)
    if column is None:
        if dataframe.empty:
            return None
        raise AnalysisDataError(
            f"Analysis requires a column for '{field}'. Available columns: "
            + ", ".join(map(str, dataframe.columns))
        )
    return column


def _resolve_column(dataframe: pd.DataFrame, field: str) -> Any | None:
    aliases = _COLUMN_ALIASES.get(field, {field})
    normalized_aliases = {_normalize_name(alias) for alias in aliases}
    for column in dataframe.columns:
        if _normalize_name(column) in normalized_aliases:
            return column
    return None


def _numeric_values(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.replace([np.inf, -np.inf], np.nan)


def _normalize_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _require_dataframe(dataframe: pd.DataFrame) -> None:
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
