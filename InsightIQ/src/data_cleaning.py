"""Reusable data quality inspection, cleaning, and preprocessing utilities."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


_DATE_COLUMN_NAMES = {"orderdate", "shipdate"}
_NUMERIC_COLUMN_NAMES = {"sales", "profit", "quantity", "discount"}
_CATEGORY_CASE_COLUMN_NAMES = {
    "category",
    "subcategory",
    "region",
    "segment",
    "state",
    "city",
    "country",
    "shipmode",
}
_IDENTIFIER_COLUMN_NAMES = {
    "rowid",
    "orderid",
    "customerid",
    "productid",
    "postalcode",
    "zipcode",
    "zip",
}


def inspect_data(dataframe: pd.DataFrame) -> dict[str, Any]:
    """Summarize dimensions, data types, and inferred column groups."""
    _require_dataframe(dataframe)
    type_report = pd.DataFrame(
        {
            "column": [str(column) for column in dataframe.columns],
            "data_type": [str(dtype) for dtype in dataframe.dtypes],
        }
    )
    return {
        "rows": len(dataframe),
        "columns": len(dataframe.columns),
        "column_data_types": type_report,
        "numerical_columns": [
            str(column)
            for column, dtype in dataframe.dtypes.items()
            if pd.api.types.is_numeric_dtype(dtype)
        ],
        "categorical_columns": [
            str(column)
            for column, dtype in dataframe.dtypes.items()
            if _is_categorical_dtype(dtype)
        ],
    }


def detect_missing_values(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Count null and whitespace-only values in every column."""
    _require_dataframe(dataframe)
    missing_mask = dataframe.isna().copy()
    for column in dataframe.select_dtypes(include=["object", "string"]).columns:
        blank_values = dataframe[column].astype("string").str.strip().eq("").fillna(False)
        missing_mask[column] = missing_mask[column] | blank_values

    counts = missing_mask.sum()
    denominator = len(dataframe)
    return pd.DataFrame(
        {
            "column": [str(column) for column in dataframe.columns],
            "missing_count": counts.to_numpy(dtype=int),
            "missing_percentage": (
                counts.to_numpy(dtype=float) * 100.0 / denominator
                if denominator
                else np.zeros(len(dataframe.columns), dtype=float)
            ),
        }
    )


def detect_duplicates(dataframe: pd.DataFrame) -> int:
    """Return the number of exact duplicate rows after the first occurrence."""
    _require_dataframe(dataframe)
    return int(dataframe.duplicated(keep="first").sum())


def convert_data_types(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Convert recognized order/ship dates and sales measures without imputing."""
    _require_dataframe(dataframe)
    converted = dataframe.copy()
    for column in converted.columns:
        normalized_name = _normalize_column_name(column)
        if normalized_name in _DATE_COLUMN_NAMES:
            converted[column] = pd.to_datetime(
                converted[column],
                errors="coerce",
                format="mixed",
            )
        elif normalized_name in _NUMERIC_COLUMN_NAMES:
            numeric_values = pd.to_numeric(converted[column], errors="coerce")
            converted[column] = numeric_values.replace([np.inf, -np.inf], np.nan)
    return converted


def detect_outliers(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Summarize IQR outliers for numeric measures; no observations are removed."""
    _require_dataframe(dataframe)
    rows = []
    for column, dtype in dataframe.dtypes.items():
        if not pd.api.types.is_numeric_dtype(dtype):
            continue
        if _normalize_column_name(column) in _IDENTIFIER_COLUMN_NAMES:
            continue

        values = pd.to_numeric(dataframe[column], errors="coerce").to_numpy(dtype=float)
        finite_values = values[np.isfinite(values)]
        if finite_values.size == 0:
            rows.append(
                {
                    "column": str(column),
                    "valid_values": 0,
                    "lower_bound": np.nan,
                    "upper_bound": np.nan,
                    "outlier_count": 0,
                    "outlier_percentage": 0.0,
                }
            )
            continue

        first_quartile, third_quartile = np.percentile(finite_values, [25, 75])
        interquartile_range = third_quartile - first_quartile
        lower_bound = first_quartile - 1.5 * interquartile_range
        upper_bound = third_quartile + 1.5 * interquartile_range
        outlier_count = int(
            ((finite_values < lower_bound) | (finite_values > upper_bound)).sum()
        )
        rows.append(
            {
                "column": str(column),
                "valid_values": int(finite_values.size),
                "lower_bound": float(lower_bound),
                "upper_bound": float(upper_bound),
                "outlier_count": outlier_count,
                "outlier_percentage": float(outlier_count * 100.0 / finite_values.size),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "column",
            "valid_values",
            "lower_bound",
            "upper_bound",
            "outlier_count",
            "outlier_percentage",
        ],
    )


def clean_data(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean a copy of the input and return it with an auditable quality report.

    Exact duplicate rows are removed before conversions. Invalid date and numeric
    values become missing, categorical blanks become ``Unknown``, and IQR
    outliers remain in the returned data.
    """
    _require_dataframe(dataframe)
    original = dataframe.copy()
    duplicate_count = detect_duplicates(original)
    unique_rows = original.drop_duplicates(keep="first").copy()

    converted = convert_data_types(unique_rows)
    invalid_dates = _count_invalid_conversions(unique_rows, converted, _DATE_COLUMN_NAMES)
    invalid_numerics = _count_invalid_conversions(
        unique_rows,
        converted,
        _NUMERIC_COLUMN_NAMES,
    )

    cleaned, standardized_counts = _standardize_categorical_values(converted)
    cleaning_details = {
        "duplicate_records_detected": duplicate_count,
        "duplicate_records_removed": duplicate_count,
        "invalid_date_values": invalid_dates,
        "invalid_numerical_values": invalid_numerics,
        "categorical_variants_collapsed": standardized_counts,
        "categorical_missing_strategy": "Fill blank or missing text with 'Unknown'.",
        "date_and_numeric_missing_strategy": (
            "Keep as missing; do not infer dates or financial/quantity values."
        ),
    }
    report = generate_quality_report(original, cleaned, cleaning_details)
    return cleaned, report


def generate_quality_report(
    original_dataframe: pd.DataFrame,
    cleaned_dataframe: pd.DataFrame | None = None,
    cleaning_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build before/after quality tables and transformation summaries."""
    _require_dataframe(original_dataframe)
    if cleaned_dataframe is None:
        cleaned_dataframe = original_dataframe
    _require_dataframe(cleaned_dataframe)
    details = cleaning_details or {}

    original_inspection = inspect_data(original_dataframe)
    cleaned_inspection = inspect_data(cleaned_dataframe)
    missing_before = detect_missing_values(original_dataframe)
    missing_after = detect_missing_values(cleaned_dataframe)
    missing_comparison = missing_before[
        ["column", "missing_count", "missing_percentage"]
    ].merge(
        missing_after[["column", "missing_count", "missing_percentage"]],
        on="column",
        how="outer",
        suffixes=("_before", "_after"),
    )

    return {
        "original_rows": original_inspection["rows"],
        "cleaned_rows": cleaned_inspection["rows"],
        "total_columns": cleaned_inspection["columns"],
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "missing_values_before_total": int(missing_before["missing_count"].sum()),
        "missing_values_after_total": int(missing_after["missing_count"].sum()),
        "missing_comparison": missing_comparison,
        "duplicate_records_detected": details.get(
            "duplicate_records_detected",
            detect_duplicates(original_dataframe),
        ),
        "duplicate_records_removed": details.get("duplicate_records_removed", 0),
        "duplicate_records_after": detect_duplicates(cleaned_dataframe),
        "invalid_date_values": details.get("invalid_date_values", {}),
        "invalid_numerical_values": details.get("invalid_numerical_values", {}),
        "categorical_variants_collapsed": details.get(
            "categorical_variants_collapsed",
            {},
        ),
        "categorical_missing_strategy": details.get("categorical_missing_strategy", ""),
        "date_and_numeric_missing_strategy": details.get(
            "date_and_numeric_missing_strategy",
            "",
        ),
        "data_types_before": original_inspection["column_data_types"],
        "data_types_after": cleaned_inspection["column_data_types"],
        "outlier_summary": detect_outliers(cleaned_dataframe),
    }


def _standardize_categorical_values(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    cleaned = dataframe.copy()
    standardized_counts: dict[str, int] = {}
    for column, dtype in cleaned.dtypes.items():
        if not _is_categorical_dtype(dtype):
            continue

        values = (
            cleaned[column]
            .astype("string")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )
        values = values.mask(values.eq(""), pd.NA)
        if _normalize_column_name(column) in _CATEGORY_CASE_COLUMN_NAMES:
            values = values.str.title()

        original_unique_count = int(values.nunique(dropna=True))
        standardized_counts[str(column)] = max(
            int(cleaned[column].nunique(dropna=True)) - original_unique_count,
            0,
        )
        cleaned[column] = values.fillna("Unknown")
    return cleaned, standardized_counts


def _count_invalid_conversions(
    source: pd.DataFrame,
    converted: pd.DataFrame,
    column_names: set[str],
) -> dict[str, int]:
    invalid_counts: dict[str, int] = {}
    for column in source.columns:
        if _normalize_column_name(column) not in column_names:
            continue
        original_values = source[column]
        original_missing = original_values.isna()
        if pd.api.types.is_object_dtype(original_values.dtype) or pd.api.types.is_string_dtype(
            original_values.dtype
        ):
            original_missing = original_missing | (
                original_values.astype("string").str.strip().eq("").fillna(False)
            )
        invalid_mask = ~original_missing & converted[column].isna()
        invalid_count = int(invalid_mask.sum())
        if invalid_count:
            invalid_counts[str(column)] = invalid_count
    return invalid_counts


def _is_categorical_dtype(dtype: Any) -> bool:
    return (
        pd.api.types.is_object_dtype(dtype)
        or pd.api.types.is_string_dtype(dtype)
        or pd.api.types.is_bool_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
    )


def _normalize_column_name(column: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(column).casefold())


def _require_dataframe(dataframe: pd.DataFrame) -> None:
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
