from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_cleaning import (
    clean_data,
    convert_data_types,
    detect_duplicates,
    detect_missing_values,
    detect_outliers,
    inspect_data,
)
from src.data_loader import load_csv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUPERSTORE_PATH = PROJECT_ROOT / "data" / "raw" / "Sample - Superstore.csv"


def test_detect_missing_values_counts_nulls_and_blank_text():
    dataframe = pd.DataFrame(
        {
            "Region": [" East ", None, "  "],
            "Sales": [10.0, np.nan, 20.0],
        }
    )

    missing = detect_missing_values(dataframe).set_index("column")

    assert missing.loc["Region", "missing_count"] == 2
    assert missing.loc["Region", "missing_percentage"] == pytest.approx(200 / 3)
    assert missing.loc["Sales", "missing_count"] == 1


def test_detect_and_remove_exact_duplicate_records_only():
    dataframe = pd.DataFrame(
        {
            "Order Date": ["1/2/2024", "1/2/2024", "01/02/2024"],
            "Sales": ["10", "10", "10"],
            "Region": ["East", "East", "east"],
        }
    )

    cleaned, report = clean_data(dataframe)

    assert detect_duplicates(dataframe) == 1
    assert report["duplicate_records_detected"] == 1
    assert report["duplicate_records_removed"] == 1
    assert len(cleaned) == 2


def test_convert_data_types_parses_dates_and_numeric_sales_fields():
    dataframe = pd.DataFrame(
        {
            "Order Date": ["1/2/2024"],
            "Ship Date": ["1/5/2024"],
            "Sales": ["12.50"],
            "Profit": ["-2.25"],
            "Quantity": ["3"],
            "Discount": ["0.2"],
        }
    )

    converted = convert_data_types(dataframe)

    assert pd.api.types.is_datetime64_any_dtype(converted["Order Date"])
    assert pd.api.types.is_datetime64_any_dtype(converted["Ship Date"])
    assert converted.loc[0, "Sales"] == pytest.approx(12.5)
    assert converted.loc[0, "Profit"] == pytest.approx(-2.25)
    assert converted.loc[0, "Quantity"] == 3
    assert converted.loc[0, "Discount"] == pytest.approx(0.2)


def test_clean_data_handles_empty_dataset():
    dataframe = pd.DataFrame(columns=["Order Date", "Sales", "Region"])

    cleaned, report = clean_data(dataframe)

    assert cleaned.empty
    assert report["original_rows"] == 0
    assert report["cleaned_rows"] == 0
    assert report["missing_values_before"]["missing_percentage"].eq(0).all()


def test_invalid_dates_and_numeric_values_become_missing_and_are_reported():
    dataframe = pd.DataFrame(
        {
            "Order Date": ["not-a-date", "1/2/2024"],
            "Sales": ["not-a-number", "inf"],
            "Profit": ["5", "6"],
            "Quantity": ["2", "3"],
            "Discount": ["0.1", "0.2"],
            "Region": [" east ", None],
        }
    )

    cleaned, report = clean_data(dataframe)

    assert pd.isna(cleaned.loc[0, "Order Date"])
    assert pd.isna(cleaned.loc[0, "Sales"])
    assert pd.isna(cleaned.loc[1, "Sales"])
    assert report["invalid_date_values"] == {"Order Date": 1}
    assert report["invalid_numerical_values"] == {"Sales": 2}
    assert cleaned["Region"].tolist() == ["East", "Unknown"]
    assert report["missing_values_after_total"] == 3


def test_outliers_are_reported_but_not_removed():
    dataframe = pd.DataFrame(
        {
            "Sales": [1.0, 2.0, 3.0, 1000.0],
            "Row ID": [1, 2, 3, 4],
        }
    )

    outliers = detect_outliers(dataframe).set_index("column")
    cleaned, report = clean_data(dataframe)

    assert outliers.loc["Sales", "outlier_count"] == 1
    assert "Row ID" not in outliers.index
    assert len(cleaned) == len(dataframe)
    assert report["outlier_summary"].set_index("column").loc["Sales", "outlier_count"] == 1


def test_inspect_data_reports_dimensions_and_column_types():
    dataframe = pd.DataFrame({"Sales": [1.0], "Region": ["East"]})

    report = inspect_data(dataframe)

    assert report["rows"] == 1
    assert report["columns"] == 2
    assert report["numerical_columns"] == ["Sales"]
    assert report["categorical_columns"] == ["Region"]


def test_cleaning_against_actual_kaggle_superstore_data():
    if not SUPERSTORE_PATH.is_file():
        pytest.skip("The locally downloaded Kaggle dataset is not present.")

    raw_dataframe = load_csv(SUPERSTORE_PATH)
    cleaned, report = clean_data(raw_dataframe)

    assert raw_dataframe.shape == (9994, 21)
    assert cleaned.shape == (9994, 21)
    assert report["missing_values_before_total"] == 0
    assert report["duplicate_records_detected"] == 0
    assert report["duplicate_records_removed"] == 0
    assert pd.api.types.is_datetime64_any_dtype(cleaned["Order Date"])
    assert pd.api.types.is_datetime64_any_dtype(cleaned["Ship Date"])
    for column in ("Sales", "Profit", "Quantity", "Discount"):
        assert pd.api.types.is_numeric_dtype(cleaned[column])
