from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import (
    DatasetLoadError,
    apply_column_mapping,
    detect_column_mapping,
    find_csv_files,
    load_csv,
    load_csv_bytes,
    missing_required_fields,
    resolve_default_dataset_path,
    summarize_column_types,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_data_directories_exist():
    for directory in ("raw", "processed", "exports"):
        assert (PROJECT_ROOT / "data" / directory).is_dir()


def test_load_csv_and_map_superstore_headings(tmp_path):
    csv_path = tmp_path / "Sample - Superstore.csv"
    csv_path.write_text("Order Date,Ship Date,Sales,Quantity,Region\n", encoding="utf-8")

    dataframe = load_csv(csv_path)
    mapping = detect_column_mapping(list(dataframe.columns))
    mapped_dataframe = apply_column_mapping(dataframe, mapping)

    assert list(mapped_dataframe.columns) == [
        "order_date",
        "ship_date",
        "sales",
        "quantity",
        "region",
    ]
    assert missing_required_fields(mapped_dataframe) == []


def test_load_csv_accepts_uploaded_file_objects():
    uploaded_file = BytesIO(b"Order Date,Sales\n")

    dataframe = load_csv(uploaded_file)

    assert list(dataframe.columns) == ["Order Date", "Sales"]


def test_load_csv_falls_back_to_windows_1252():
    uploaded_file = BytesIO(b"Label\ncaf\xe9\n")

    dataframe = load_csv(uploaded_file)

    assert dataframe.loc[0, "Label"] == "café"


def test_load_csv_reports_empty_and_malformed_uploads():
    with pytest.raises(DatasetLoadError, match="is empty"):
        load_csv(BytesIO(b""))

    malformed = BytesIO(b'Order Date,Sales\n2024-01-01,"unfinished\n')
    with pytest.raises(DatasetLoadError, match="consistent CSV"):
        load_csv(malformed)


def test_column_mapping_recognizes_common_alternative_headings():
    mapping = detect_column_mapping(["Transaction Date", "Revenue", "Client ID"])

    assert mapping == {
        "order_date": "Transaction Date",
        "sales": "Revenue",
        "customer_id": "Client ID",
    }


def test_find_csv_files_ignores_non_csv_files(tmp_path):
    (tmp_path / "sales.csv").write_text("Order Date,Sales\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("not a dataset", encoding="utf-8")

    assert [path.name for path in find_csv_files(tmp_path)] == ["sales.csv"]


def test_missing_dataset_has_helpful_error(tmp_path):
    with pytest.raises(DatasetLoadError, match="Dataset file not found"):
        load_csv(tmp_path / "missing.csv")


def test_sales_fields_are_required_after_mapping():
    dataframe = pd.DataFrame(columns=["category", "profit"])

    assert missing_required_fields(dataframe) == ["order_date", "sales"]


def test_mapping_rejects_reusing_one_source_column():
    dataframe = pd.DataFrame(columns=["Amount"])

    with pytest.raises(DatasetLoadError, match="only one field"):
        apply_column_mapping(
            dataframe,
            {"sales": "Amount", "profit": "Amount"},
        )


def test_load_csv_bytes_and_summarize_column_types():
    raw = (
        b"Order Date,Revenue,Region,Active\n"
        b"2025-01-01,150.5,North,True\n"
        b"2025-01-02,200.0,South,False\n"
    )
    dataframe = load_csv_bytes(raw, source_name="custom.csv")
    summary = summarize_column_types(dataframe).set_index("column")

    assert dataframe.shape == (2, 4)
    assert summary.loc["Order Date", "detected_type"] == "Datetime (text)"
    assert summary.loc["Revenue", "detected_type"] == "Numeric"
    assert summary.loc["Region", "detected_type"] == "Categorical / Text"
    assert summary.loc["Active", "detected_type"] == "Boolean"


def test_resolve_default_dataset_path_priority_and_override(tmp_path):
    raw_dir = tmp_path / "data" / "raw"
    processed_dir = tmp_path / "data" / "processed"
    raw_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)

    assert resolve_default_dataset_path(tmp_path, env_override="") is None

    raw_other = raw_dir / "other.csv"
    raw_other.write_text("Order Date,Sales\n", encoding="utf-8")
    assert resolve_default_dataset_path(tmp_path, env_override="") == raw_other

    raw_superstore = raw_dir / "Sample - Superstore.csv"
    raw_superstore.write_text("Order Date,Sales\n", encoding="utf-8")
    assert resolve_default_dataset_path(tmp_path, env_override="") == raw_superstore

    cleaned_file = processed_dir / "cleaned_superstore.csv"
    cleaned_file.write_text("Order Date,Sales\n", encoding="utf-8")
    assert resolve_default_dataset_path(tmp_path, env_override="") == cleaned_file

    override = resolve_default_dataset_path(
        tmp_path, env_override="data/raw/Sample - Superstore.csv"
    )
    assert override == raw_superstore
