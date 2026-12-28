"""CSV loading, sales-field detection, and column mapping utilities."""

from __future__ import annotations

import os
import re
from io import BytesIO
from pathlib import Path
from typing import IO

import pandas as pd


class DatasetLoadError(ValueError):
    """Raised when a CSV cannot be loaded or mapped safely."""


CANONICAL_FIELD_LABELS = {
    "order_date": "Order Date",
    "ship_date": "Ship Date",
    "order_id": "Order ID",
    "sales": "Sales",
    "profit": "Profit",
    "quantity": "Quantity",
    "discount": "Discount",
    "category": "Category",
    "sub_category": "Sub-Category",
    "region": "Region",
    "segment": "Segment",
    "customer_id": "Customer ID",
    "customer_name": "Customer Name",
    "state": "State",
    "product_name": "Product Name",
}

REQUIRED_FIELDS = ("order_date", "sales")
DEFAULT_DATASET_ENV = "INSIGHTIQ_DEFAULT_DATASET"
DEFAULT_DATASET_RELATIVE_PATH = Path("data") / "processed" / "cleaned_superstore.csv"
FALLBACK_RAW_RELATIVE_PATH = Path("data") / "raw" / "Sample - Superstore.csv"

_ALIASES = {
    "order_date": ("orderdate", "dateoforder", "purchasedate", "transactiondate"),
    "ship_date": ("shipdate", "shippingdate", "dateofshipment"),
    "order_id": ("orderid", "transactionid", "invoiceid"),
    "sales": ("sales", "totalsales", "revenue", "salesamount"),
    "profit": ("profit", "netprofit"),
    "quantity": ("quantity", "qty", "units", "unitsold"),
    "discount": ("discount", "discountpercent", "discountpercentage"),
    "category": ("category", "productcategory"),
    "sub_category": ("subcategory", "productsubcategory"),
    "region": ("region", "salesregion"),
    "segment": ("segment", "customersegment"),
    "customer_id": ("customerid", "clientid", "customernumber"),
    "customer_name": ("customername", "clientname"),
    "state": ("state", "province", "territory"),
    "product_name": ("productname", "product", "itemname"),
}


def load_csv(source: str | Path | IO[bytes]) -> pd.DataFrame:
    """Load a CSV file or uploaded file object, with actionable errors."""
    source_name = getattr(source, "name", str(source))
    if isinstance(source, (str, Path)) and not Path(source).is_file():
        raise DatasetLoadError(
            f"Dataset file not found: {source}. Add Sample - Superstore.csv to "
            "data/raw/ or switch to Custom CSV Upload."
        )

    try:
        try:
            dataframe = pd.read_csv(source, encoding="utf-8-sig")
        except UnicodeDecodeError:
            if not isinstance(source, (str, Path)):
                source.seek(0)
            dataframe = pd.read_csv(source, encoding="cp1252")
    except pd.errors.EmptyDataError as error:
        raise DatasetLoadError(f"The CSV file '{source_name}' is empty.") from error
    except pd.errors.ParserError as error:
        raise DatasetLoadError(
            f"Could not parse '{source_name}' as a consistent CSV. Check its delimiter "
            "and file contents."
        ) from error
    except UnicodeDecodeError as error:
        raise DatasetLoadError(
            f"Could not decode '{source_name}' as UTF-8 or Windows-1252. "
            "Re-save it as a supported CSV and try again."
        ) from error
    except OSError as error:
        raise DatasetLoadError(f"Could not read '{source_name}': {error}") from error

    if len(dataframe.columns) == 0:
        raise DatasetLoadError(f"The CSV file '{source_name}' has no columns.")

    return dataframe


def load_csv_bytes(raw_bytes: bytes, source_name: str = "uploaded.csv") -> pd.DataFrame:
    """Load a CSV from immutable bytes so uploaded data can be safely cached."""
    buffer = BytesIO(raw_bytes)
    buffer.name = source_name
    return load_csv(buffer)


def resolve_default_dataset_path(
    root_dir: str | Path,
    *,
    env_override: str | None = None,
) -> Path | None:
    """Resolve the preloaded default CSV using configurable relative paths.

    Priority:
    1. ``INSIGHTIQ_DEFAULT_DATASET`` environment variable (or ``env_override``).
    2. ``data/processed/cleaned_superstore.csv`` relative to ``root_dir``.
    3. ``data/raw/Sample - Superstore.csv`` relative to ``root_dir``.
    4. Preferred CSV found inside ``data/raw/``.
    """
    base_dir = Path(root_dir).resolve()
    configured = (
        env_override
        if env_override is not None
        else os.environ.get(DEFAULT_DATASET_ENV, "").strip()
    )
    if configured:
        candidate = Path(configured)
        resolved = candidate if candidate.is_absolute() else (base_dir / candidate)
        return resolved if resolved.is_file() else None

    primary = base_dir / DEFAULT_DATASET_RELATIVE_PATH
    if primary.is_file():
        return primary

    fallback_raw = base_dir / FALLBACK_RAW_RELATIVE_PATH
    if fallback_raw.is_file():
        return fallback_raw

    raw_files = find_csv_files(base_dir / "data" / "raw")
    if raw_files:
        return raw_files[preferred_dataset_index(raw_files)]

    return None


def summarize_column_types(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Summarize each column's pandas dtype and inferred semantic data type."""
    rows = []
    for column in dataframe.columns:
        series = dataframe[column]
        dtype_name = str(series.dtype)
        inferred = _infer_semantic_type(series)
        rows.append(
            {
                "column": str(column),
                "pandas_dtype": dtype_name,
                "detected_type": inferred,
            }
        )
    return pd.DataFrame(rows, columns=["column", "pandas_dtype", "detected_type"])


def find_csv_files(raw_dir: str | Path) -> list[Path]:
    """Return CSV files in the raw-data folder, sorted by filename."""
    directory = Path(raw_dir)
    if not directory.is_dir():
        return []
    return sorted(
        (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".csv"),
        key=lambda path: path.name.casefold(),
    )


def preferred_dataset_index(files: list[Path]) -> int:
    """Prefer a filename that identifies the Kaggle Superstore dataset."""
    for index, path in enumerate(files):
        if "superstore" in path.stem.casefold():
            return index
    return 0


def detect_column_mapping(columns: list[object]) -> dict[str, str]:
    """Map recognized source headings to canonical field names."""
    alias_lookup = {
        _normalize_header(alias): canonical
        for canonical, aliases in _ALIASES.items()
        for alias in (canonical, CANONICAL_FIELD_LABELS[canonical], *aliases)
    }

    mapping: dict[str, str] = {}
    for column in columns:
        source_name = str(column)
        canonical = alias_lookup.get(_normalize_header(source_name))
        if canonical and canonical not in mapping:
            mapping[canonical] = source_name
    return mapping


def apply_column_mapping(
    dataframe: pd.DataFrame,
    mapping: dict[str, str],
) -> pd.DataFrame:
    """Rename mapped source columns to canonical snake_case names."""
    invalid_fields = set(mapping) - set(CANONICAL_FIELD_LABELS)
    if invalid_fields:
        raise DatasetLoadError(
            "Unsupported mapped field(s): " + ", ".join(sorted(invalid_fields))
        )

    missing_sources = [source for source in mapping.values() if source not in dataframe.columns]
    if missing_sources:
        raise DatasetLoadError(
            "Mapped source column(s) are not present in the CSV: "
            + ", ".join(map(str, missing_sources))
        )

    duplicate_sources = sorted(
        {source for source in mapping.values() if list(mapping.values()).count(source) > 1}
    )
    if duplicate_sources:
        raise DatasetLoadError(
            "Each source column can map to only one field. Reused column(s): "
            + ", ".join(map(str, duplicate_sources))
        )

    rename_map = {source: canonical for canonical, source in mapping.items()}
    renamed_columns = [rename_map.get(column, column) for column in dataframe.columns]
    duplicated_columns = pd.Index(renamed_columns)[pd.Index(renamed_columns).duplicated()].unique()
    if len(duplicated_columns):
        raise DatasetLoadError(
            "Column mapping creates duplicate field names: "
            + ", ".join(map(str, duplicated_columns))
            + ". Adjust the mapping or rename the conflicting CSV column."
        )

    return dataframe.rename(columns=rename_map).copy()


def missing_required_fields(dataframe: pd.DataFrame) -> list[str]:
    """Return required canonical sales fields not present after mapping."""
    return [field for field in REQUIRED_FIELDS if field not in dataframe.columns]


def _infer_semantic_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series.dtype):
        return "Boolean"
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return "Datetime"
    if pd.api.types.is_numeric_dtype(series.dtype):
        return "Numeric"
    non_null = series.dropna()
    if non_null.empty:
        return "Text / Empty"
    sample = non_null.astype("string").str.strip()
    sample = sample.loc[sample.ne("")].head(200)
    if sample.empty:
        return "Text / Empty"
    parsed_numeric = pd.to_numeric(sample, errors="coerce")
    if parsed_numeric.notna().mean() >= 0.9:
        return "Numeric (text)"
    parsed_dates = pd.to_datetime(sample, errors="coerce", format="mixed")
    if parsed_dates.notna().mean() >= 0.8:
        return "Datetime (text)"
    return "Categorical / Text"


def _normalize_header(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())
