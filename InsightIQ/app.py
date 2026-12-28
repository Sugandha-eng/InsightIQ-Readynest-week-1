"""InsightIQ application entry point and shared dataset/filter controller."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from src.analysis import filter_dataframe
from src.data_loader import (
    CANONICAL_FIELD_LABELS,
    DEFAULT_DATASET_RELATIVE_PATH,
    DatasetLoadError,
    REQUIRED_FIELDS,
    apply_column_mapping,
    detect_column_mapping,
    load_csv,
    load_csv_bytes,
    missing_required_fields,
    resolve_default_dataset_path,
    summarize_column_types,
)
from src.database import DatabaseIntegrationError, import_dataset


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_MODE = "Default Dataset"
UPLOAD_MODE = "Custom CSV Upload"
SOURCE_CHOICE_KEY = "insightiq_source_choice"
UPLOADER_VERSION_KEY = "insightiq_uploader_version"
UNMAPPED_OPTION = "(not mapped)"
GLOBAL_FILTERS_KEY = "insightiq_global_filters"
GLOBAL_FILTER_KEYS = {
    "date_range": "insightiq_global_date",
    "region": "insightiq_global_region",
    "state": "insightiq_global_state",
    "category": "insightiq_global_category",
    "sub_category": "insightiq_global_sub_category",
    "segment": "insightiq_global_segment",
}


@st.cache_data(show_spinner="Loading default dataset...")
def _load_default_csv_cached(
    file_path: str,
    modified_ns: int,
    size_bytes: int,
) -> pd.DataFrame:
    del modified_ns, size_bytes
    return load_csv(Path(file_path))


@st.cache_data(show_spinner="Validating uploaded CSV...")
def _load_uploaded_csv_cached(raw_bytes: bytes, source_name: str) -> pd.DataFrame:
    return load_csv_bytes(raw_bytes, source_name=source_name)


def _return_to_default_dataset() -> None:
    st.session_state[SOURCE_CHOICE_KEY] = DEFAULT_MODE
    st.session_state[UPLOADER_VERSION_KEY] = (
        int(st.session_state.get(UPLOADER_VERSION_KEY, 0)) + 1
    )
    for key in list(st.session_state):
        if str(key).startswith("insightiq_global_"):
            st.session_state.pop(key, None)
    st.session_state.pop(GLOBAL_FILTERS_KEY, None)


def _persist_global_filters() -> None:
    saved = dict(st.session_state.get(GLOBAL_FILTERS_KEY, {}))
    for field, key in GLOBAL_FILTER_KEYS.items():
        if key in st.session_state:
            saved[field] = st.session_state[key]
    st.session_state[GLOBAL_FILTERS_KEY] = saved


st.set_page_config(
    page_title="InsightIQ | Business Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

stylesheet = ROOT_DIR / "assets" / "style.css"
if stylesheet.is_file():
    st.markdown(
        f"<style>{stylesheet.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )

default_dataset_path = resolve_default_dataset_path(ROOT_DIR)
default_source_index = 0 if default_dataset_path is not None else 1

with st.sidebar:
    st.title("InsightIQ")
    st.caption("Business Intelligence & Sales Analytics")
    st.divider()
    st.subheader("Data source")
    source_options = [DEFAULT_MODE, UPLOAD_MODE]
    source_choice = st.radio(
        "Choose data source mode",
        source_options,
        index=default_source_index,
        key=SOURCE_CHOICE_KEY,
    )

dataframe: pd.DataFrame | None = None
raw_columns: list[str] = []
source_name = ""
source_type = "unknown"

if source_choice == DEFAULT_MODE:
    source_type = "raw"
    default_path = default_dataset_path
    if default_path is None:
        st.info(
            f"No default CSV was found at `{DEFAULT_DATASET_RELATIVE_PATH.as_posix()}`. "
            "Add your preloaded `Sample - Superstore.csv` there (or configure "
            "`INSIGHTIQ_DEFAULT_DATASET`), or switch to **Custom CSV Upload**."
        )
    else:
        source_name = default_path.name
        if "processed" in default_path.parts:
            source_type = "cleaned"
        try:
            file_stat = default_path.stat()
            dataframe = _load_default_csv_cached(
                str(default_path),
                file_stat.st_mtime_ns,
                file_stat.st_size,
            ).copy()
        except (DatasetLoadError, OSError) as error:
            st.error(f"Could not load default dataset `{source_name}`: {error}")
else:
    source_type = "upload"
    uploader_version = int(st.session_state.get(UPLOADER_VERSION_KEY, 0))
    uploaded_file = st.sidebar.file_uploader(
        "Upload a compatible CSV file",
        type=["csv"],
        key=f"insightiq_csv_uploader_{uploader_version}",
        help=(
            "Upload any CSV containing at least an Order Date and Sales column. "
            "Supported column names are detected automatically without modifying "
            "the default dataset."
        ),
    )
    st.sidebar.button(
        "Return to default dataset",
        key="insightiq_return_default_btn",
        on_click=_return_to_default_dataset,
        width="stretch",
    )
    if uploaded_file is None:
        st.info(
            "Upload a compatible CSV file in the sidebar to analyze custom data, "
            "or select **Return to default dataset**."
        )
    else:
        source_name = uploaded_file.name
        try:
            raw_bytes = uploaded_file.getvalue()
            dataframe = _load_uploaded_csv_cached(raw_bytes, source_name).copy()
        except DatasetLoadError as error:
            st.error(f"Invalid CSV upload `{source_name}`: {error}")

if dataframe is not None:
    raw_columns = [str(column) for column in dataframe.columns]
    detected_types = summarize_column_types(dataframe)
    detected_mapping = detect_column_mapping(list(dataframe.columns))
    column_signature = hashlib.sha256(
        "\x1f".join(raw_columns).encode("utf-8")
    ).hexdigest()[:12]
    mapping: dict[str, str] = {}
    with st.sidebar.expander("Review column mapping", expanded=False):
        st.caption(
            f"Detected {len(detected_mapping)} supported column(s) out of "
            f"{len(raw_columns)} column(s)."
        )
        for canonical, label in CANONICAL_FIELD_LABELS.items():
            options = [UNMAPPED_OPTION, *raw_columns]
            detected = detected_mapping.get(canonical)
            default = detected if detected in options else UNMAPPED_OPTION
            selected = st.selectbox(
                f"{label}{' (required)' if canonical in REQUIRED_FIELDS else ''}",
                options,
                index=options.index(default),
                key=f"insightiq_mapping_{column_signature}_{canonical}",
            )
            if selected != UNMAPPED_OPTION:
                mapping[canonical] = selected
        st.dataframe(
            detected_types.rename(
                columns={
                    "column": "Column",
                    "pandas_dtype": "Dtype",
                    "detected_type": "Detected type",
                }
            ),
            width="stretch",
            hide_index=True,
        )
    try:
        dataframe = apply_column_mapping(dataframe, mapping)
    except DatasetLoadError as error:
        st.error(f"Column mapping error: {error}")
        dataframe = None

if dataframe is not None:
    missing_fields = missing_required_fields(dataframe)
    if missing_fields:
        missing_labels = ", ".join(
            CANONICAL_FIELD_LABELS.get(field, field) for field in missing_fields
        )
        st.error(
            f"Missing required column(s): **{missing_labels}**. "
            "Map them under **Review column mapping** in the sidebar before using "
            f"the dashboard. Available CSV columns: {', '.join(raw_columns)}."
        )
        dataframe = None

if dataframe is None:
    st.session_state.pop("insightiq_active_dataframe", None)
    st.session_state.pop("insightiq_filtered_dataframe", None)
    st.session_state.pop("insightiq_source_name", None)
    st.session_state.pop("insightiq_source_type", None)
    st.session_state.pop("insightiq_dataset_id", None)
    st.session_state.pop("insightiq_database_import_marker", None)
else:
    st.session_state["insightiq_active_dataframe"] = dataframe.copy()
    st.session_state["insightiq_source_name"] = source_name
    st.session_state["insightiq_source_type"] = source_type
    data_hash = hashlib.sha256(
        pd.util.hash_pandas_object(dataframe, index=True).values.tobytes()
    ).hexdigest()
    signature = hashlib.sha256(
        f"{source_type}\x1f{source_name}\x1f{data_hash}".encode("utf-8")
    ).hexdigest()
    import_marker = signature
    if (
        st.session_state.get("insightiq_database_import_marker") != import_marker
        or st.session_state.get("insightiq_dataset_id") is None
    ):
        try:
            import_result = import_dataset(
                dataframe,
                source_name=source_name,
                source_type=source_type,
            )
        except DatabaseIntegrationError as error:
            st.warning(f"Local database persistence unavailable: {error}")
            st.session_state.pop("insightiq_dataset_id", None)
        else:
            st.session_state["insightiq_dataset_id"] = import_result.dataset_id
            st.session_state["insightiq_database_import_marker"] = import_marker
    signature_key = "insightiq_filter_dataset_signature"
    if st.session_state.get(signature_key) != signature:
        for key in list(st.session_state):
            if str(key).startswith("insightiq_global_"):
                st.session_state.pop(key, None)
        st.session_state.pop(GLOBAL_FILTERS_KEY, None)
        st.session_state[signature_key] = signature

    valid_dates = pd.to_datetime(
        dataframe.get("order_date", pd.Series(dtype="datetime64[ns]")),
        errors="coerce",
        format="mixed",
    ).dropna()
    filter_defaults: dict[str, object] = {}
    if not valid_dates.empty:
        filter_defaults["insightiq_global_date"] = (
            valid_dates.min().date(),
            valid_dates.max().date(),
        )

    filter_dimensions = (
        ("region", "Region"),
        ("state", "State"),
        ("category", "Category"),
        ("sub_category", "Sub-Category"),
        ("segment", "Customer Segment"),
    )
    dimension_options: dict[str, list[str]] = {}
    for column, label in filter_dimensions:
        if column in dataframe.columns:
            options = sorted(dataframe[column].dropna().astype(str).unique().tolist())
            dimension_options[column] = options
            filter_defaults[f"insightiq_global_{column}"] = options

    saved_filters = st.session_state.get(GLOBAL_FILTERS_KEY, {})
    field_by_key = {key: field for field, key in GLOBAL_FILTER_KEYS.items()}
    for key, default in filter_defaults.items():
        if key in st.session_state:
            continue
        field = field_by_key.get(key)
        saved_value = saved_filters.get(field) if field else None
        if field in dimension_options:
            valid_options = dimension_options[field]
            value = (
                [item for item in saved_value if item in valid_options]
                if isinstance(saved_value, (list, tuple))
                else default
            )
        elif (
            field == "date_range"
            and isinstance(saved_value, (list, tuple))
            and len(saved_value) > 0
            and isinstance(default, tuple)
            and len(default) == 2
        ):
            min_date, max_date = default
            raw_start = pd.Timestamp(saved_value[0]).date()
            raw_end = pd.Timestamp(saved_value[-1]).date()
            clamped_start = max(min_date, min(max_date, raw_start))
            clamped_end = max(min_date, min(max_date, raw_end))
            value = (
                (clamped_end, clamped_start)
                if clamped_start > clamped_end
                else (clamped_start, clamped_end)
            )
        else:
            value = default
        st.session_state[key] = value

    with st.sidebar:
        st.divider()
        st.subheader("Global filters")
        if st.button("Reset global filters", key="insightiq_global_reset", width="stretch"):
            for key, default in filter_defaults.items():
                st.session_state[key] = default
            st.session_state[GLOBAL_FILTERS_KEY] = {
                field: filter_defaults[key]
                for field, key in GLOBAL_FILTER_KEYS.items()
                if key in filter_defaults
            }

        selected_dates = None
        if "insightiq_global_date" in filter_defaults:
            selected_dates = st.date_input(
                "Order date range",
                min_value=valid_dates.min().date(),
                max_value=valid_dates.max().date(),
                key="insightiq_global_date",
                on_change=_persist_global_filters,
            )

        selected_dimensions: dict[str, list[str]] = {}
        for column, label in filter_dimensions:
            if column not in dimension_options:
                continue
            selected_dimensions[column] = st.multiselect(
                label,
                dimension_options[column],
                key=f"insightiq_global_{column}",
                on_change=_persist_global_filters,
            )

    date_range = None
    if selected_dates is not None:
        if isinstance(selected_dates, (tuple, list)):
            start_date = selected_dates[0] if selected_dates else None
            end_date = selected_dates[-1] if selected_dates else None
        else:
            start_date = end_date = selected_dates
        date_range = (start_date, end_date)

    st.session_state["insightiq_filtered_dataframe"] = filter_dataframe(
        dataframe,
        date_range=date_range,
        regions=selected_dimensions.get("region"),
        states=selected_dimensions.get("state"),
        categories=selected_dimensions.get("category"),
        sub_categories=selected_dimensions.get("sub_category"),
        segments=selected_dimensions.get("segment"),
    )
    st.session_state[GLOBAL_FILTERS_KEY] = {
        "date_range": date_range,
        **selected_dimensions,
    }

    mode_label = "Default Dataset" if source_type != "upload" else "Custom CSV Upload"
    st.caption(
        f"Mode: **{mode_label}** · Active source: **{source_name}** · "
        f"{len(st.session_state['insightiq_filtered_dataframe']):,} of "
        f"{len(dataframe):,} rows match global filters."
    )

core_pages = [
    st.Page("pages/1_Overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/9_Data_Quality.py", title="Data Quality", icon=":material/health_and_safety:"),
    st.Page("pages/7_Exploratory_Analysis.py", title="Exploratory Analysis", icon=":material/query_stats:"),
    st.Page("pages/8_Customer_Segmentation.py", title="Customer Segmentation", icon=":material/groups:"),
    st.Page("pages/2_Sales_Analytics.py", title="Sales Analytics", icon=":material/monitoring:"),
    st.Page("pages/4_Regional_Analytics.py", title="Regional Analytics", icon=":material/map:"),
    st.Page("pages/6_Reports.py", title="Reports", icon=":material/description:"),
]
additional_pages = [
    st.Page("pages/3_Customer_Analytics.py", title="Customer Analytics", icon=":material/person_search:"),
    st.Page("pages/5_Forecasting.py", title="Forecasting", icon=":material/timeline:"),
]
page = st.navigation(
    {"InsightIQ": core_pages, "Additional": additional_pages},
    position="sidebar",
    expanded=True,
)
page.run()
