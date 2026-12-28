from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.dashboard_state import (
    ROOT_DIR,
    cleaned_output_path,
    get_active_dataframe,
    get_source_name,
    get_source_type,
)
from src.data_cleaning import (
    clean_data,
    convert_data_types,
    detect_duplicates,
    detect_missing_values,
    detect_outliers,
    inspect_data,
)
from src.data_loader import summarize_column_types


st.title("Data Quality")
st.caption("Profile the selected source and run a non-destructive cleaning pass.")

dataframe = get_active_dataframe()
if dataframe is None:
    st.info("Select a dataset in the sidebar to inspect and clean it.")
    st.stop()

st.caption(f"Selected source: **{get_source_name()}**")
inspection = inspect_data(dataframe)
missing = detect_missing_values(dataframe)
duplicates = detect_duplicates(dataframe)

kpis = st.columns(4)
kpis[0].metric("Original rows", f"{inspection['rows']:,}")
kpis[1].metric("Total columns", f"{inspection['columns']:,}")
kpis[2].metric("Missing values", f"{int(missing['missing_count'].sum()):,}")
kpis[3].metric("Exact duplicate rows", f"{duplicates:,}")

with st.expander("Dataset preview and column types", expanded=True):
    preview_columns = st.columns([2, 1])
    with preview_columns[0]:
        st.dataframe(dataframe.head(10), width="stretch")
    with preview_columns[1]:
        st.markdown("**Column names and data types**")
        type_summary = summarize_column_types(dataframe).rename(
            columns={
                "column": "Column",
                "pandas_dtype": "Pandas dtype",
                "detected_type": "Detected type",
            }
        )
        st.dataframe(type_summary, width="stretch", hide_index=True)
        st.markdown("**Detected field groups**")
        st.write(
            {
                "Numerical": inspection["numerical_columns"],
                "Categorical": inspection["categorical_columns"],
            }
        )

quality_columns = st.columns(2)
with quality_columns[0]:
    st.markdown("**Missing values by column**")
    nonzero_missing = missing.loc[missing["missing_count"].gt(0)].sort_values(
        "missing_count", ascending=False
    )
    if nonzero_missing.empty:
        st.success("No missing or blank values detected.")
    else:
        figure = px.bar(
            nonzero_missing,
            x="column",
            y="missing_count",
            hover_data=["missing_percentage"],
            labels={"column": "Column", "missing_count": "Missing values"},
            color_discrete_sequence=["#0f9d9a"],
        )
        st.plotly_chart(figure, width="stretch")
with quality_columns[1]:
    st.markdown("**IQR outlier profile**")
    outliers = detect_outliers(dataframe)
    if outliers.empty:
        st.info("No numeric measure columns are available for IQR analysis.")
    else:
        figure = px.bar(
            outliers,
            x="column",
            y="outlier_count",
            hover_data=["valid_values", "lower_bound", "upper_bound"],
            labels={"column": "Measure", "outlier_count": "Potential outliers"},
            color_discrete_sequence=["#102a43"],
        )
        st.plotly_chart(figure, width="stretch")
        st.caption("IQR outliers are flagged for review and are never removed automatically.")

with st.expander("Missing values table, summary statistics & observations", expanded=False):
    st.markdown("**Missing values in each column**")
    missing_display = missing.rename(
        columns={
            "column": "Column",
            "missing_count": "Missing count",
            "missing_percentage": "Missing (%)",
        }
    ).copy()
    missing_display["Missing (%)"] = missing_display["Missing (%)"].round(2)
    st.dataframe(missing_display, width="stretch", hide_index=True)

    typed_preview = convert_data_types(dataframe)
    numeric_cols = typed_preview.select_dtypes(include=["number"])
    categorical_cols = typed_preview.select_dtypes(
        include=["object", "string", "category", "bool"]
    )
    stat_tabs = st.tabs(["Numeric summary statistics", "Categorical summary statistics"])
    with stat_tabs[0]:
        if numeric_cols.empty or typed_preview.empty:
            st.info("No numeric columns with data are available for summary statistics.")
        else:
            st.dataframe(numeric_cols.describe().T.round(2), width="stretch")
    with stat_tabs[1]:
        if categorical_cols.empty or typed_preview.empty:
            st.info("No categorical columns with data are available for summary statistics.")
        else:
            st.dataframe(categorical_cols.describe().T, width="stretch")

    st.markdown("**Data cleaning observations**")
    observations: list[str] = [
        f"Dataset shape: **{inspection['rows']:,} rows × {inspection['columns']:,} columns**.",
    ]
    total_missing = int(missing["missing_count"].sum())
    if total_missing:
        cols_with_missing = nonzero_missing["column"].tolist()
        observations.append(
            f"Found **{total_missing:,}** missing or blank cell(s) across "
            f"{len(cols_with_missing)} column(s): {', '.join(cols_with_missing)}."
        )
    else:
        observations.append("No missing or blank values detected in any column.")
    if duplicates:
        observations.append(
            f"Detected **{duplicates:,}** exact duplicate row(s) that would be removed "
            "in a non-destructive cleaning copy."
        )
    else:
        observations.append("No exact duplicate rows detected.")
    if not outliers.empty:
        total_outliers = int(outliers["outlier_count"].sum())
        if total_outliers:
            flagged_cols = outliers.loc[outliers["outlier_count"].gt(0), "column"].tolist()
            observations.append(
                f"Flagged **{total_outliers:,}** IQR outlier value(s) across "
                f"{', '.join(flagged_cols)} (retained for analytical review)."
            )
        else:
            observations.append("No IQR outliers detected in numeric measure columns.")
    for item in observations:
        st.markdown(f"- {item}")

signature = hashlib.sha256(
    pd.util.hash_pandas_object(dataframe, index=True).values.tobytes()
).hexdigest()
result_key = "insightiq_quality_result"
if st.session_state.get(result_key, {}).get("signature") != signature:
    st.session_state.pop(result_key, None)

actions = st.columns(2)
with actions[0]:
    run_cleaning = st.button("Run Data Cleaning", type="primary")
with actions[1]:
    refresh = st.button("Refresh data")

if refresh:
    st.session_state.pop(result_key, None)
    st.rerun()

if run_cleaning:
    try:
        cleaned_dataframe, quality_report = clean_data(dataframe)
        output_path = cleaned_output_path(get_source_type(), get_source_name())
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned_dataframe.to_csv(output_path, index=False)
    except (OSError, TypeError, ValueError) as error:
        st.error(f"Data cleaning could not be completed: {error}")
    else:
        st.session_state[result_key] = {
            "signature": signature,
            "cleaned_dataframe": cleaned_dataframe,
            "quality_report": quality_report,
            "output_path": str(output_path),
        }

result = st.session_state.get(result_key)
if result and result["signature"] == signature:
    cleaned = result["cleaned_dataframe"]
    report = result["quality_report"]
    output_file = Path(result["output_path"])
    try:
        display_path = output_file.relative_to(ROOT_DIR).as_posix()
    except ValueError:
        display_path = output_file.name
    st.success(
        f"Cleaned dataset saved to `{display_path}`. "
        "The original source file was not modified."
    )

    st.subheader("Before and after cleaning")
    before_after = st.columns(4)
    before_after[0].metric("Cleaned rows", f"{report['cleaned_rows']:,}")
    before_after[1].metric(
        "Missing values after", f"{report['missing_values_after_total']:,}"
    )
    before_after[2].metric(
        "Duplicate records removed", f"{report['duplicate_records_removed']:,}"
    )
    before_after[3].metric(
        "Duplicate rows remaining", f"{report['duplicate_records_after']:,}"
    )

    comparison_columns = st.columns(2)
    with comparison_columns[0]:
        st.markdown("**Data quality comparison**")
        comparison = pd.DataFrame(
            {
                "Measure": ["Rows", "Missing values", "Duplicate rows"],
                "Before cleaning": [
                    report["original_rows"],
                    report["missing_values_before_total"],
                    report["duplicate_records_detected"],
                ],
                "After cleaning": [
                    report["cleaned_rows"],
                    report["missing_values_after_total"],
                    report["duplicate_records_after"],
                ],
            }
        )
        figure = px.bar(
            comparison,
            x="Measure",
            y=["Before cleaning", "After cleaning"],
            barmode="group",
            color_discrete_sequence=["#102a43", "#0f9d9a"],
        )
        st.plotly_chart(figure, width="stretch")
    with comparison_columns[1]:
        st.markdown("**Missing values before and after**")
        figure = px.bar(
            report["missing_comparison"],
            x="column",
            y=["missing_count_before", "missing_count_after"],
            barmode="group",
            color_discrete_sequence=["#102a43", "#0f9d9a"],
            labels={"value": "Missing values", "variable": "Dataset"},
        )
        st.plotly_chart(figure, width="stretch")

    st.markdown("**Cleaned dataset preview**")
    st.dataframe(cleaned.head(10), width="stretch")
    st.download_button(
        "Download cleaned CSV",
        data=cleaned.to_csv(index=False).encode("utf-8"),
        file_name=cleaned_output_path(get_source_type(), get_source_name()).name,
        mime="text/csv",
    )
