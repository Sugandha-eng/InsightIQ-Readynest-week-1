"""Shared dataset access for InsightIQ's Streamlit pages."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
ACTIVE_DATA_KEY = "insightiq_active_dataframe"
FILTERED_DATA_KEY = "insightiq_filtered_dataframe"
SOURCE_NAME_KEY = "insightiq_source_name"
SOURCE_TYPE_KEY = "insightiq_source_type"


def get_active_dataframe() -> pd.DataFrame | None:
    """Return a copy of the active dataset, if the app has loaded one."""
    dataframe = _session_value(ACTIVE_DATA_KEY)
    return dataframe.copy() if isinstance(dataframe, pd.DataFrame) else None


def get_filtered_dataframe() -> pd.DataFrame | None:
    """Return the globally filtered dataset, falling back to the active one."""
    dataframe = _session_value(FILTERED_DATA_KEY)
    if isinstance(dataframe, pd.DataFrame):
        return dataframe.copy()
    return get_active_dataframe()


def get_source_name() -> str:
    """Return the selected dataset's display name."""
    value = _session_value(SOURCE_NAME_KEY)
    return str(value) if value else "Selected dataset"


def get_source_type() -> str:
    """Return whether the active data came from cleaned, raw, or uploaded CSV."""
    value = _session_value(SOURCE_TYPE_KEY)
    return str(value) if value else "unknown"


def cleaned_output_path(source_type: str, source_name: str) -> Path:
    """Choose a cleaned output path that protects the canonical Kaggle output."""
    stem = Path(source_name).stem
    safe_stem = re.sub(r"[^a-zA-Z0-9]+", "_", stem).strip("_").lower()
    if source_type == "raw" and "superstore" in stem.casefold():
        filename = "cleaned_superstore.csv"
    else:
        filename = f"cleaned_{safe_stem or 'dataset'}.csv"
    return ROOT_DIR / "data" / "processed" / filename


def _session_value(key: str):
    try:
        import streamlit as st

        return st.session_state.get(key)
    except (ImportError, RuntimeError):
        return None
