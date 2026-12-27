"""Customer RFM calculation, quantile scoring, and segment summaries."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer


SEGMENT_ORDER = (
    "Champions",
    "Loyal Customers",
    "Potential Loyalists",
    "New Customers",
    "At Risk",
    "Hibernating Customers",
)

_COLUMN_ALIASES = {
    "customer_id": {"customerid", "clientid", "customernumber"},
    "order_id": {"orderid"},
    "order_date": {"orderdate", "dateoforder", "transactiondate"},
    "sales": {"sales", "revenue", "salesamount", "totalsales"},
    "region": {"region", "salesregion"},
    "state": {"state", "province", "territory"},
    "category": {"category", "productcategory"},
}
_RFM_COLUMNS = [
    "customer_id",
    "recency",
    "frequency",
    "monetary",
    "R_score",
    "F_score",
    "M_score",
    "RFM_Score",
    "segment",
    "reference_date",
]


class SegmentationDataError(ValueError):
    """Raised when a dataset cannot support RFM calculations."""


def calculate_rfm(
    dataframe: pd.DataFrame,
    reference_date: Any | None = None,
) -> pd.DataFrame:
    """Calculate one RFM record per customer and assign deterministic segments.

    The default reference date is one day after the latest valid order date in
    the supplied dataset. Exact duplicate input rows are discarded, frequency
    counts distinct order IDs (not order-line rows), and monetary sums the
    remaining valid sales lines. Rows missing a customer, order ID, usable
    order date, or finite sales amount are excluded.
    """
    _require_dataframe(dataframe)
    original_rows = len(dataframe)
    deduplicated = dataframe.drop_duplicates(keep="first").copy()
    duplicate_rows_removed = original_rows - len(deduplicated)

    resolved = {
        field: _resolve_column(deduplicated, field)
        for field in ("customer_id", "order_id", "order_date", "sales")
    }
    missing_columns = [field for field, column in resolved.items() if column is None]
    if missing_columns and not deduplicated.empty:
        raise SegmentationDataError(
            "RFM analysis requires Customer ID, Order ID, Order Date, and Sales. "
            "Missing field(s): " + ", ".join(missing_columns)
        )
    if deduplicated.empty:
        result = _empty_rfm(dataframe)
        result.attrs.update(
            {
                "reference_date": _coerce_reference_date(reference_date),
                "input_rows": original_rows,
                "duplicate_rows_removed": duplicate_rows_removed,
                "excluded_rows": 0,
                "excluded_customers": 0,
            }
        )
        return result

    customer_column = resolved["customer_id"]
    order_column = resolved["order_id"]
    date_column = resolved["order_date"]
    sales_column = resolved["sales"]
    working = pd.DataFrame(
        {
            "customer_id": deduplicated[customer_column].astype("string").str.strip(),
            "order_id": deduplicated[order_column].astype("string").str.strip(),
            "order_date": pd.to_datetime(
                deduplicated[date_column],
                errors="coerce",
                format="mixed",
            ),
            "sales": pd.to_numeric(deduplicated[sales_column], errors="coerce"),
        },
        index=deduplicated.index,
    )
    working["sales"] = working["sales"].replace([np.inf, -np.inf], np.nan)

    valid = (
        working["customer_id"].notna()
        & working["customer_id"].ne("")
        & working["order_id"].notna()
        & working["order_id"].ne("")
        & working["order_date"].notna()
        & working["sales"].notna()
    )
    valid_transactions = working.loc[valid].copy()
    excluded_rows = int(len(deduplicated) - len(valid_transactions))

    if valid_transactions.empty:
        excluded_customer_ids = (
            working.loc[~valid, "customer_id"]
            .dropna()
            .loc[lambda values: values.ne("")]
            .unique()
        )
        result = _empty_rfm(dataframe)
        result.attrs.update(
            {
                "reference_date": _coerce_reference_date(reference_date),
                "input_rows": original_rows,
                "duplicate_rows_removed": duplicate_rows_removed,
                "excluded_rows": excluded_rows,
                "excluded_customers": len(excluded_customer_ids),
            }
        )
        return result

    latest_order_date = valid_transactions["order_date"].max().normalize()
    if reference_date is None:
        reference = latest_order_date + pd.Timedelta(days=1)
    else:
        reference = _coerce_reference_date(reference_date)
        if reference < latest_order_date:
            raise SegmentationDataError(
                "The reference date cannot be earlier than the latest valid order date "
                f"({latest_order_date.date()})."
            )

    grouped = (
        valid_transactions.groupby("customer_id", as_index=False, sort=True)
        .agg(
            latest_order_date=("order_date", "max"),
            frequency=("order_id", "nunique"),
            monetary=("sales", "sum"),
        )
    )
    grouped["recency"] = (reference - grouped["latest_order_date"].dt.normalize()).dt.days
    result = grouped[["customer_id", "recency", "frequency", "monetary"]].copy()

    for field in ("region", "state", "category"):
        column = _resolve_column(deduplicated, field)
        if column is not None:
            dimension_values = pd.DataFrame(
                {
                    "customer_id": valid_transactions["customer_id"],
                    "value": deduplicated.loc[valid_transactions.index, column]
                    .astype("string")
                    .str.strip(),
                }
            )
            dimension_modes = (
                dimension_values.groupby("customer_id")["value"]
                .agg(_deterministic_mode)
                .rename(field)
            )
            result = result.merge(dimension_modes, on="customer_id", how="left")

    result = score_rfm(result)
    result = assign_segments(result)
    result["reference_date"] = reference
    result.attrs.update(
        {
            "reference_date": reference,
            "input_rows": original_rows,
            "duplicate_rows_removed": duplicate_rows_removed,
            "excluded_rows": excluded_rows,
            "excluded_customers": int(
                working.loc[~valid, "customer_id"]
                .dropna()
                .loc[lambda values: values.ne("")]
                .loc[lambda values: ~values.isin(valid_transactions["customer_id"])]
                .nunique()
            ),
        }
    )
    return result


def score_rfm(rfm: pd.DataFrame) -> pd.DataFrame:
    """Assign 1–5 empirical quantile scores; higher scores are better.

    QuantileTransformer maps empirical quantiles to five score bands.
    Recency is reversed because fewer days since the last order is better.
    Tied values receive the same score; a constant or one-customer measure
    receives the neutral score 3.
    """
    _require_dataframe(rfm)
    required = ("recency", "frequency", "monetary")
    missing = [column for column in required if column not in rfm.columns]
    if missing:
        if rfm.empty:
            result = rfm.copy()
            for score_column in ("R_score", "F_score", "M_score"):
                result[score_column] = pd.Series(dtype="int64")
            return result
        raise SegmentationDataError(
            "RFM scoring requires columns: " + ", ".join(required)
        )

    result = rfm.copy()
    for metric, score_column, reverse in (
        ("recency", "R_score", True),
        ("frequency", "F_score", False),
        ("monetary", "M_score", False),
    ):
        values = pd.to_numeric(result[metric], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise SegmentationDataError(
                f"RFM metric '{metric}' must contain finite values before scoring."
            )
        if values.nunique(dropna=True) <= 1:
            scores = np.full(len(values), 3, dtype="int64")
        else:
            transformer = QuantileTransformer(
                n_quantiles=min(5, len(values)),
                output_distribution="uniform",
                random_state=0,
            )
            quantiles = transformer.fit_transform(values.to_numpy().reshape(-1, 1)).ravel()
            scores = np.floor(quantiles * 5).astype("int64") + 1
            scores = np.clip(scores, 1, 5)
        result[score_column] = 6 - scores if reverse else scores

    result["RFM_Score"] = (
        result["R_score"].astype(str)
        + result["F_score"].astype(str)
        + result["M_score"].astype(str)
    )
    return result


def assign_segments(rfm: pd.DataFrame) -> pd.DataFrame:
    """Assign segments using ordered, deterministic RFM score rules.

    Rule priority:
    Champions: R>=4, F>=4, M>=4.
    Loyal Customers: R>=3, F>=4, M>=3.
    Potential Loyalists: R>=4, F>=2, M>=2.
    New Customers: exactly one unique order and R>=3.
    At Risk: R<=2 and (F>=3 or M>=4).
    Hibernating Customers: all remaining valid RFM profiles.
    """
    _require_dataframe(rfm)
    required = {"R_score", "F_score", "M_score", "frequency"}
    missing = sorted(required - set(rfm.columns))
    if missing:
        if rfm.empty:
            result = rfm.copy()
            result["segment"] = pd.Series(dtype="string")
            return result
        raise SegmentationDataError(
            "Segment assignment requires: " + ", ".join(missing)
        )

    result = rfm.copy()
    recency_score = pd.to_numeric(result["R_score"], errors="coerce")
    frequency_score = pd.to_numeric(result["F_score"], errors="coerce")
    monetary_score = pd.to_numeric(result["M_score"], errors="coerce")
    frequency = pd.to_numeric(result["frequency"], errors="coerce")
    conditions = [
        (recency_score >= 4) & (frequency_score >= 4) & (monetary_score >= 4),
        (recency_score >= 3) & (frequency_score >= 4) & (monetary_score >= 3),
        (recency_score >= 4) & (frequency_score >= 2) & (monetary_score >= 2),
        (frequency == 1) & (recency_score >= 3),
        (recency_score <= 2) & ((frequency_score >= 3) | (monetary_score >= 4)),
    ]
    result["segment"] = np.select(
        conditions,
        SEGMENT_ORDER[:5],
        default="Hibernating Customers",
    )
    return result


def summarize_segments(rfm: pd.DataFrame) -> pd.DataFrame:
    """Return customer counts, value/frequency/recency averages, and shares."""
    _require_dataframe(rfm)
    summary_columns = [
        "segment",
        "customers",
        "revenue",
        "average_spending",
        "average_frequency",
        "average_recency",
        "customer_percentage",
        "revenue_contribution_pct",
    ]
    if rfm.empty:
        return pd.DataFrame(
            {
                "segment": SEGMENT_ORDER,
                "customers": np.zeros(len(SEGMENT_ORDER), dtype="int64"),
                "revenue": np.zeros(len(SEGMENT_ORDER), dtype="float64"),
                "average_spending": np.zeros(len(SEGMENT_ORDER), dtype="float64"),
                "average_frequency": np.zeros(len(SEGMENT_ORDER), dtype="float64"),
                "average_recency": np.zeros(len(SEGMENT_ORDER), dtype="float64"),
                "customer_percentage": np.zeros(len(SEGMENT_ORDER), dtype="float64"),
                "revenue_contribution_pct": np.zeros(
                    len(SEGMENT_ORDER),
                    dtype="float64",
                ),
            }
        )[summary_columns]

    required = {"customer_id", "segment", "monetary", "frequency", "recency"}
    missing = sorted(required - set(rfm.columns))
    if missing:
        raise SegmentationDataError(
            "Segment summaries require: " + ", ".join(missing)
        )
    grouped = (
        rfm.groupby("segment", as_index=True)
        .agg(
            customers=("customer_id", "nunique"),
            revenue=("monetary", "sum"),
            average_spending=("monetary", "mean"),
            average_frequency=("frequency", "mean"),
            average_recency=("recency", "mean"),
        )
        .reindex(SEGMENT_ORDER, fill_value=0)
    )
    total_customers = int(rfm["customer_id"].nunique())
    total_revenue = float(pd.to_numeric(rfm["monetary"], errors="coerce").sum())
    grouped["customer_percentage"] = (
        grouped["customers"] * 100.0 / total_customers if total_customers else 0.0
    )
    grouped["revenue_contribution_pct"] = (
        grouped["revenue"] * 100.0 / total_revenue if total_revenue else 0.0
    )
    grouped.index.name = "segment"
    return grouped.reset_index()[summary_columns]


def filter_transactions(
    dataframe: pd.DataFrame,
    *,
    regions: Iterable[str] | None = None,
    states: Iterable[str] | None = None,
    categories: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Filter transaction rows before RFM aggregation.

    Dimension filters are applied to transactions first, so a customer's RFM
    values reflect only the selected region, state, and category records.
    """
    _require_dataframe(dataframe)
    filtered = dataframe.copy()
    for field, selected_values in (
        ("region", regions),
        ("state", states),
        ("category", categories),
    ):
        if selected_values is None:
            continue
        column = _resolve_column(filtered, field)
        if column is None:
            if filtered.empty:
                continue
            raise SegmentationDataError(
                f"Cannot apply the {field} filter; the dataset has no matching column."
            )
        filtered = filtered.loc[filtered[column].isin(list(selected_values))]
    return filtered.copy()


def _empty_rfm(dataframe: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            "customer_id": pd.Series(dtype="string"),
            "recency": pd.Series(dtype="int64"),
            "frequency": pd.Series(dtype="int64"),
            "monetary": pd.Series(dtype="float64"),
            "R_score": pd.Series(dtype="int64"),
            "F_score": pd.Series(dtype="int64"),
            "M_score": pd.Series(dtype="int64"),
            "RFM_Score": pd.Series(dtype="string"),
            "segment": pd.Series(dtype="string"),
            "reference_date": pd.Series(dtype="datetime64[ns]"),
        }
    )
    for field in ("region", "state", "category"):
        if _resolve_column(dataframe, field) is not None:
            result[field] = pd.Series(dtype="string")
    return result[_RFM_COLUMNS + [field for field in ("region", "state", "category") if field in result]]


def _resolve_column(dataframe: pd.DataFrame, field: str) -> Any | None:
    aliases = _COLUMN_ALIASES[field]
    normalized_aliases = {_normalize_name(alias) for alias in aliases}
    for column in dataframe.columns:
        if _normalize_name(column) in normalized_aliases:
            return column
    return None


def _coerce_reference_date(reference_date: Any) -> Any:
    if reference_date is None:
        return pd.NaT
    try:
        date = pd.Timestamp(reference_date)
    except (TypeError, ValueError) as error:
        raise SegmentationDataError(f"Invalid RFM reference date: {reference_date!r}.") from error
    if pd.isna(date):
        raise SegmentationDataError("The RFM reference date must be a valid date.")
    if date.tz is not None:
        date = date.tz_localize(None)
    return date.normalize()


def _deterministic_mode(values: pd.Series) -> str | pd.NA:
    non_missing = values.dropna().astype("string").str.strip()
    non_missing = non_missing.loc[non_missing.ne("")]
    if non_missing.empty:
        return pd.NA
    counts = non_missing.value_counts()
    return str(sorted(counts[counts.eq(counts.max())].index)[0])


def _normalize_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _require_dataframe(dataframe: pd.DataFrame) -> None:
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
