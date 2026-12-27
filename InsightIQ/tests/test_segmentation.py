from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import load_csv
from src.segmentation import (
    SEGMENT_ORDER,
    assign_segments,
    calculate_rfm,
    filter_transactions,
    score_rfm,
    summarize_segments,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED_SUPERSTORE_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_superstore.csv"


@pytest.fixture
def transactions():
    return pd.DataFrame(
        {
            "customer_id": ["C1", "C1", "C1", "C1", "C2", "C3"],
            "Order ID": ["O1", "O1", "O2", "O1", "O3", "O4"],
            "order_date": [
                "2020-01-01",
                "2020-01-01",
                "2020-03-01",
                "2020-01-01",
                "2020-02-01",
                "2020-03-31",
            ],
            "sales": [60.0, 40.0, 50.0, 60.0, 200.0, 25.0],
            "region": ["East", "East", "East", "East", "West", "East"],
            "state": ["Ohio", "Ohio", "Ohio", "Ohio", "California", "Ohio"],
            "category": ["Furniture", "Furniture", "Technology", "Furniture", "Office", "Furniture"],
        }
    )


def test_recency_frequency_and_monetary_use_reference_date_and_unique_orders(transactions):
    rfm = calculate_rfm(transactions, reference_date="2020-04-01").set_index("customer_id")

    assert rfm.loc["C1", "recency"] == 31
    assert rfm.loc["C1", "frequency"] == 2
    assert rfm.loc["C1", "monetary"] == pytest.approx(150.0)
    assert rfm.loc["C3", "recency"] == 1
    assert rfm.attrs["reference_date"] == pd.Timestamp("2020-04-01")


def test_exact_duplicate_transaction_is_not_counted_twice(transactions):
    rfm = calculate_rfm(transactions, reference_date="2020-04-01").set_index("customer_id")

    assert rfm.loc["C1", "frequency"] == 2
    assert rfm.loc["C1", "monetary"] == pytest.approx(150.0)
    assert rfm.attrs["duplicate_rows_removed"] == 1


def test_default_reference_date_is_one_day_after_dataset_max(transactions):
    rfm = calculate_rfm(transactions)

    assert rfm.attrs["reference_date"] == pd.Timestamp("2020-04-01")
    assert rfm["recency"].min() == 1


def test_quantile_scores_are_between_one_and_five_and_orient_recency():
    rfm = pd.DataFrame(
        {
            "recency": [1, 2, 3, 4, 5],
            "frequency": [1, 2, 3, 4, 5],
            "monetary": [10, 20, 30, 40, 50],
        }
    )

    scored = score_rfm(rfm)

    assert scored["R_score"].tolist() == [5, 4, 3, 2, 1]
    assert scored["F_score"].tolist() == [1, 2, 3, 4, 5]
    assert scored["M_score"].tolist() == [1, 2, 3, 4, 5]
    assert scored[["R_score", "F_score", "M_score"]].apply(
        lambda column: column.between(1, 5).all()
    ).all()


def test_segment_assignment_follows_documented_rules():
    scored = pd.DataFrame(
        {
            "customer_id": list("ABCDEF"),
            "recency": [1, 5, 3, 1, 5, 100],
            "frequency": [10, 8, 3, 1, 5, 1],
            "monetary": [1000, 500, 300, 50, 900, 20],
            "R_score": [5, 3, 5, 3, 2, 1],
            "F_score": [5, 5, 3, 3, 4, 1],
            "M_score": [5, 4, 2, 3, 4, 1],
        }
    )

    segmented = assign_segments(scored)

    assert segmented["segment"].tolist() == [
        "Champions",
        "Loyal Customers",
        "Potential Loyalists",
        "New Customers",
        "At Risk",
        "Hibernating Customers",
    ]


def test_single_order_customer_is_scored_and_segmented_as_new():
    rfm = calculate_rfm(
        pd.DataFrame(
            {
                "Customer ID": ["C1"],
                "Order ID": ["O1"],
                "Order Date": ["2020-01-01"],
                "Sales": [100.0],
            }
        )
    )

    assert rfm.loc[0, "R_score"] == 3
    assert rfm.loc[0, "F_score"] == 3
    assert rfm.loc[0, "M_score"] == 3
    assert rfm.loc[0, "segment"] == "New Customers"


def test_empty_dataset_returns_empty_rfm_and_zero_summary():
    empty = pd.DataFrame(
        columns=["customer_id", "Order ID", "order_date", "sales"]
    )

    rfm = calculate_rfm(empty)
    summary = summarize_segments(rfm)

    assert rfm.empty
    assert summary["segment"].tolist() == list(SEGMENT_ORDER)
    assert summary["customers"].sum() == 0
    assert summary["revenue"].sum() == 0


def test_invalid_or_incomplete_transactions_are_excluded():
    dataframe = pd.DataFrame(
        {
            "customer_id": ["C1", "C1", None, "C2"],
            "Order ID": ["O1", None, "O3", "O4"],
            "order_date": ["2020-01-01", "2020-01-02", "2020-01-03", "invalid"],
            "sales": [10.0, 20.0, 30.0, 40.0],
        }
    )

    rfm = calculate_rfm(dataframe)

    assert rfm["customer_id"].tolist() == ["C1"]
    assert rfm.attrs["excluded_rows"] == 3
    assert rfm.attrs["excluded_customers"] == 1


def test_filtered_transaction_segment_summary_has_correct_contributions(transactions):
    filtered = filter_transactions(
        transactions,
        regions=["East"],
        states=["Ohio"],
        categories=["Furniture"],
    )
    rfm = calculate_rfm(filtered, reference_date="2020-04-01")
    summary = summarize_segments(rfm)

    assert rfm["customer_id"].nunique() == 2
    assert summary["customers"].sum() == 2
    assert summary["customer_percentage"].sum() == pytest.approx(100.0)
    assert summary["revenue"].sum() == pytest.approx(125.0)
    assert summary["revenue_contribution_pct"].sum() == pytest.approx(100.0)


def test_customer_segment_summary_calculations(transactions):
    rfm = calculate_rfm(transactions, reference_date="2020-04-01")

    summary = summarize_segments(rfm)

    assert summary["customers"].sum() == 3
    assert summary["revenue"].sum() == pytest.approx(375.0)
    assert summary["average_spending"].sum() > 0
    assert summary["average_frequency"].sum() > 0
    assert summary["average_recency"].sum() > 0


def test_rfm_counts_and_summary_against_actual_cleaned_superstore():
    if not CLEANED_SUPERSTORE_PATH.is_file():
        pytest.skip("The locally cleaned Kaggle dataset is not present.")

    dataframe = load_csv(CLEANED_SUPERSTORE_PATH)
    rfm = calculate_rfm(dataframe)
    summary = summarize_segments(rfm)

    assert len(rfm) == 793
    assert rfm["frequency"].sum() >= 5009
    assert rfm["monetary"].sum() == pytest.approx(2297200.8603)
    assert summary["customers"].sum() == 793
    assert summary["revenue"].sum() == pytest.approx(2297200.8603)
