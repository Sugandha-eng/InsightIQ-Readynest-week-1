from pathlib import Path

import pandas as pd
import pytest

from src.analysis import (
    calculate_average_discount,
    calculate_average_order_value,
    calculate_sales_growth,
    calculate_total_customers,
    calculate_total_orders,
    calculate_total_profit,
    calculate_total_quantity,
    calculate_total_sales,
    category_sales_analysis,
    customer_sales_analysis,
    filter_dataframe,
    monthly_sales_analysis,
    product_sales_analysis,
    profit_analysis,
    regional_sales_analysis,
    segment_sales_analysis,
)
from src.data_cleaning import convert_data_types
from src.data_loader import load_csv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED_SUPERSTORE_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_superstore.csv"


@pytest.fixture
def sales_dataframe():
    return pd.DataFrame(
        {
            "order_date": ["2020-01-01", "2020-01-02", "2020-02-01", "2020-03-01"],
            "Order ID": ["O1", "O1", "O2", "O3"],
            "customer_id": ["C1", "C1", "C2", "C1"],
            "customer_name": ["Alex", "Alex", "Blair", "Alex"],
            "sales": [100.0, 50.0, 200.0, 50.0],
            "profit": [20.0, 10.0, 30.0, -5.0],
            "quantity": [1, 2, 4, 1],
            "discount": [0.1, 0.2, 0.0, 0.3],
            "category": ["Furniture", "Furniture", "Office Supplies", "Technology"],
            "sub_category": ["Chairs", "Chairs", "Paper", "Accessories"],
            "region": ["East", "East", "West", "Central"],
            "segment": ["Consumer", "Consumer", "Corporate", "Consumer"],
            "state": ["Ohio", "Ohio", "California", "Illinois"],
            "Product Name": ["Chair A", "Chair A", "Paper B", "Gadget C"],
        }
    )


def test_revenue_and_profit_calculations(sales_dataframe):
    assert calculate_total_sales(sales_dataframe) == pytest.approx(400.0)
    assert calculate_total_profit(sales_dataframe) == pytest.approx(55.0)


def test_distinct_order_and_customer_counts(sales_dataframe):
    assert calculate_total_orders(sales_dataframe) == 3
    assert calculate_total_customers(sales_dataframe) == 2


def test_order_value_quantity_and_average_discount(sales_dataframe):
    assert calculate_average_order_value(sales_dataframe) == pytest.approx(400 / 3)
    assert calculate_total_quantity(sales_dataframe) == pytest.approx(8.0)
    assert calculate_average_discount(sales_dataframe) == pytest.approx(0.15)


def test_monthly_sales_aggregation(sales_dataframe):
    monthly = monthly_sales_analysis(sales_dataframe)

    assert monthly["sales"].tolist() == [150.0, 200.0, 50.0]
    assert monthly["month"].dt.strftime("%Y-%m").tolist() == [
        "2020-01",
        "2020-02",
        "2020-03",
    ]


def test_category_region_and_segment_aggregations(sales_dataframe):
    category_sales = category_sales_analysis(sales_dataframe).set_index("category")
    region_sales = regional_sales_analysis(sales_dataframe).set_index("region")
    segment_sales = segment_sales_analysis(sales_dataframe).set_index("segment")

    assert category_sales.loc["Office Supplies", "sales"] == pytest.approx(200)
    assert region_sales.loc["East", "sales"] == pytest.approx(150)
    assert segment_sales.loc["Consumer", "sales"] == pytest.approx(200)
    assert profit_analysis(sales_dataframe).set_index("category").loc[
        "Technology", "profit"
    ] == pytest.approx(-5)


def test_customer_aggregation_uses_customer_ids(sales_dataframe):
    customers = customer_sales_analysis(sales_dataframe).set_index("customer_id")

    assert customers.loc["C1", "sales"] == pytest.approx(200)
    assert customers.loc["C2", "sales"] == pytest.approx(200)


def test_filters_change_kpis_and_grouped_results(sales_dataframe):
    january_east = filter_dataframe(
        sales_dataframe,
        date_range=("2020-01-01", "2020-01-31"),
        regions=["East"],
        categories=["Furniture"],
        sub_categories=["Chairs"],
        segments=["Consumer"],
        states=["Ohio"],
    )

    assert len(january_east) == 2
    assert calculate_total_sales(january_east) == pytest.approx(150)
    assert calculate_total_orders(january_east) == 1
    assert category_sales_analysis(january_east).iloc[0]["sales"] == pytest.approx(150)


def test_sales_growth_calculates_month_over_month_percentage(sales_dataframe):
    growth = calculate_sales_growth(sales_dataframe)

    assert growth["sales_growth_pct"].iloc[0] != growth["sales_growth_pct"].iloc[0]
    assert growth["sales_growth_pct"].iloc[1] == pytest.approx((200 / 150 - 1) * 100)


def test_empty_dataset_returns_zero_kpis_and_empty_aggregations():
    empty = pd.DataFrame(
        columns=[
            "order_date",
            "Order ID",
            "customer_id",
            "sales",
            "profit",
            "quantity",
            "discount",
            "category",
            "sub_category",
            "region",
            "segment",
            "state",
            "Product Name",
        ]
    )

    assert calculate_total_sales(empty) == 0
    assert calculate_total_profit(empty) == 0
    assert calculate_total_orders(empty) == 0
    assert calculate_total_customers(empty) == 0
    assert calculate_average_order_value(empty) == 0
    assert monthly_sales_analysis(empty).empty
    assert category_sales_analysis(empty).empty
    assert regional_sales_analysis(empty).empty
    assert filter_dataframe(empty, regions=[]).empty


def test_business_kpis_against_actual_cleaned_superstore():
    if not CLEANED_SUPERSTORE_PATH.is_file():
        pytest.skip("The locally cleaned Kaggle dataset is not present.")

    dataframe = convert_data_types(load_csv(CLEANED_SUPERSTORE_PATH))

    assert calculate_total_sales(dataframe) == pytest.approx(2297200.8603)
    assert calculate_total_profit(dataframe) == pytest.approx(286397.0217)
    assert calculate_total_orders(dataframe) == 5009
    assert calculate_total_customers(dataframe) == 793
    assert calculate_total_quantity(dataframe) == pytest.approx(37873)
    assert category_sales_analysis(dataframe).iloc[0]["category"] == "Technology"
    assert regional_sales_analysis(dataframe).iloc[0]["region"] == "West"
    assert (
        profit_analysis(dataframe).sort_values("profit", ascending=False).iloc[0]["category"]
        == "Technology"
    )
    assert (
        product_sales_analysis(dataframe).iloc[0]["product"]
        == "Canon imageCLASS 2200 Advanced Copier"
    )
    monthly = monthly_sales_analysis(dataframe)
    best_month = monthly.loc[monthly["sales"].idxmax(), "month"]
    assert best_month.strftime("%B %Y") == "November 2017"
